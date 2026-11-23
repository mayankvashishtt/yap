"""The interpreter: one spoken line in, the same line in another language and the same voice out.

hear (Whisper large-v3, MLX)  ->  number lock  ->  translate (Gemma 3, MLX)  ->  numbers back to words
->  speak (Kokoro, fast generic voice)  ->  voice convert to the speaker (Chatterbox S3Gen, MPS)

Everything runs on the Mac. Every output is watermarked as AI audio (Perth), like Chatterbox ships it.
Models are not thread safe: call Engine from one worker thread only.
"""
from __future__ import annotations

import os
import re
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import librosa
import numpy as np
import torch

from .numlock import lock, speak_numbers

STT_MODEL = os.environ.get("YAP_STT", "mlx-community/whisper-large-v3-mlx")   # bench/stt_choice.py
MT_MODEL = os.environ.get("YAP_MT", "mlx-community/gemma-3-4b-it-4bit")
LANGS = {"hi": ("Hindi", "h", "hf_alpha", "Hindi (Devanagari script)"),
         "en": ("English", "a", "af_heart", "English")}
MT_PROMPT = ("You are a live interpreter on a voice call. Translate the speaker's line into {tgt}. "
             "Keep it casual and short, like spoken language. Copy every number exactly as written "
             "(₹3,500 stays ₹3,500, 8:45 stays 8:45, 9875543210 stays 9875543210). "
             "Output only the translation.\n\nLine: {text}")
SR_IN = 16000
BUCKET = 12000            # voice conversion input is padded to a multiple of 0.5 s (24 kHz)
BUCKET_MAX = 24000 * 10   # lengths warmed at start-up
TTS_DEVICE = os.environ.get("YAP_TTS_DEVICE", "cpu")   # mps is only faster on lengths it has seen; new lines recompile
VC_STEPS = int(os.environ.get("YAP_VC_STEPS", "3"))   # bench/vc_steps.py + vc_ref.py: 3 steps, same voice match
VC_REF_SECS = float(os.environ.get("YAP_VC_REF_SECS", "6"))   # voice sample used per line: 6 s = same match as 10, 2x faster
# tells Whisper this is an Indian call, so 'lakh' isn't heard as 'lock'
HINT = {"en": "Indian English call. Amounts in rupees, lakh and crore, like 1 lakh 50 thousand rupees.",
        "hi": "हिंदी और English मिली हुई बातचीत। रुपये, लाख, करोड़, साढ़े तीन हज़ार, सवा, पौने।"}


_SENT = re.compile(r"[.!?।]+\s+")
_CLAUSE = re.compile(r"(?:[.!?।]+|,)\s+")
_NUM = re.compile(r"₹?\d[\d,]*(?::\d\d)?")


def missing_numbers(src: str, out: str) -> list[str]:
    """Locked numbers in src (₹3,500, 8:45, 9875543210) that the translation dropped or changed."""
    have = {re.sub(r"[₹,]", "", m) for m in _NUM.findall(out)}
    return [m for m in _NUM.findall(src) if len(re.sub(r"\D", "", m)) >= 2 and re.sub(r"[₹,]", "", m) not in have]


class Engine:
    def __init__(self, device="mps"):
        import mlx_whisper
        from chatterbox.vc import ChatterboxVC
        from kokoro import KPipeline
        from mlx_lm import load
        self._whisper = mlx_whisper
        self.mt, self.tok = load(MT_MODEL)
        self.kokoro = {lang: KPipeline(lang_code=v[1], repo_id="hexgrad/Kokoro-82M", device=TTS_DEVICE)
                       for lang, v in LANGS.items()}
        self.vc = ChatterboxVC.from_pretrained(device)
        from chatterbox.models.s3gen import S3GEN_SR
        self.vc.DEC_COND_LEN = int(VC_REF_SECS * S3GEN_SR)
        self.device = device
        self.voices = {}                    # speaker id -> s3gen reference (their voice)
        self.warm()
        self.warm_voice()

    def warm(self):
        silent = np.zeros(SR_IN, dtype=np.float32)
        self.hear(silent, "en")
        self.translate("hello", "hi")
        for lang in LANGS:   # a few lengths, so the GPU kernels are ready before the first call
            for t in (("ठीक है", "अच्छा, कल सुबह मिलते हैं।", "हाँ, साढ़े तीन हज़ार रुपये का रिफंड चला गया, कल सुबह पौने नौ बजे कॉल है।")
                      if lang == "hi" else ("okay", "Sure, see you tomorrow.",
                                            "Yeah, the refund went through, and the client call is at a quarter to nine.")):
                self.speak_generic(t, lang)

    def wake(self, lang: str, speaker: str = None):
        """Cheap pass through hear + translate. Called when someone starts talking: after a quiet
        gap the first Whisper call is 2-3x slower (weights and GPU go cold), so we pay it while
        they are still speaking instead of after."""
        self._hear(np.zeros(SR_IN, dtype=np.float32), lang)
        from mlx_lm import generate
        generate(self.mt, self.tok, prompt=self.tok.apply_chat_template(
            [{"role": "user", "content": "Say ok."}], add_generation_prompt=True), max_tokens=2)
        if speaker in self.voices:             # and the voice: TTS + conversion of a word
            for tgt in LANGS:
                if tgt != lang:
                    self.convert(self.speak_generic("ठीक है।" if tgt == "hi" else "Okay.", tgt), speaker)

    # ---------------------------------------------------------------- steps
    def enroll(self, speaker: str, wav16k: np.ndarray):
        """Remember a speaker's voice from ~5-15 s of their speech."""
        from chatterbox.models.s3gen import S3GEN_SR
        ref = librosa.resample(wav16k.astype(np.float32), orig_sr=SR_IN, target_sr=S3GEN_SR)
        ref = ref[: self.vc.DEC_COND_LEN]
        with torch.inference_mode():
            self.voices[speaker] = self.vc.s3gen.embed_ref(ref, S3GEN_SR, device=self.device)

    def hear(self, wav16k: np.ndarray, lang: str, before: str = "") -> str:
        """Speech to text. `before` is what this speaker already said in this turn (heard early,
        phrase by phrase), given to Whisper as context so the next phrase continues it."""
        return self._hear(wav16k, lang, before)

    def _hear(self, wav16k, lang, before=""):
        prompt = HINT.get(lang, "") + (" " + before[-200:] if before else "")
        r = self._whisper.transcribe(wav16k.astype(np.float32), path_or_hf_repo=STT_MODEL, language=lang,
                                     condition_on_previous_text=False, initial_prompt=prompt)
        return r["text"].strip()

    def translate(self, text: str, tgt: str) -> str:
        from mlx_lm import generate
        prompt_text = MT_PROMPT.format(tgt=LANGS[tgt][3], text=text)
        out = ""
        for _ in range(2):   # number guard: if a locked number went missing, retry once naming it
            msgs = [{"role": "user", "content": prompt_text}]
            prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True)
            out = generate(self.mt, self.tok, prompt=prompt, max_tokens=160).strip().split("\n")[0].strip()
            missing = missing_numbers(text, out)
            if not missing:
                break
            prompt_text += "\n\nYour translation must contain these numbers exactly: " + ", ".join(missing)
        return out

    def translate_pieces(self, text: str, tgt: str):
        """Yields (piece, translation_so_far) as soon as each spoken piece is final.

        The first piece ends at the first comma or full stop, so the voice can start early; later
        pieces are whole sentences. Lines with locked numbers wait for the full translation
        instead, so the number guard can still retry before anything is said.
        """
        from mlx_lm import stream_generate
        prompt = self.tok.apply_chat_template([{"role": "user", "content": MT_PROMPT.format(tgt=LANGS[tgt][3], text=text)}],
                                              add_generation_prompt=True)
        out, said, held = "", 0, []
        for r in stream_generate(self.mt, self.tok, prompt=prompt, max_tokens=160):
            out += r.text
            if "\n" in out.strip():           # Gemma sometimes repeats the line after a newline: stop there
                out = out.strip().split("\n")[0] + " "
                break
            for p in self.pieces(out[said:], final=False, first=not said):
                said = out.index(p, said) + len(p)
                held.append(p)
            # hold speech until every locked number has shown up, so a dropped number is never said
            if held and not missing_numbers(text, out):
                for p in held:
                    yield p, out
                held = []
        rest = out[said:].strip()
        if rest:
            held.append(rest)
        if missing_numbers(text, out):          # number guard: retry naming the missing numbers
            fixed = self.translate(text, tgt)
            for p in self.pieces(fixed):
                yield p, fixed
            return
        for p in held:
            yield p, out.strip()

    @staticmethod
    def pieces(text: str, final=True, first=True, first_min=5):
        """Split text into speakable pieces: a short first clause, then sentences.
        final=False returns only the pieces that are certainly complete (followed by a space)."""
        out, i = [], 0
        while True:
            short = first and not out
            m = (_CLAUSE if short else _SENT).search(text, i)
            while m and len(text[i:m.end()].strip()) < first_min:
                m = (_CLAUSE if short else _SENT).search(text, m.end())
            if not m:
                break
            out.append(text[i:m.end()].strip()); i = m.end()
        if final and text[i:].strip():
            out.append(text[i:].strip())
        return [p for p in out if p]

    def speak_generic(self, text: str, lang: str) -> np.ndarray:
        parts = [np.asarray(a) for _, _, a in self.kokoro[lang](text, voice=LANGS[lang][2])]
        return np.concatenate(parts) if parts else np.zeros(2400, dtype=np.float32)   # 24 kHz

    def convert(self, wav24k: np.ndarray, speaker: str) -> np.ndarray:
        """Make generic speech sound like `speaker`. Returns 24 kHz float32.

        The GPU is ~3x faster on input lengths it has seen before (0.3 s vs 0.9 s), so the
        input is padded with silence up to the next half second and every length up to
        BUCKET_MAX is run once at start-up (warm_voice)."""
        if speaker not in self.voices:
            return wav24k
        from chatterbox.models.s3tokenizer import S3_SR
        n = len(wav24k)
        x = np.pad(wav24k.astype(np.float32), (0, -(-n // BUCKET) * BUCKET - n))
        a16 = librosa.resample(x, orig_sr=24000, target_sr=S3_SR)
        with torch.inference_mode():
            tokens, _ = self.vc.s3gen.tokenizer(torch.from_numpy(a16).float().to(self.device)[None])
            wav, _ = self.vc.s3gen.inference(speech_tokens=tokens, ref_dict=self.voices[speaker],
                                               n_cfm_timesteps=VC_STEPS)
            wav = wav.squeeze(0).detach().cpu().numpy()[: n + 1200]   # drop the padding again
        return self.vc.watermarker.apply_watermark(wav, sample_rate=self.vc.sr).astype(np.float32)

    def warm_voice(self):
        """Run every padded length once so no real line pays the GPU's first-time cost."""
        noise = (np.random.default_rng(0).standard_normal(24000 * 7) * 0.01).astype(np.float32)
        speech = self.speak_generic("This is a warm up line, so the voice model has seen every length "
                                    "before the call starts. One two three four five.", "en")
        self.enroll("_warm", librosa.resample(np.concatenate([speech, speech])[: 24000 * 8], orig_sr=24000, target_sr=SR_IN))
        for k in range(1, BUCKET_MAX // BUCKET + 1):
            clip = np.concatenate([speech, speech, speech])[: k * BUCKET] if k * BUCKET <= 3 * len(speech) else noise
            self.convert(clip, "_warm")
        del self.voices["_warm"]

    # ---------------------------------------------------------------- streaming
    @staticmethod
    def sentences(text: str):
        """Split for streaming; tiny pieces are merged so each chunk is worth a round trip."""
        import re
        parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+", text) if p.strip()]
        out = []
        for p in parts:
            if out and len(out[-1]) < 25:
                out[-1] += " " + p
            else:
                out.append(p)
        return out or [text]

    def interpret_stream(self, wav16k, speaker, src, targets, use_lock=True, before=""):
        """Yields ('heard', text, locked, ms), then per target ('text', tgt, translation_so_far, ms) and
        ('audio', tgt, chunk, is_last) as soon as each piece is ready. Audio for the first piece starts
        while the rest of the line is still being translated."""
        # `before` = phrases already heard while they were still talking; only the tail is left
        t = time.time()
        tail = self.hear(wav16k, src, before) if wav16k is not None else ""
        heard = (before + " " + tail).strip(); hear_ms = (time.time() - t) * 1000
        locked = lock(heard) if use_lock else heard
        yield ("heard", heard, locked, {"hear": hear_ms})
        if not heard:
            return
        for tgt in targets:
            if tgt == src:
                continue
            t, first, full = time.time(), True, ""
            for piece, full in self.translate_pieces(locked, tgt):
                full = full.strip()
                yield ("text", tgt, full, {f"translate_{tgt}": (time.time() - t) * 1000} if first else {})
                first = False
                said = speak_numbers(piece, tgt) if use_lock else piece
                t1 = time.time(); g = self.speak_generic(said, tgt); t2 = time.time()
                a = self.convert(g, speaker)
                if os.environ.get("YAP_DEBUG_PIECE"):
                    print(f"[piece] tts {t2-t1:.2f} vc {time.time()-t2:.2f} audio {len(g)/24000:.1f}s {said[:30]!r}", flush=True)
                yield ("audio", tgt, a, False)
            if not first:
                yield ("text", tgt, full, {})
                yield ("audio", tgt, np.zeros(240, dtype=np.float32), True)   # end marker

    # ---------------------------------------------------------------- whole line
    def interpret(self, wav16k: np.ndarray, speaker: str, src: str, targets, use_lock=True):
        """Returns {'heard', 'locked', 'out': {lang: {'text', 'said', 'audio'}}, 'ms': {...}}."""
        ms = {}
        t = time.time(); heard = self.hear(wav16k, src); ms["hear"] = (time.time() - t) * 1000
        locked = lock(heard) if use_lock else heard
        out = {}
        for tgt in targets:
            if tgt == src:
                continue
            t = time.time(); tr = self.translate(locked, tgt); ms[f"translate_{tgt}"] = (time.time() - t) * 1000
            said = speak_numbers(tr, tgt) if use_lock else tr
            t = time.time(); g = self.speak_generic(said, tgt); ms[f"speak_{tgt}"] = (time.time() - t) * 1000
            t = time.time(); a = self.convert(g, speaker); ms[f"voice_{tgt}"] = (time.time() - t) * 1000
            out[tgt] = {"text": tr, "said": said, "audio": a}
        return {"heard": heard, "locked": locked, "out": out, "ms": ms}
