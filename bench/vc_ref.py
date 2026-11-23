"""How long a voice sample does voice conversion need? Shorter = faster every line.

PYTHONPATH=. .venv/bin/python bench/vc_ref.py
"""
import time, glob, os, numpy as np, torch, librosa
import yap.engine as eng
from chatterbox.models.voice_encoder import VoiceEncoder
from chatterbox.models.s3gen import S3GEN_SR
E = eng.Engine()
ve = VoiceEncoder(); ve.load_state_dict(torch.load(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--ResembleAI--chatterbox/snapshots/*/ve.pt"))[0], map_location="cpu")); ve.eval()
emb = lambda w, sr: ve.embeds_from_wavs([librosa.resample(w, orig_sr=sr, target_sr=16000)], sample_rate=16000)[0]
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
wav = {k: librosa.load(f"voices/{k}.wav", sr=16000)[0] for k in ("priya", "mike")}
ref = {k: emb(w, 16000) for k, w in wav.items()}
lines = [("priya", "en", "Morning, Mike."), ("priya", "en", "I'm blocked on the payment API, can someone help me after lunch?"),
         ("mike", "hi", "मेरा ऐप वाला काम पूरा हो गया, कल रिलीज़ करेंगे।"), ("mike", "hi", "ठीक है।"),
         ("priya", "en", "Yeah, I sent back three thousand five hundred rupees."), ("mike", "hi", "कल सुबह पौने नौ बजे क्लाइंट कॉल है।")]
gen = [(who, E.speak_generic(t, l)) for who, l, t in lines]
for secs in (10, 6, 4, 3):
    for steps in (4, 3):
        eng.VC_STEPS = steps
        E.vc.DEC_COND_LEN = secs * S3GEN_SR
        for k, w in wav.items():
            E.enroll(k, w)
        E.convert(gen[0][1], "priya"); E.convert(gen[2][1], "mike")
        ts, sims, gap = [], [], []
        for who, g in gen:
            t = time.time(); a = E.convert(g, who); torch.mps.synchronize(); ts.append(time.time() - t)
            e = emb(a, 24000); other = "mike" if who == "priya" else "priya"
            sims.append(cos(e, ref[who])); gap.append(cos(e, ref[who]) - cos(e, ref[other]))
        print(f"ref {secs:>2}s steps {steps}: convert {np.mean(ts):.2f}s (max {max(ts):.2f})  match own voice {np.mean(sims):.3f}  (own minus other {np.mean(gap):+.3f})", flush=True)
