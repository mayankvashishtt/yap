"""Does Whisper keep 'डबल पाँच' (double five) as two digits? Try a few prompts on Kokoro-voiced phone numbers.
    python bench/double_digits.py
"""
import numpy as np
import librosa
import mlx_whisper
from kokoro import KPipeline

from yap.engine import HINT, STT_MODEL
from yap.numbers import digit_string

LINES = [
    ("ठीक है। और क्लाइंट का नंबर नोट करो, नौ आठ सात, डबल पाँच, चार तीन दो एक शून्य।", "9875543210"),
    ("मेरा नंबर है नौ नौ आठ, ट्रिपल सात, दो एक, डबल शून्य।", "9987772100"),
    ("OTP है चार डबल तीन दो।", "4332"),
    ("नंबर लिखो, सात डबल आठ, नौ शून्य, डबल एक, पाँच छह।", "7889011156"),
]
PROMPTS = {
    "now": HINT["hi"],
    "words": HINT["hi"] + " फ़ोन नंबर अंकों को शब्दों में लिखें: नौ आठ सात, डबल पाँच, ट्रिपल सात।",
}
pipe = KPipeline(lang_code="h", repo_id="hexgrad/Kokoro-82M")
for text, want in LINES:
    a = np.concatenate([np.asarray(x) for _, _, x in pipe(text, voice="hf_alpha")])
    wav = librosa.resample(a, orig_sr=24000, target_sr=16000).astype(np.float32)
    for name, p in PROMPTS.items():
        heard = mlx_whisper.transcribe(wav, path_or_hf_repo=STT_MODEL, language="hi",
                                       condition_on_previous_text=False, initial_prompt=p)["text"].strip()
        got = digit_string(heard.split("नंबर")[-1] if "नंबर" in heard else heard)
        print(f"{name:6} {'OK ' if want in got else 'BAD'} want {want} got {got:14} | {heard}")
