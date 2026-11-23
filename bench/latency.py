"""Time every step of one line, to see where the delay goes.

PYTHONPATH=. .venv/bin/python bench/latency.py
"""
import time
import numpy as np
from yap.bots import SCRIPT, make_lines
from yap.engine import Engine
from yap.numlock import lock, speak_numbers

lines = make_lines()
e = Engine()
import librosa
e.enroll("demo:priya", librosa.load("voices/priya.wav", sr=16000)[0])
e.enroll("demo:mike", librosa.load("voices/mike.wav", sr=16000)[0])
for (who, lang, text, _), wav in zip(SCRIPT, lines):
    tgt = "en" if lang == "hi" else "hi"
    T = {}
    t = time.time(); h = e.hear(wav, lang); T["hear"] = time.time() - t
    t = time.time(); tr = e.translate(lock(h), tgt); T["mt"] = time.time() - t
    first = e.sentences(speak_numbers(tr, tgt))[0]
    t = time.time(); g = e.speak_generic(first, tgt); T["tts"] = time.time() - t
    t = time.time(); a = e.convert(g, f"demo:{who}"); T["vc"] = time.time() - t
    print({k: round(v, 2) for k, v in T.items()}, f"audio {len(wav)/16000:.1f}s first-chunk {len(g)/24000:.1f}s", repr(first[:40]), flush=True)
