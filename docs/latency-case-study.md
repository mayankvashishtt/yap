# Case study: cutting Yap's delay from 5.6 s to 1.2 s

Yap is a live call interpreter. You speak Hindi, the other person hears English in your voice, and the
other way round. Everything runs on one MacBook (M5 Pro, 24 GB). No cloud, no API keys.

The number that matters most in a live call is the **first-sound delay**: the time from when you stop
talking to when the other person starts hearing the translation. A human interpreter needs about
1 to 2 seconds. Before this work Yap needed 3.7 s on a quiet Mac, and 5.6 s on the day we started
(the Mac was also running other jobs). This document records every step we took, what we measured,
why we made each change, and the ideas we tried and dropped.

## How we measured

Every number below comes from the **robot standup** (`python -m yap.bots`). Two scripted people,
Priya (Hindi and Hinglish) and Mike (English), hold a six-line standup through the real server, over
real WebSockets, sending audio in real time like a microphone. For each line we record:

- the delay from the end of the speaker's audio to the first translated sound the listener receives,
- whether the numbers survived (₹3,500, 8:45, a phone number, ₹1,50,000), read from the translation
  the listener actually gets.

We report the **median** of the six lines and the worst line. One run is noisy, so we ran the robot
standup again after every change, and three times for the final versions. All runs are in `runs/`;
the final one is `results/standup_bots_guess.json`, with its audio in `results/standup_bots_guess.wav`.

Two timing scripts split the delay into its parts:

- `bench/latency.py` times each step of one line on its own.
- `bench/vc_ref.py` measures voice-conversion speed against how much the output still sounds like the
  speaker (cosine similarity of speaker embeddings, using Chatterbox's own voice encoder).

## The pipeline

Each spoken line goes through five steps:

1. **Turn detection.** Silero VAD decides that you have stopped talking.
2. **Speech to text.** Whisper large-v3 (MLX) writes down what you said.
3. **Translation.** Gemma 3 4B (MLX) translates it. A number lock keeps amounts, times and phone
   numbers exact.
4. **Text to speech.** Kokoro-82M reads the translation in a generic voice.
5. **Voice conversion.** Chatterbox S3Gen makes that generic voice sound like you, using a short
   sample of your voice.

We kept this chain instead of a single speech-to-speech model on purpose. Because the text is visible
in the middle, we can lock numbers so they are never mangled, and numbers are where translation
mistakes cost the most (an amount, a time, a phone number). The cost of the chain is delay, which is
what this work attacks.

## Step 0: the baseline (5.64 s)

The first run of the day gave a median of **5.64 s** (worst 6.96 s). Per line, listening took
1.1 to 2.1 s and translating 0.6 to 1.2 s. That left about 2 s unexplained.

`bench/latency.py` found it. Voice conversion took **1.4 to 2.2 s** on every line, the largest single
cost. It was slow because the system waited for the whole translation, spoke the whole line, and only
then converted the whole line. Nothing reached the listener until all of that was done.

## Step 1: speak the first phrase early (4.88 s)

**Change.** We stream the translation token by token. As soon as the first phrase is complete
(it ends at a comma or full stop), it goes to speech and voice conversion while the rest of the line
is still being translated. Later pieces are whole sentences. We also shortened the silence that ends a
turn from 550 ms to 450 ms.

**Why.** The listener only needs the first few words to start hearing. A human interpreter starts
talking before they have planned the whole sentence.

**Problem it raised.** The number guard used to check the full translation before anything was said.
If Gemma dropped a number, it retried. With streaming, part of the line could be spoken before we knew
a number was missing. Our first fix spoke a short correction afterwards. That works, but it sounds
odd. The final fix: **on lines with numbers, pieces are held until every locked number has appeared in
the translation.** Numbers usually appear early in the line, so the wait is short. If a number never
appears, the line is retranslated before anything is said. A dropped amount is never spoken.

**Result.** Median 4.88 s. Lines without numbers improved a lot, while lines with numbers were still
slow, and so was listening.

## Step 2: find why listening was slow (4.79 s)

Whisper took 0.55 to 1.3 s on a line when tested alone, but 1.5 to 2 s inside the server. We ran it
twice in a row inside the server: the **first call after a quiet gap was 2 to 3 times slower than an
immediate second call** (for example 2.92 s then 0.27 s). The weights and the GPU go cold between
turns.

**Change.** When someone *starts* talking, the server runs a tiny warm-up through Whisper and Gemma.
That cost is paid while they are still speaking, not after.

**Result.** Listening dropped to 0.4 to 1.2 s. The median only moved to 4.79 s, because voice
conversion was still the bottleneck.

## Step 3: two dead ends

**Kokoro on the GPU.** On the CPU, Kokoro took about 0.6 s per line. On the GPU it took 0.25 s, but only
for sentence lengths it had already seen. New lengths were as slow as the CPU or slower. We reverted to
the CPU.

**A start-up hang.** Building the GPU models inside the server's worker thread hung at 100% CPU, while
the same code on the main thread loaded in 27 s. We now load the models on the main thread before the
server starts, which is also a more normal design.

## Step 4: a smaller voice sample (2.81 s)

`bench/vc_ref.py` timed the parts of voice conversion: the speech tokenizer about 0.15 s, the flow
model **0.65 to 1.0 s**, the vocoder about 0.35 s, the watermark 0.01 s. The flow model reprocesses the
speaker's reference sample (10 s) on every line, so a shorter sample means less work on every line.

| Voice sample | Steps | Convert time | Sounds like the speaker |
|---|---|---|---|
| 10 s | 4 | 0.96 s | 0.784 |
| 6 s | 3 | 0.51 s | 0.781 |
| 3 s | 3 | 0.38 s | 0.773 |

**Change.** We use a 6 s sample and 3 steps: half the time, and no measurable loss of voice match.
3 s was faster again, but the match started to drop, so we stopped at 6 s. We also let a very short
first phrase such as "ठीक है।" or "Okay," be spoken on its own.

**Result.** Median **2.81 s**, the first big drop.

## Step 5: the GPU's first-time cost per length (1.84 s)

Warming voice conversion at the start of speech did not help (3.07 s). The per-piece timing showed why.
Voice conversion took 0.37 s on "ठीक है।", the exact phrase we had warmed, and 1.0 to 1.3 s on
everything else. A direct test confirmed it:

| Input | Convert time |
|---|---|
| a length seen before | 0.23 to 0.35 s |
| a new length | 0.84 to 0.96 s |

The Mac's GPU prepares its work separately for every new input size, so each new length pays a
one-time cost of about 0.6 s. In a real call almost every line has a new length.

**Change.** Pad every voice-conversion input with silence up to the next half second, cut the padding
off the output again, and run every half-second length up to 10 s once at start-up. Now every real line
hits a length the GPU has already seen.

**A bug found on the way.** Gemma sometimes wrote the translation twice on two lines, so the listener
heard the line twice. The translator now stops at the first line break.

**Result.** Median **1.84 s**, then 2.59 s and 1.75 s on repeat runs. Under 2 s for the first time.

## Step 6: listen while they talk (1.2 s)

After step 5, speech to text was the largest remaining cost, especially for Hindi (up to 2 s on a
long line with numbers).

**First attempt, dropped: phrase by phrase.** At every short pause inside a turn, we sent only the new
phrase to Whisper, then joined the pieces at the end. It was faster (median 1.38 s), but accuracy
dropped. Without the rest of the sentence as context, Whisper heard "payment" as "पिमेट", and the
listener got "the pimette bug". One run also had a 6.2 s outlier. A faster but less accurate
interpreter is not better, so we dropped it.

**Final version: guess the whole turn early.** The turn ends after 450 ms of silence. At **190 ms** of
silence, the server sends the *whole turn so far* to Whisper as a guess. If the speaker keeps talking,
the guess is thrown away and a new one is made at the next pause. If that pause was the end, the
transcript is already finished when the turn closes, and translation starts at once. Because the guess
always covers the whole turn, the transcript is exactly what Whisper would have produced at the end.
Guesses only run when the GPU has nothing more urgent, so they never delay a real turn.

**Result.** Three runs in a row: median **1.23 s, 1.17 s, 1.17 s** (worst lines 2.32 s, 3.01 s,
1.67 s). Translations are word for word the same as before, and numbers are still right on 3 of 4
lines.

## Summary

| Step | Change | Median | Worst |
|---|---|---|---|
| 0 | Baseline (busy Mac) | 5.64 s | 6.96 s |
| 1 | Speak the first phrase early, hold for numbers | 4.88 s | 6.33 s |
| 2 | Wake the models when someone starts talking | 4.79 s | 5.20 s |
| 4 | 6 s voice sample, 3 steps | 2.81 s | 4.13 s |
| 5 | Pad to warmed lengths, stop repeated lines | 1.84 s | 3.94 s |
| 6 | Guess the whole turn at a short pause | **1.17 s** | **1.67 s** |

Two lessons:

1. **Measure each part before changing anything.** Our first guess was that speech to text and
   translation were the slow parts. The biggest cost was voice conversion, and most of that was the
   GPU preparing itself for new input sizes, not the model itself.
2. **Do not trade accuracy for speed without checking.** Phrase-by-phrase listening looked like a win
   on the delay chart and was a loss on what the listener heard. The final version is as fast and
   loses nothing.

## What is still open

- **The one wrong number is not a speed problem.** Whisper hears "डबल पाँच" (double five) as 555, so
  the phone number gets an extra digit. This needs a fix in the number lock, tested on the bolbench
  number test so it does not overfit. **Tried (24 Nov):** telling Whisper in its prompt to write phone digits as words
  ("नौ आठ सात, डबल पाँच") fixed the standup line and 4 of 4 hand-made phone lines, but on the 240-item bolbench test it
  was worse overall (clean 154 vs 158, phone-quality audio 144 vs 148; phone numbers 19 vs 22). So we did not ship it.
  The script is `bench/double_digits.py`; the bolbench runs are `yap-hint-now` and `yap-hint-words`.
- **The robot voices are clean.** Real microphones have background noise and people pause in the middle
  of sentences. That means more thrown-away guesses (which cost nothing the listener notices) and
  possibly different turn timing. The next test is a real two-person call.
- **Long lines with numbers are the slowest case** (about 1.7 to 3 s), because speech waits until every
  number has appeared in the translation. That is the price of never saying a wrong amount, and we think
  it is worth it.

## Settings

| Variable | Default | What it does |
|---|---|---|
| `YAP_SILENCE_MS` | 450 | silence that ends a turn |
| `YAP_GUESS` | 1 | guess the transcript at short pauses (0 turns it off) |
| `YAP_VC_REF_SECS` | 6 | seconds of the speaker's voice used per line |
| `YAP_VC_STEPS` | 3 | voice-conversion steps (more is slower, no better above 3) |
| `YAP_TTS_DEVICE` | cpu | where Kokoro runs (`mps` is only faster on lengths it has seen) |
