# 10 - Optional Extras

Do these only after both final runs are complete and uploaded. A clean core beats a flaky one with extras.

## Priority order

1. Demucs (background music): easiest, most audible improvement
2. Diarization (distinct voices per speaker)
3. Voice cloning (heaviest)

## 1. Keep background music with Demucs

```bash
pip install demucs
demucs --two-stems=vocals -o stems audio.wav     # outputs vocals.wav and no_vocals.wav
```

Mix: dubbed track + `no_vocals.wav` at about -3 dB under the dub (or full level):

```bash
ffmpeg -i dubbed.wav -i stems/htdemucs/audio/no_vocals.wav \
  -filter_complex "[0:a][1:a]amix=inputs=2:duration=first:weights=1 0.8,volume=2" mixed.wav
```

Run Demucs on 10-15 min chunks for the 2 hr video to bound memory. Optional: lower the instrumental when dub speech plays (sidechain compress).

Walkthrough line: "Demucs separates vocals so the original music and effects stay under the English voice."

## 2. Multiple speakers (pyannote.audio)

```bash
pip install pyannote.audio      # needs a free Hugging Face token and accepting the model terms
```

```python
from pyannote.audio import Pipeline
pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN)
dia = pipe("audio.wav")
turns = [(t.start, t.end, spk) for t, _, spk in dia.itertracks(yield_label=True)]
```

Assign each transcript segment the speaker with maximum overlap. Add `speaker` to `translated.json`. For each speaker, estimate pitch and assign voices from a pool, ensuring distinct voices:

```python
MALE_VOICES   = ["en-US-GuyNeural", "en-GB-RyanNeural", "en-US-ChristopherNeural"]
FEMALE_VOICES = ["en-US-JennyNeural", "en-GB-SoniaNeural", "en-US-AriaNeural"]
```

Impacts: TTS call uses per-segment voice; pitch sampling happens per speaker from that speaker's turns. The timing algorithm is unchanged.

## 3. Voice cloning (Coqui XTTS)

- Needs a GPU and a 6-10 s clean reference clip per speaker (from diarized turns)
- Quality varies by language; output is English from a source-language reference
- Slower than edge-tts: budget hours for the 2 hr video, or clone only the main speaker
- Keep edge-tts as the fallback path when cloning fails

## Decision rule

If the deadline is close, ship the core and mention extras under "what I'd improve next" in the walkthrough.
