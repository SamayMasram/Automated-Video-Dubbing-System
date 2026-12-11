# 02 - Architecture

## Pipeline

```
YouTube URL
   |
   v
[1 Download]  yt-dlp  -> video.mp4
   |                      \-> ffmpeg -> audio.wav (16 kHz mono)
   v
[2 Transcribe] faster-whisper + VAD -> transcript.json {language, segments[]}
   |
   v
[3 Translate]  LLM in batches with context -> translated.json
   |
   v
[4 Synthesize] edge-tts (async, retries) -> tts/{id}.mp3
   |
   v
[5 Fit + Mix]  per-clip atempo / shorten / gap borrow
   |           place at original timestamps, chunked 10 min WAVs
   v
[6 Mux]        ffmpeg -c:v copy -> dubbed.mp4
```

Each stage reads the previous stage's file from `work/<video_id>/`, so any stage can be re-run or resumed independently.

## Data schemas

**transcript.json**
```json
{
  "language": "hi",
  "duration": 1812.4,
  "segments": [
    {"id": 0, "start": 1.20, "end": 4.85, "text": "..."}
  ]
}
```

**translated.json** (adds fields, keeps ids)
```json
{
  "language": "hi",
  "voice": "en-US-GuyNeural",
  "segments": [
    {"id": 0, "start": 1.20, "end": 4.85, "text": "...", "en": "...", "shortened": false}
  ]
}
```

**timing_report.json** (written by mixer; useful for the walkthrough and debugging)
```json
{"id": 0, "d_tts": 3.9, "available": 3.65, "ratio": 1.07, "action": "atempo", "tempo": 1.07}
```

## Design decisions and trade-offs

| Decision | Alternatives | Why this choice |
|---|---|---|
| faster-whisper | openai-whisper | CTranslate2 backend is ~4x faster with similar accuracy; VAD filter cuts silence and hallucination |
| Transcribe then LLM-translate | Whisper `task="translate"` | Whisper translate is mediocre for Hindi and gives no control of length/tone |
| Batch of ~20 segments + prior context | Per-segment calls | Cheaper, keeps terminology and pronouns consistent; validated for count and order |
| Include duration in prompt | Length-agnostic | Lets the LLM write speakable lines that fit; English runs longer than Hindi/German |
| edge-tts | Coqui, ElevenLabs | Free, natural neural voices, simple async API |
| Pitch-based gender voice | Fixed voice | Cheap match to speaker; diarization is the stretch goal |
| Absolute-timestamp placement | Concatenate clips | Prevents cumulative drift on 2 hr |
| Shorten line before speeding up | Speed only | Speed past ~1.35x sounds frantic; shorter text sounds natural |
| 10 min audio chunks | Whole-track in RAM | A 2 hr 44.1 kHz stereo track is ~1.2 GB in pydub; chunks keep memory flat |
| `-c:v copy` | Re-encode | Keeps visual quality, finishes in seconds |
| File-based cache | In-memory pipeline | Resume after crash at minute 90 |

## Concurrency model

- Whisper: single process, GPU if available.
- LLM translation: sequential batches (context dependent), with retry/backoff. Optionally 2-3 batches in parallel if you drop cross-batch context.
- TTS: `asyncio` with `Semaphore(6)`, each call retried up to 5 times with exponential backoff.
- Fitting: ffmpeg subprocesses via a `ThreadPoolExecutor` (CPU count).

## Failure strategy

- Every stage is idempotent: it skips work whose output file exists.
- Failures in a single segment (TTS or translation) never abort the run; they are logged to `failed.json` and retried once at the end. If still failing, that slot is left silent and reported.
- A final sanity check compares the dubbed audio duration against the video duration.

## Known limitations (state them honestly in the walkthrough)

- One voice for all speakers (diarization is optional extra)
- Background music and effects are lost unless Demucs is added
- edge-tts depends on Microsoft's online service
- Lip-sync is timing-level only, not mouth-shape level
