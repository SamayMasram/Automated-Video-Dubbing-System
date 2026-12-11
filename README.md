# Automated Video Dubbing System

Takes a YouTube URL in any language and produces an English-dubbed `.mp4`: same video stream (copied, not re-encoded), new English audio, each line timed to the original speech.

This is the Ideal Labs Digital internship assignment. They grade only two things:

1. **Accuracy**: translation quality, voice naturalness, timing and sync.
2. **Code quality and clarity**: how clearly the architecture and decisions are explained in the walkthrough video (code itself is reviewed only if shortlisted).

## Documentation index

| File | Contents |
|---|---|
| [01-PLAN.md](01-PLAN.md) | Day-by-day plan, phases, deliverables, checklists |
| [02-ARCHITECTURE.md](02-ARCHITECTURE.md) | Pipeline, data schemas, design decisions and trade-offs |
| [03-MODULES.md](03-MODULES.md) | Every module: responsibility, interface, reference code |
| [04-TIMING-ALGORITHM.md](04-TIMING-ALGORITHM.md) | The sync algorithm in detail (the part graders care about most) |
| [05-RUNBOOK.md](05-RUNBOOK.md) | Setup, commands, long-video (2 hr) procedure, Colab/Kaggle notes |
| [06-QA-CHECKLIST.md](06-QA-CHECKLIST.md) | How to test and listen-check the output |
| [07-WALKTHROUGH-SCRIPT.md](07-WALKTHROUGH-SCRIPT.md) | Timed script for the 2 minute video |
| [08-SUBMISSION.md](08-SUBMISSION.md) | Email template, Drive checklist, final verification |
| [09-RISKS-TROUBLESHOOTING.md](09-RISKS-TROUBLESHOOTING.md) | Failure modes and fixes |
| [10-OPTIONAL-EXTRAS.md](10-OPTIONAL-EXTRAS.md) | Demucs, diarization, voice cloning (only after the core is solid) |

## Requirements from the assignment

- [ ] Accept a YouTube URL (CLI argument)
- [ ] Download the video
- [ ] Transcribe and translate speech to English
- [ ] Synthesize natural English speech
- [ ] Replace the original audio in the final video
- [ ] Save the final video to disk
- [ ] Print progress to the terminal

## Deliverables

1. Dubbed ~30 min video: source link, dubbed output (Drive), processing time
2. Dubbed ~2 hr video: source link, dubbed output (Drive), processing time
3. ~2 min walkthrough video (Drive)
4. One email to careers@idealabsdigital.com (links only, no attachments; do not use Internshala)

## Quick start

```bash
pip install -r requirements.txt     # see 05-RUNBOOK.md
export ANTHROPIC_API_KEY=...        # or GEMINI_API_KEY, see 03-MODULES.md
python dub.py "https://www.youtube.com/watch?v=XXXX" --out dubbed.mp4
python dub.py "<url>" --resume      # continue after a crash
```

## Project layout

```
dubbing/
├── dub.py            # CLI, orchestration, progress, timing report
├── downloader.py     # yt-dlp download + 16 kHz mono wav
├── transcriber.py    # faster-whisper -> segments, cleaning
├── translator.py     # batched LLM translation with validation
├── tts.py            # voice choice, async edge-tts, retries, cache
├── mixer.py          # time-fitting, chunked timeline, ffmpeg mux
├── llm.py            # thin LLM client (Anthropic / Gemini)
├── requirements.txt
├── README.md
└── work/<video_id>/  # all cache: video.mp4, audio.wav, transcript.json,
                      # translated.json, tts/*.mp3, fitted/*.wav, chunks/*.wav
```
