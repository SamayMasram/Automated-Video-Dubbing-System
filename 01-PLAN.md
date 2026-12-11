# 01 - Project Plan

**Objective:** one email with Drive links to a 30 min dub, a 2 hr dub (each with processing time) and a 2 min walkthrough. Most effort goes into translation quality and timing because those are what is judged.

## Phase 0: Decisions (Day 1, ~1 hour)

| Decision | Choice | Reason |
|---|---|---|
| Transcription | `faster-whisper`: `large-v3` on GPU, `medium`/`small` on CPU | Several times faster than openai-whisper; essential for 2 hr |
| Translation | Transcribe in source language, then LLM translation in batches | Better than Whisper `task="translate"`, and length can be controlled |
| TTS | `edge-tts`, async, retries | Free, natural voices |
| Voice matching | Pitch estimate -> male/female voice | Cheap, meets "reasonably match the speaker" |
| Compute | Local for dev, Colab/Kaggle GPU for heavy runs | 2 hr on CPU is slow |
| LLM | Anthropic or Gemini free tier via env var | Whichever you can access; fallback in 09 |

## Phase 1: Environment and test material (Day 1)

- [ ] Python 3.10+, ffmpeg on PATH (`ffmpeg -version`)
- [ ] `pip install -r requirements.txt`
- [ ] Pick a **30 min Hindi** video (clear speech, 1-2 speakers, little music)
- [ ] Pick a **2 hr German or French** video (clean audio)
- [ ] Pick a **3 min dev clip**
- [ ] Create repo skeleton from README layout; `git init`
- [ ] Test API key works with a one-line call

## Phase 2: Build core (Days 2-3)

Build and test each module on the 3 min clip before chaining.

- [ ] `downloader.py`: video.mp4 + audio.wav, skip if exist
- [ ] `transcriber.py`: segments JSON, merge short/split long, drop hallucinations
- [ ] `llm.py` + `translator.py`: batches, context, validation, fallbacks
- [ ] `tts.py`: voice pick, async generation, retries, cache
- [ ] `mixer.py`: fit, chunked timeline, mux
- [ ] `dub.py`: CLI, tqdm stages, timing summary, `--resume`

Exit criterion: dev clip dubs end to end with no crashes.

## Phase 3: Quality pass (Days 3-4)

Follow [06-QA-CHECKLIST.md](06-QA-CHECKLIST.md). Keep a problems-and-fixes log; it becomes walkthrough material.

## Phase 4: Scale and harden (Days 4-5)

- [ ] Cache at every stage; kill-and-resume test
- [ ] Failed TTS segments logged and retried at the end
- [ ] Throttle-aware concurrency
- [ ] LLM retry/backoff
- [ ] 15 min slice test; extrapolate to 2 hr

## Phase 5: Final runs (Days 5-6)

- [ ] 30 min Hindi run; record wall-clock and hardware
- [ ] 2 hr German/French run; record wall-clock and hardware
- [ ] Spot check start, middle, end of each for drift
- [ ] Upload to Drive, "Anyone with the link can view", test in incognito

## Phase 6: Walkthrough (Day 6-7)

Record per [07-WALKTHROUGH-SCRIPT.md](07-WALKTHROUGH-SCRIPT.md). 2-3 takes, keep under ~2:15.

## Phase 7: Submit (Day 7)

Follow [08-SUBMISSION.md](08-SUBMISSION.md).

## Schedule

| Day | Work |
|---|---|
| 1 | Setup, choose videos, skeleton |
| 2 | downloader, transcriber, translator |
| 3 | tts, mixer, end-to-end on dev clip |
| 4 | Quality pass: translation and timing |
| 5 | Caching, resume, error handling, 15 min test |
| 6 | Final runs and upload |
| 7 | Walkthrough, README, email |

Leave buffer: if the 2 hr job fails at the end you need time to rerun.

## Priorities

1. Working end-to-end, correct sync
2. Translation naturalness
3. Voice naturalness
4. Clear explanation
5. Optional extras (only after 1-4 are done and uploaded)
