# 09 - Risks and Troubleshooting

## Risk register

| Risk | Likelihood | Impact | Mitigation / fallback |
|---|---|---|---|
| yt-dlp blocked on Colab/Kaggle | High | Medium | Download locally; run from local file |
| No LLM API access | Medium | High | Whisper `task="translate"`, IndicTrans2 for Hindi |
| No GPU | Medium | High | `medium`/`small` model; run 2 hr overnight; state hardware |
| edge-tts throttling | Medium | Medium | Lower concurrency, retries, resume |
| Drift on long video | Low | High | Absolute placement; verify at several points |
| 2 hr run fails at the end | Medium | High | Caching + resume; leave a buffer day |
| Memory blow-up | Low | High | Chunked assembly |
| Whisper hallucinations | Medium | Medium | VAD, `no_speech_prob`, dedupe |
| Time pressure | High | High | Skip extras; clean core first |

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `yt-dlp` HTTP 403 / sign-in | Bot check, outdated yt-dlp | `pip install -U yt-dlp`; try `--cookies-from-browser chrome`; use local file |
| ffmpeg not found | Not on PATH | Install and reopen terminal |
| Whisper OOM on GPU | `large-v3` too big | `--model medium`, compute type `int8_float16` |
| Whisper repeats same sentence | Looping on silence/music | `condition_on_previous_text=False`, dedupe, VAD |
| Translation count mismatch | LLM returned fewer/more items | Retry, then per-segment fallback (already coded) |
| JSON parse errors | Markdown fences | Strip fences in `_parse` |
| edge-tts `NoAudioReceived` | Empty text or throttling | Skip empty text, retry with backoff |
| Dub drifts later in video | Concatenated instead of overlaid | Use absolute `overlay(position=...)` |
| Dub too fast | Too many atempo clips | Lower SOFT_TEMPO, stronger shortening |
| Audio longer than video | Last chunk overspill | `-shortest`; clamp final chunk length |
| Out-of-memory in pydub | Whole track loaded | Use chunked `build_track` |
| Clicks at clip boundaries | No fades | 10 ms fades |
| Wrong voice gender | Music/noisy pitch sampling | Sample more windows; allow `--voice` override |
| Drive video "processing" forever | Large file | Wait; or re-encode a 720p copy for upload (the dub itself is still the full output) |

## If the dub sounds robotic

- Try other edge-tts voices (e.g. `en-US-AriaNeural`, `en-GB-RyanNeural`) and pick the most natural for your content
- Add sentence punctuation in the translation; TTS prosody follows it
- Avoid overly long single utterances; merge/split segments sensibly
