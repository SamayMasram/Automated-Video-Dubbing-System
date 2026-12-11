# 05 - Runbook

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ffmpeg -version          # must work; install: apt install ffmpeg / brew install ffmpeg / winget install ffmpeg
python -c "import faster_whisper, edge_tts; print('ok')"
export ANTHROPIC_API_KEY=...     # Windows PowerShell: $env:ANTHROPIC_API_KEY="..."
```

GPU: install a CUDA build matching your driver (faster-whisper needs cuDNN/cuBLAS). Check with `nvidia-smi`. On CPU use `--model medium` or `small`.

## 2. Smoke test (always first)

```bash
python dub.py "<3-minute clip URL>" --out test.mp4 --model small
```

Verify: file plays, audio is English, timing summary prints, `work/<id>/timing_report.json` exists.

## 3. Final runs

```bash
# 30 min Hindi
python dub.py "<hindi url>" --model large-v3 --device cuda --out dubbed_hindi_30min.mp4

# 2 hr German/French
python dub.py "<de/fr url>" --model large-v3 --device cuda --out dubbed_de_2hr.mp4
```

Write down for each: wall-clock total (printed), hardware (GPU model or CPU), model size, concurrency.

## 4. Long video procedure (2 hr)

1. Do a 15 min slice test first; extrapolate stage times (transcribe usually dominates on CPU, translation/TTS on GPU).
2. Run inside `tmux`/`screen` (or Colab with Drive mounted) so a dropped connection does not kill it.
3. If it crashes, re-run the same command; caches skip finished work.
4. After finishing, check `timing_report.json` and spot check at 5 min, 30 min, 60 min, 90 min, 115 min.
5. Confirm `ffprobe` durations of video and dubbed output match.

```bash
ffprobe -v error -show_entries format=duration -of csv=p=0 dubbed_de_2hr.mp4
```

## 5. Colab / Kaggle notes

- YouTube often blocks downloads from these IPs. Download locally with yt-dlp, upload the mp4 to Drive, mount Drive, and run `python dub.py /content/drive/MyDrive/video.mp4` (the CLI accepts a local file path).
- Keep `work/` on Drive so sessions that time out can resume.
- edge-tts works from Colab; if throttled, lower `--concurrency` to 3.
- Install ffmpeg: usually preinstalled; otherwise `apt-get install ffmpeg`.
- State in the email that the source file was downloaded from the given URL and the run used the local copy only because of Colab's download restrictions.

## 6. Cleaning up

```bash
rm -rf work/<id>/chunks work/<id>/fitted      # regenerate audio only
rm work/<id>/translated.json                  # force re-translate
rm -rf work/<id>/tts                          # force re-synthesis
```

## 7. Cost and rate considerations

- LLM: ~340 segments for 30 min, ~1400 for 2 hr; batches of 20 means roughly 70 calls for 2 hr plus shortening calls. Small cost.
- edge-tts: free; throttling shows as failures, handled by retries.
- yt-dlp: be polite; do not loop downloads.
