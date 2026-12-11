# 03 - Module Specifications and Reference Code

Reference implementations: start from these, then tune. Each module is idempotent (skips work if its output exists).

## requirements.txt

```
yt-dlp
faster-whisper
edge-tts
pydub
tqdm
librosa
numpy
soundfile
anthropic        # or google-generativeai
```

ffmpeg must be installed separately and be on PATH.

---

## downloader.py

**Responsibility:** URL -> `video.mp4` and 16 kHz mono `audio.wav`.

```python
import subprocess
from pathlib import Path

def video_id(url: str) -> str:
    out = subprocess.run(["yt-dlp", "--get-id", url],
                         capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[0]

def download(url: str, workdir: Path):
    workdir.mkdir(parents=True, exist_ok=True)
    video = workdir / "video.mp4"
    wav = workdir / "audio.wav"
    if not video.exists():
        subprocess.run([
            "yt-dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4",
            "-o", str(workdir / "video.%(ext)s"), url], check=True)
    if not wav.exists():
        subprocess.run([
            "ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
            str(wav)], check=True, capture_output=True)
    return video, wav
```

Notes: also accept a local file path (skip yt-dlp) so Colab runs can use a pre-downloaded file. If YouTube blocks the IP, pass `--cookies-from-browser` locally.

---

## transcriber.py

**Responsibility:** audio -> clean list of `{id, start, end, text}` plus detected language.

```python
import json
from pathlib import Path
from faster_whisper import WhisperModel
from tqdm import tqdm

MIN_SEG, MAX_SEG = 1.0, 12.0

def transcribe(wav: Path, cache: Path, model_size="medium", device="auto"):
    out = cache / "transcript.json"
    if out.exists():
        return json.loads(out.read_text())

    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute)
    segs, info = model.transcribe(
        str(wav), task="transcribe", vad_filter=True, beam_size=5,
        condition_on_previous_text=False)   # reduces repetition loops

    raw = []
    with tqdm(total=round(info.duration), unit="s", desc="Transcribing") as bar:
        last = 0
        for s in segs:
            if s.no_speech_prob > 0.6:
                continue
            raw.append({"start": s.start, "end": s.end, "text": s.text.strip()})
            bar.update(max(0, round(s.end) - last)); last = round(s.end)

    segments = regularize(dedupe(raw))
    for i, s in enumerate(segments):
        s["id"] = i
    data = {"language": info.language, "duration": info.duration, "segments": segments}
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data

def dedupe(segs):
    """Drop consecutive identical texts (Whisper hallucination loops)."""
    out = []
    for s in segs:
        if out and s["text"] == out[-1]["text"]:
            continue
        out.append(s)
    return out

def regularize(segs):
    """Merge segments < MIN_SEG into neighbours; split those > MAX_SEG at sentence ends."""
    merged = []
    for s in segs:
        if merged and (s["end"] - s["start"] < MIN_SEG) and s["start"] - merged[-1]["end"] < 0.4:
            merged[-1]["end"] = s["end"]
            merged[-1]["text"] += " " + s["text"]
        else:
            merged.append(dict(s))
    return merged   # splitting: use word_timestamps=True and cut on punctuation if needed
```

Tips: use `word_timestamps=True` if you need to split long segments precisely. For Hindi, `medium` or `large-v3` is noticeably better than `small`.

---

## llm.py

**Responsibility:** one function `complete(system, user) -> str` hiding the provider.

```python
import os, time

def complete(system: str, user: str, retries=5) -> str:
    delay = 2
    for attempt in range(retries):
        try:
            import anthropic
            client = anthropic.Anthropic()          # reads ANTHROPIC_API_KEY
            r = client.messages.create(
                model=os.getenv("DUB_LLM_MODEL", "claude-sonnet-5-5"),
                max_tokens=4000, system=system,
                messages=[{"role": "user", "content": user}])
            return r.content[0].text
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(delay); delay *= 2
```

Swap in the Gemini client the same way if that is your free option. Keep the model name in an env var.

---

## translator.py

**Responsibility:** source-language segments -> natural, concise spoken English, same count and order.

```python
import json, re
from pathlib import Path
from tqdm import tqdm
from llm import complete

BATCH, CONTEXT = 20, 3

SYSTEM = """You are a professional dubbing translator.
Translate each line into natural, concise spoken English.
Rules:
- Translate meaning and tone, not word for word.
- Keep each line speakable within its given duration (about 2.5 words per second).
- Keep proper nouns, brands and numbers correct.
- Return ONLY a JSON array of strings, exactly one per input line, same order.
- No explanations, no markdown."""

def _parse(text, n):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    arr = json.loads(text)
    if not (isinstance(arr, list) and len(arr) == n):
        raise ValueError("count mismatch")
    return [str(x) for x in arr]

def translate_batch(batch, prev, lang):
    ctx = "\n".join(f"- {p['text']} => {p['en']}" for p in prev)
    lines = [{"i": i, "seconds": round(s["end"] - s["start"], 1), "text": s["text"]}
             for i, s in enumerate(batch)]
    user = (f"Source language: {lang}\nPrevious lines for context:\n{ctx or '(none)'}\n\n"
            f"Translate these {len(batch)} lines:\n{json.dumps(lines, ensure_ascii=False)}")
    for _ in range(3):
        try:
            return _parse(complete(SYSTEM, user), len(batch))
        except Exception:
            continue
    # fallback: one at a time
    out = []
    for s in batch:
        one = complete(SYSTEM, json.dumps([{"i": 0, "seconds": round(s["end"]-s["start"],1),
                                            "text": s["text"]}], ensure_ascii=False))
        try: out.append(_parse(one, 1)[0])
        except Exception: out.append("")
    return out

def shorten(text_en, target_seconds):
    words = max(3, int(target_seconds * 2.5))
    r = complete("Shorten the English line, keeping meaning. Return only the line.",
                 f"Max {words} words:\n{text_en}")
    return r.strip()

def translate(transcript, cache: Path):
    out = cache / "translated.json"
    if out.exists():
        return json.loads(out.read_text())
    segs = transcript["segments"]
    done = []
    for i in tqdm(range(0, len(segs), BATCH), desc="Translating"):
        batch = [dict(s) for s in segs[i:i+BATCH]]
        ens = translate_batch(batch, done[-CONTEXT:], transcript["language"])
        for s, en in zip(batch, ens):
            s["en"] = en; s["shortened"] = False
        done.extend(batch)
    data = {**transcript, "segments": done}
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data
```

Quality tuning lives in `SYSTEM`. Add domain hints if the video is technical ("this is a lecture on X").

Fallback without an LLM: run Whisper with `task="translate"` and use its text as `en`; for Hindi use IndicTrans2.

---

## tts.py

**Responsibility:** English lines -> mp3 per segment; pick a voice from speaker pitch.

```python
import asyncio, numpy as np, librosa, edge_tts
from pathlib import Path
from tqdm import tqdm

MALE, FEMALE = "en-US-GuyNeural", "en-US-JennyNeural"

def pick_voice(wav: Path, duration: float, n=5) -> str:
    f0s = []
    for k in range(n):
        offset = duration * (k + 0.5) / n
        y, sr = librosa.load(str(wav), sr=16000, offset=offset, duration=30)
        f0, _, _ = librosa.pyin(y, fmin=70, fmax=350, sr=sr)
        f0s.extend(f0[~np.isnan(f0)])
    median = float(np.median(f0s)) if f0s else 120.0
    return MALE if median < 165 else FEMALE

async def _one(sem, seg, voice, outdir, rate="+0%", retries=5):
    path = outdir / f"{seg['id']}.mp3"
    if path.exists() and path.stat().st_size > 0:
        return seg["id"], True
    async with sem:
        delay = 1
        for attempt in range(retries):
            try:
                await edge_tts.Communicate(seg["en"], voice, rate=rate).save(str(path))
                return seg["id"], True
            except Exception:
                await asyncio.sleep(delay); delay *= 2
    return seg["id"], False

async def _all(segs, voice, outdir, concurrency):
    sem = asyncio.Semaphore(concurrency)
    tasks = [_one(sem, s, voice, outdir) for s in segs if s["en"].strip()]
    results = []
    for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Synthesizing"):
        results.append(await f)
    return results

def synthesize(segs, voice, workdir: Path, concurrency=6):
    outdir = workdir / "tts"; outdir.mkdir(exist_ok=True)
    res = asyncio.run(_all(segs, voice, outdir, concurrency))
    failed = [i for i, ok in res if not ok]
    return failed          # caller retries once, then logs
```

`synth_one(seg, voice, outdir)` (used by the shorten loop) is the same `_one` call wrapped in `asyncio.run` after deleting the old mp3.

---

## mixer.py

**Responsibility:** fit clips, place at timestamps, build chunked track, mux.

```python
import subprocess, json
from pathlib import Path
from pydub import AudioSegment
from tqdm import tqdm

GAP_BORROW, SOFT_TEMPO, HARD_TEMPO = 0.5, 1.35, 1.5
CHUNK_S = 600

def dur(path) -> float:
    return len(AudioSegment.from_file(path)) / 1000

def atempo(src: Path, dst: Path, tempo: float):
    filters, t = [], tempo
    while t > 2.0: filters.append("atempo=2.0"); t /= 2.0
    while t < 0.5: filters.append("atempo=0.5"); t /= 0.5
    filters.append(f"atempo={t:.4f}")
    subprocess.run(["ffmpeg", "-y", "-i", str(src), "-filter:a", ",".join(filters),
                    "-ar", "44100", "-ac", "1", str(dst)], check=True, capture_output=True)

def fit_all(segs, workdir: Path, shorten_fn, synth_fn):
    fitted = workdir / "fitted"; fitted.mkdir(exist_ok=True)
    report = []
    for k, s in enumerate(tqdm(segs, desc="Fitting")):
        src = workdir / "tts" / f"{s['id']}.mp3"
        if not src.exists():
            continue
        nxt = segs[k + 1]["start"] if k + 1 < len(segs) else s["end"] + GAP_BORROW
        avail = (s["end"] - s["start"]) + min(max(nxt - s["end"], 0), GAP_BORROW)
        d, tries = dur(src), 0
        while d / avail > SOFT_TEMPO and tries < 2:
            s["en"] = shorten_fn(s["en"], avail * 0.95); s["shortened"] = True
            src.unlink(missing_ok=True); synth_fn(s)
            d = dur(src); tries += 1
        ratio = d / avail
        dst = fitted / f"{s['id']}.wav"
        if ratio <= 1.0:
            tempo = 1.0
            AudioSegment.from_file(src).set_frame_rate(44100).set_channels(1).export(dst, format="wav")
        else:
            tempo = min(ratio, HARD_TEMPO)
            atempo(src, dst, tempo)
        report.append({"id": s["id"], "d_tts": d, "available": avail,
                       "ratio": round(ratio, 3), "tempo": round(tempo, 3)})
    (workdir / "timing_report.json").write_text(json.dumps(report, indent=1))
    return report

def build_track(segs, total_s, workdir: Path) -> Path:
    chunks = workdir / "chunks"; chunks.mkdir(exist_ok=True)
    carry = None
    n_chunks = int(total_s // CHUNK_S) + 1
    paths = []
    for c in tqdm(range(n_chunks), desc="Assembling"):
        t0 = c * CHUNK_S
        length_ms = int(min(CHUNK_S, total_s - t0) * 1000)
        pad_ms = 15000
        base = AudioSegment.silent(duration=length_ms + pad_ms, frame_rate=44100)
        if carry is not None:
            base = base.overlay(carry, position=0)
        for s in segs:
            if not (t0 <= s["start"] < t0 + CHUNK_S):
                continue
            f = workdir / "fitted" / f"{s['id']}.wav"
            if not f.exists():
                continue
            clip = AudioSegment.from_wav(f).fade_in(10).fade_out(10)
            base = base.overlay(clip, position=int((s["start"] - t0) * 1000))
        out = workdir / "chunks" / f"chunk_{c:03d}.wav"
        base[:length_ms].export(out, format="wav")
        carry = base[length_ms:]
        paths.append(out)
    listing = workdir / "chunks.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in paths))
    track = workdir / "dubbed.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(track)], check=True, capture_output=True)
    return track

def mux(video: Path, track: Path, out: Path):
    subprocess.run(["ffmpeg", "-y", "-i", str(video), "-i", str(track),
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "192k", "-shortest", str(out)],
                   check=True, capture_output=True)
```

Notes: `dur` decodes the whole clip; fine for short clips. For loudness consistency add `-af loudnorm=I=-18:TP=-2` inside `atempo`/copy step. Keep `-shortest` so the audio does not extend the video.

---

## dub.py

**Responsibility:** CLI, orchestration, progress and timing report.

```python
import argparse, json, time
from pathlib import Path
import downloader, transcriber, translator, tts, mixer

def stage(n, total, name):
    print(f"\n[{n}/{total}] {name}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--out", default="dubbed.mp4")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--device", default="auto")      # cuda / cpu / auto
    ap.add_argument("--voice", default=None)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--workdir", default="work")
    a = ap.parse_args()

    T = {}; t_all = time.time()
    def timed(name, fn, *args, **kw):
        t = time.time(); r = fn(*args, **kw); T[name] = time.time() - t; return r

    vid = Path(a.url).stem if Path(a.url).exists() else downloader.video_id(a.url)
    wd = Path(a.workdir) / vid

    stage(1, 6, "Downloading")
    video, wav = timed("download", downloader.download, a.url, wd)
    stage(2, 6, "Transcribing")
    tr = timed("transcribe", transcriber.transcribe, wav, wd, a.model, a.device)
    print(f"Detected language: {tr['language']}, {len(tr['segments'])} segments")
    stage(3, 6, "Translating")
    tl = timed("translate", translator.translate, tr, wd)
    stage(4, 6, "Synthesizing")
    voice = a.voice or tts.pick_voice(wav, tr["duration"])
    print("Voice:", voice)
    segs = tl["segments"]
    failed = timed("tts", tts.synthesize, segs, voice, wd, a.concurrency)
    if failed:
        retry = [s for s in segs if s["id"] in failed]
        failed = tts.synthesize(retry, voice, wd, 2)
        (wd / "failed.json").write_text(json.dumps(failed))
    stage(5, 6, "Fitting and mixing")
    synth_one = lambda s: tts.synthesize([s], voice, wd, 1)
    timed("fit", mixer.fit_all, segs, wd, translator.shorten, synth_one)
    track = timed("assemble", mixer.build_track, segs, tr["duration"], wd)
    stage(6, 6, "Muxing")
    timed("mux", mixer.mux, video, track, Path(a.out))

    total = time.time() - t_all
    print("\n=== Timing ===")
    for k, v in T.items(): print(f"{k:<12}{v/60:7.1f} min")
    print(f"{'TOTAL':<12}{total/60:7.1f} min\nSaved: {a.out}")

if __name__ == "__main__":
    main()
```

Known simplification: `tts.synthesize` returns failed ids; the retry above re-passes only those segments. Add `--resume` as the default behaviour (caches are always honoured); `--fresh` deletes `work/<id>`.
