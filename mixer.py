"""Audio time-fitting, chunked timeline assembly, loudness normalization, and ffmpeg muxing."""

from __future__ import annotations

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from pydub import AudioSegment
from tqdm import tqdm

GAP_BORROW = 0.5
SOFT_TEMPO = 1.35
HARD_TEMPO = 1.5
CHUNK_S = 600
TARGET_DBFS = -18.0
SAMPLE_RATE = 44100


def dur(path: Path) -> float:
    """Return duration of an audio file in seconds."""
    return len(AudioSegment.from_file(path)) / 1000.0


def atempo(src: Path, dst: Path, tempo: float) -> None:
    """Time-stretch ``src`` by ``tempo`` via chained ffmpeg ``atempo`` filters -> 44.1 kHz mono WAV."""
    filters: list[str] = []
    t = float(tempo)
    while t > 2.0:
        filters.append("atempo=2.0")
        t /= 2.0
    while t < 0.5:
        filters.append("atempo=0.5")
        t /= 0.5
    filters.append(f"atempo={t:.4f}")

    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-filter:a",
            ",".join(filters),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            str(dst),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg atempo failed for {src}: {proc.stderr.strip()}")


def _normalize_audio(seg: AudioSegment, target_dbfs: float = TARGET_DBFS) -> AudioSegment:
    """Normalize clip RMS loudness to ``target_dbfs`` without clipping."""
    seg = seg.set_frame_rate(SAMPLE_RATE).set_channels(1)
    if len(seg) == 0 or seg.dBFS == float("-inf"):
        return seg
    gain = max(-20.0, min(20.0, target_dbfs - seg.dBFS))
    headroom = -1.0 - seg.max_dBFS
    gain = min(gain, headroom)
    return seg.apply_gain(gain)


def _process_fit_job(job: dict[str, Any]) -> dict[str, Any]:
    src: Path = job["src"]
    dst: Path = job["dst"]
    ratio: float = job["ratio"]
    tempo: float = job["tempo"]
    max_slot: float = job["max_slot"]
    shortened: bool = job["shortened"]

    if ratio <= 1.0:
        clip = AudioSegment.from_file(src)
        clip = _normalize_audio(clip)
        clip.export(dst, format="wav")
        action = "shortened" if shortened else "keep"
    else:
        atempo(src, dst, tempo)
        clip = _normalize_audio(AudioSegment.from_wav(dst))
        clip.export(dst, format="wav")
        action = "shortened+atempo" if shortened else "atempo"

    actual_d = len(clip) / 1000.0
    trimmed = False
    if actual_d > max_slot and max_slot > 0.05:
        limit_ms = max(50, int(max_slot * 1000))
        fade_ms = min(60, limit_ms // 2)
        clip = clip[:limit_ms].fade_out(fade_ms)
        clip.export(dst, format="wav")
        trimmed = True
        actual_d = len(clip) / 1000.0
        print(
            f"[warn] Segment {job['id']} exceeded max slot "
            f"({actual_d:.2f}s > {max_slot:.2f}s); trimmed tail with {fade_ms}ms fade."
        )

    return {
        "id": job["id"],
        "d_tts": round(job["d_tts"], 3),
        "available": round(job["avail"], 3),
        "ratio": round(ratio, 3),
        "tempo": round(tempo, 3),
        "action": action,
        "shortened": shortened,
        "trimmed": trimmed,
    }


def fit_all(
    segs: list[dict[str, Any]],
    workdir: Path,
    shorten_fn: Callable[[str, float], str],
    synth_fn: Callable[[dict[str, Any]], bool],
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """Fit every TTS clip to its time slot using shortening, atempo, and overlap trimming."""
    fitted = workdir / "fitted"
    fitted.mkdir(parents=True, exist_ok=True)

    jobs: list[dict[str, Any]] = []
    missing_entries: list[dict[str, Any]] = []

    for k, s in enumerate(tqdm(segs, desc="Measuring & shortening")):
        src = workdir / "tts" / f"{s['id']}.mp3"
        nxt = segs[k + 1]["start"] if k + 1 < len(segs) else s["end"] + GAP_BORROW
        gap = max(nxt - s["end"], 0.0)
        d_orig = max(0.05, s["end"] - s["start"])
        avail = d_orig + min(gap, GAP_BORROW)
        max_slot = d_orig + gap

        if not src.exists() or not str(s.get("en", "")).strip():
            missing_entries.append(
                {
                    "id": s["id"],
                    "d_tts": 0.0,
                    "available": round(avail, 3),
                    "ratio": 0.0,
                    "tempo": 1.0,
                    "action": "missing",
                    "shortened": bool(s.get("shortened", False)),
                    "trimmed": False,
                }
            )
            continue

        d = dur(src)
        tries = 0
        while d / avail > SOFT_TEMPO and tries < 2:
            shortened_text = shorten_fn(s["en"], avail * 0.95).strip()
            if not shortened_text or shortened_text == s["en"]:
                break
            s["en"] = shortened_text
            s["shortened"] = True
            if synth_fn(s) and src.exists():
                d = dur(src)
            tries += 1

        ratio = d / avail
        tempo = 1.0 if ratio <= 1.0 else min(ratio, HARD_TEMPO)
        jobs.append(
            {
                "id": s["id"],
                "src": src,
                "dst": fitted / f"{s['id']}.wav",
                "d_tts": d,
                "avail": avail,
                "max_slot": max_slot,
                "ratio": ratio,
                "tempo": tempo,
                "shortened": bool(s.get("shortened", False)),
            }
        )

    max_workers = workers or min(8, os.cpu_count() or 4)
    fitted_entries: list[dict[str, Any]] = []
    if jobs:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for entry in tqdm(
                pool.map(_process_fit_job, jobs),
                total=len(jobs),
                desc="Fitting clips",
            ):
                fitted_entries.append(entry)

    report = sorted(fitted_entries + missing_entries, key=lambda item: item["id"])
    (workdir / "timing_report.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8"
    )
    return report


def summarize_timing(report: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute summary metrics from ``timing_report.json``."""
    active = [r for r in report if r.get("action") != "missing"]
    n = len(active)
    if n == 0:
        return {
            "total": 0,
            "pct_untouched": 0.0,
            "pct_atempo": 0.0,
            "pct_shortened": 0.0,
            "pct_trimmed": 0.0,
            "avg_tempo": 1.0,
            "max_tempo": 1.0,
        }

    untouched = sum(1 for r in active if r["tempo"] == 1.0 and not r["shortened"])
    sped = sum(1 for r in active if r["tempo"] > 1.0)
    shortened = sum(1 for r in active if r["shortened"])
    trimmed = sum(1 for r in active if r["trimmed"])
    tempos = [r["tempo"] for r in active]

    return {
        "total": n,
        "pct_untouched": round(100.0 * untouched / n, 1),
        "pct_atempo": round(100.0 * sped / n, 1),
        "pct_shortened": round(100.0 * shortened / n, 1),
        "pct_trimmed": round(100.0 * trimmed / n, 1),
        "avg_tempo": round(sum(tempos) / n, 3),
        "max_tempo": round(max(tempos), 3),
    }


def build_track(segs: list[dict[str, Any]], total_s: float, workdir: Path) -> Path:
    """Assemble fitted clips at absolute timestamps in 10-minute chunks and concat to ``dubbed.wav``."""
    chunks = workdir / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    total_ms = max(1, int(round(total_s * 1000)))
    chunk_ms = CHUNK_S * 1000
    n_chunks = max(1, (total_ms + chunk_ms - 1) // chunk_ms)

    carry: AudioSegment | None = None
    paths: list[Path] = []

    for c in tqdm(range(n_chunks), desc="Assembling"):
        t0_ms = c * chunk_ms
        t0 = t0_ms / 1000.0
        length_ms = min(chunk_ms, total_ms - t0_ms)
        pad_ms = max(20000, len(carry) if carry is not None else 0)
        base = AudioSegment.silent(duration=length_ms + pad_ms, frame_rate=SAMPLE_RATE)

        if carry is not None and len(carry) > 0:
            base = base.overlay(carry, position=0)

        for s in segs:
            if not (t0 <= s["start"] < t0 + CHUNK_S):
                continue
            clip_path = workdir / "fitted" / f"{s['id']}.wav"
            if not clip_path.exists():
                continue
            clip = AudioSegment.from_wav(clip_path)
            fade_ms = min(10, len(clip) // 2)
            if fade_ms > 0:
                clip = clip.fade_in(fade_ms).fade_out(fade_ms)
            pos_ms = max(0, int(round((s["start"] - t0) * 1000)))
            needed = pos_ms + len(clip)
            if needed > len(base):
                base = base + AudioSegment.silent(
                    duration=needed - len(base), frame_rate=SAMPLE_RATE
                )
            base = base.overlay(clip, position=pos_ms)

        out = chunks / f"chunk_{c:03d}.wav"
        base[:length_ms].export(out, format="wav")
        carry = base[length_ms:]
        paths.append(out)

    listing = workdir / "chunks.txt"
    listing.write_text(
        "".join(
            f"file '{p.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n"
            for p in paths
        ),
        encoding="utf-8",
    )
    track = workdir / "dubbed.wav"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            str(track),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg concat failed: {proc.stderr.strip()}")
    return track


def mux(video: Path, track: Path, out: Path) -> None:
    """Mux original video stream (copied) with dubbed audio track (AAC 192k)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video),
            "-i",
            str(track),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed: {proc.stderr.strip()}")


def probe_duration(path: Path) -> float | None:
    """Return media duration in seconds via ffprobe, or None if unavailable."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        val = proc.stdout.strip()
        return float(val) if val else None
    except Exception:
        return None
