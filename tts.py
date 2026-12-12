"""Text-to-speech synthesis using async edge-tts with pitch-based voice selection and retries."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np
from tqdm import tqdm

MALE, FEMALE = "en-US-GuyNeural", "en-US-JennyNeural"


def pick_voice(wav: Path, duration: float, n: int = 5) -> str:
    """Estimate speaker median F0 across sample windows and pick a male or female neural voice."""
    if duration <= 0:
        return MALE

    import librosa

    f0s: list[float] = []
    win_dur = min(30.0, max(1.0, duration / max(1, n)))
    for k in range(n):
        center = duration * (k + 0.5) / n
        offset = max(0.0, min(center - win_dur / 2.0, max(0.0, duration - win_dur)))
        y, sr = librosa.load(str(wav), sr=16000, offset=offset, duration=win_dur)
        if y.size == 0:
            continue
        f0, _, _ = librosa.pyin(y, fmin=70, fmax=350, sr=sr)
        if f0 is not None:
            valid = f0[~np.isnan(f0)]
            if valid.size > 0:
                f0s.extend(valid.tolist())

    median = float(np.median(f0s)) if f0s else 120.0
    return MALE if median < 165.0 else FEMALE


async def _one(
    sem: asyncio.Semaphore,
    seg: dict[str, Any],
    voice: str,
    outdir: Path,
    rate: str = "+0%",
    retries: int = 5,
    force: bool = False,
) -> tuple[int, bool]:
    path = outdir / f"{seg['id']}.mp3"
    if not force and path.exists() and path.stat().st_size > 0:
        return seg["id"], True

    text = str(seg.get("en", "")).strip()
    if not text:
        return seg["id"], True

    async with sem:
        delay = 1
        for attempt in range(retries):
            try:
                await edge_tts.Communicate(text, voice, rate=rate).save(str(path))
                if path.exists() and path.stat().st_size > 0:
                    return seg["id"], True
            except Exception:
                path.unlink(missing_ok=True)
            if attempt < retries - 1:
                await asyncio.sleep(delay)
                delay *= 2

    path.unlink(missing_ok=True)
    return seg["id"], False


async def _all(
    segs: list[dict[str, Any]],
    voice: str,
    outdir: Path,
    concurrency: int,
) -> list[tuple[int, bool]]:
    sem = asyncio.Semaphore(max(1, concurrency))
    tasks = [_one(sem, s, voice, outdir) for s in segs if str(s.get("en", "")).strip()]
    if not tasks:
        return []

    results: list[tuple[int, bool]] = []
    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Synthesizing"):
        results.append(await fut)
    return results


def synthesize(
    segs: list[dict[str, Any]],
    voice: str,
    workdir: Path,
    concurrency: int = 6,
) -> list[int]:
    """Synthesize all segments with non-empty ``en`` text; return list of failed segment IDs."""
    outdir = workdir / "tts"
    outdir.mkdir(parents=True, exist_ok=True)
    res = asyncio.run(_all(segs, voice, outdir, concurrency))
    return [seg_id for seg_id, ok in res if not ok]


def synth_one(seg: dict[str, Any], voice: str, workdir: Path) -> bool:
    """Force re-synthesis of a single segment (used after LLM shortening)."""
    outdir = workdir / "tts"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{seg['id']}.mp3"
    path.unlink(missing_ok=True)

    async def _run() -> tuple[int, bool]:
        return await _one(asyncio.Semaphore(1), seg, voice, outdir, force=True)

    _, ok = asyncio.run(_run())
    return ok
