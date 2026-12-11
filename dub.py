"""CLI entry point and 6-stage orchestration for the Automated Video Dubbing System."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import downloader
import mixer
import transcriber
import translator
import tts

T = TypeVar("T")


def stage(n: int, total: int, name: str) -> None:
    print(f"\n[{n}/{total}] {name}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Dub a YouTube video (or local video file) into natural spoken English."
    )
    ap.add_argument("url", help="YouTube URL or path to a local video file")
    ap.add_argument("--out", default="dubbed.mp4", help="Output MP4 path (default: dubbed.mp4)")
    ap.add_argument("--model", default="medium", help="faster-whisper model size (default: medium)")
    ap.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device (default: auto)",
    )
    ap.add_argument("--voice", default=None, help="Override edge-tts voice (e.g. en-US-GuyNeural)")
    ap.add_argument("--concurrency", type=int, default=6, help="Max concurrent TTS requests (default: 6)")
    ap.add_argument("--workdir", default="work", help="Cache/working directory root (default: work)")
    ap.add_argument("--resume", action="store_true", help="Resume from cached stages (default behavior)")
    ap.add_argument("--fresh", action="store_true", help="Delete cached workdir for this video before running")
    ap.add_argument(
        "--cookies-from-browser",
        default=None,
        help="Browser name for yt-dlp --cookies-from-browser (e.g. chrome)",
    )
    ap.add_argument(
        "--context",
        default=None,
        help="Optional domain/topic hint for translation (e.g. 'machine learning lecture')",
    )
    return ap


def _save_translated(wd: Path, data: dict[str, Any]) -> None:
    (wd / "translated.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)

    timings: dict[str, float] = {}
    t_all = time.time()

    def timed(name: str, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        t0 = time.time()
        res = fn(*args, **kwargs)
        timings[name] = time.time() - t0
        return res

    vid = downloader.video_id(a.url, cookies_from_browser=a.cookies_from_browser)
    wd = Path(a.workdir) / vid
    if a.fresh and wd.exists():
        print(f"Clearing cache directory: {wd}")
        shutil.rmtree(wd)
    wd.mkdir(parents=True, exist_ok=True)

    stage(1, 6, "Downloading")
    video, wav = timed("download", downloader.download, a.url, wd, a.cookies_from_browser)

    stage(2, 6, "Transcribing")
    tr = timed("transcribe", transcriber.transcribe, wav, wd, a.model, a.device)
    print(
        f"Detected language: {tr['language']}, "
        f"{len(tr['segments'])} segments, {tr['duration']:.1f}s"
    )

    stage(3, 6, "Translating")
    tl = timed("translate", translator.translate, tr, wd, a.context)

    stage(4, 6, "Synthesizing")
    voice = a.voice or tl.get("voice") or tts.pick_voice(wav, tr["duration"])
    if tl.get("voice") != voice:
        tl["voice"] = voice
        _save_translated(wd, tl)
    print(f"Voice: {voice}")

    segs = tl["segments"]
    failed = timed("tts", tts.synthesize, segs, voice, wd, a.concurrency)
    if failed:
        print(f"Retrying {len(failed)} failed TTS segment(s)...")
        retry_segs = [s for s in segs if s["id"] in failed]
        t_retry = time.time()
        failed = tts.synthesize(retry_segs, voice, wd, min(2, a.concurrency))
        timings["tts"] += time.time() - t_retry
    (wd / "failed.json").write_text(json.dumps(failed, indent=1), encoding="utf-8")
    if failed:
        print(f"[warn] {len(failed)} segment(s) still failed TTS; see {wd / 'failed.json'}")

    stage(5, 6, "Fitting and mixing")
    synth_one = lambda s: tts.synth_one(s, voice, wd)
    report = timed("fit", mixer.fit_all, segs, wd, translator.shorten, synth_one)
    _save_translated(wd, tl)
    track = timed("assemble", mixer.build_track, segs, tr["duration"], wd)

    stage(6, 6, "Muxing")
    out_path = Path(a.out)
    timed("mux", mixer.mux, video, track, out_path)

    total = time.time() - t_all
    stats = mixer.summarize_timing(report)

    print("\n=== Stage Timing ===")
    for k, v in timings.items():
        print(f"{k:<12}{v / 60:7.2f} min ({v:6.1f}s)")
    print(f"{'TOTAL':<12}{total / 60:7.2f} min ({total:6.1f}s)")

    print("\n=== Timing Fit Summary ===")
    print(
        f"Clips: {stats['total']} | "
        f"untouched: {stats['pct_untouched']}% | "
        f"atempo: {stats['pct_atempo']}% | "
        f"shortened: {stats['pct_shortened']}% | "
        f"trimmed: {stats['pct_trimmed']}%"
    )
    print(f"Tempo avg: {stats['avg_tempo']}x | max: {stats['max_tempo']}x")

    src_dur = mixer.probe_duration(video)
    out_dur = mixer.probe_duration(out_path)
    if src_dur is not None and out_dur is not None:
        drift = abs(out_dur - src_dur)
        print(f"Duration check: source={src_dur:.2f}s, output={out_dur:.2f}s, diff={drift:.2f}s")
        if drift > 0.5:
            print("[warn] Output duration differs from source by more than 0.5s")

    print(f"\nSaved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
