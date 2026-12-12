"""Download YouTube videos (or ingest local media) and extract 16 kHz mono WAV audio."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path


def is_local_file(source: str) -> bool:
    """Return True if ``source`` points to an existing local file."""
    return Path(source).is_file()


def _sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._-")
    return cleaned or "video"


def video_id(url: str, cookies_from_browser: str | None = None) -> str:
    """Return a stable directory-safe identifier for a YouTube URL or local file."""
    if is_local_file(url):
        return _sanitize_id(Path(url).stem)

    if url.strip().startswith("<") and url.strip().endswith(">"):
        raise ValueError(
            f"Placeholder URL '{url}' provided. Pass a real YouTube URL or an existing local video file path."
        )

    cmd = ["yt-dlp", "--get-id"]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    cmd.append(url)

    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        err = out.stderr.strip() or f"exit status {out.returncode}"
        raise RuntimeError(f"yt-dlp --get-id failed for '{url}': {err}")
    lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"yt-dlp did not return a video id for {url}")
    return _sanitize_id(lines[0])


def _run_ffmpeg(args: list[str]) -> None:
    proc = subprocess.run(["ffmpeg", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()}")


def download(
    url: str,
    workdir: Path,
    cookies_from_browser: str | None = None,
) -> tuple[Path, Path]:
    """Ensure ``video.mp4`` and 16 kHz mono ``audio.wav`` exist inside ``workdir``."""
    workdir.mkdir(parents=True, exist_ok=True)
    video = workdir / "video.mp4"
    wav = workdir / "audio.wav"

    if not video.exists():
        if is_local_file(url):
            src = Path(url)
            if src.suffix.lower() == ".mp4":
                shutil.copy2(src, video)
            else:
                _run_ffmpeg(
                    ["-y", "-i", str(src), "-c:v", "copy", "-c:a", "aac", str(video)]
                )
        else:
            cmd = [
                "yt-dlp",
                "-f",
                "137+140/bv*+ba/b",
                "--merge-output-format",
                "mp4",
                "-o",
                str(workdir / "video.%(ext)s"),
            ]
            if cookies_from_browser:
                cmd.extend(["--cookies-from-browser", cookies_from_browser])
            cmd.append(url)
            subprocess.run(cmd, check=True)

            if not video.exists():
                candidates = sorted(workdir.glob("video.*"))
                if not candidates:
                    raise FileNotFoundError(f"Downloaded video not found in {workdir}")
                _run_ffmpeg(
                    [
                        "-y",
                        "-i",
                        str(candidates[0]),
                        "-c:v",
                        "copy",
                        "-c:a",
                        "aac",
                        str(video),
                    ]
                )

    if not wav.exists():
        _run_ffmpeg(
            [
                "-y",
                "-i",
                str(video),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(wav),
            ]
        )

    return video, wav
