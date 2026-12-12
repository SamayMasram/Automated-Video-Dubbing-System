"""Speech transcription using faster-whisper with VAD, deduping, and segment regularization."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from tqdm import tqdm

MIN_SEG, MAX_SEG = 1.0, 12.0
_SENTENCE_END_RE = re.compile(r"[.?!।…]+$")
_CLAUSE_END_RE = re.compile(r"[,;:]+$")


def _resolve_compute_type(device: str) -> str:
    override = os.getenv("DUB_COMPUTE_TYPE")
    if override:
        return override
    if device == "cuda":
        return "float16"
    if device == "cpu":
        return "int8"
    try:
        import ctranslate2

        return "float16" if ctranslate2.get_cuda_device_count() > 0 else "int8"
    except Exception:
        return "int8"


def dedupe(segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop empty segments and consecutive identical texts (Whisper hallucination loops)."""
    out: list[dict[str, Any]] = []
    for seg in segs:
        text = " ".join(str(seg.get("text", "")).split())
        if not text:
            continue
        if out and text == out[-1]["text"]:
            continue
        cleaned = dict(seg)
        cleaned["text"] = text
        out.append(cleaned)
    return out


def _split_by_words(seg: dict[str, Any]) -> list[dict[str, Any]]:
    """Recursively split an oversized segment using word timestamps at punctuation or pauses."""
    dur = seg["end"] - seg["start"]
    words = seg.get("words") or []
    if dur <= MAX_SEG or len(words) < 2:
        return [{k: v for k, v in seg.items() if k != "words"}]

    mid = seg["start"] + dur / 2.0
    best_idx = None
    best_score = float("inf")

    for idx in range(1, len(words)):
        left_end = float(words[idx - 1]["end"])
        right_start = float(words[idx]["start"])
        left_dur = left_end - seg["start"]
        right_dur = seg["end"] - right_start
        if left_dur < MIN_SEG or right_dur < MIN_SEG:
            continue

        word_text = str(words[idx - 1]["word"]).strip()
        gap = max(0.0, right_start - left_end)
        punct_bonus = 0.0
        if _SENTENCE_END_RE.search(word_text):
            punct_bonus = -3.0
        elif _CLAUSE_END_RE.search(word_text):
            punct_bonus = -1.5

        dist_penalty = abs(((left_end + right_start) / 2.0) - mid) / max(dur, 1.0)
        score = dist_penalty + punct_bonus - min(gap, 1.0) * 1.5
        if score < best_score:
            best_score = score
            best_idx = idx

    if best_idx is None:
        best_idx = len(words) // 2

    left_words = words[:best_idx]
    right_words = words[best_idx:]
    left_seg = {
        "start": seg["start"],
        "end": float(left_words[-1]["end"]),
        "text": "".join(str(w["word"]) for w in left_words).strip(),
        "words": left_words,
    }
    right_seg = {
        "start": float(right_words[0]["start"]),
        "end": seg["end"],
        "text": "".join(str(w["word"]) for w in right_words).strip(),
        "words": right_words,
    }

    if not left_seg["text"] or not right_seg["text"]:
        return [{k: v for k, v in seg.items() if k != "words"}]

    return _split_by_words(left_seg) + _split_by_words(right_seg)


def _split_by_text(seg: dict[str, Any]) -> list[dict[str, Any]]:
    """Fallback splitter when word timestamps are unavailable."""
    dur = seg["end"] - seg["start"]
    if dur <= MAX_SEG:
        return [seg]

    text = seg["text"]
    parts = [p.strip() for p in re.split(r"(?<=[.?!।…])\s+", text) if p.strip()]
    if len(parts) < 2:
        words = text.split()
        if len(words) < 2:
            return [seg]
        mid = len(words) // 2
        parts = [" ".join(words[:mid]), " ".join(words[mid:])]

    total_chars = sum(len(p) for p in parts) or 1
    out: list[dict[str, Any]] = []
    cursor = float(seg["start"])
    for idx, part in enumerate(parts):
        share = dur * (len(part) / total_chars)
        end = float(seg["end"]) if idx == len(parts) - 1 else cursor + share
        piece = {"start": cursor, "end": end, "text": part}
        if end - cursor > MAX_SEG and len(part.split()) >= 2:
            out.extend(_split_by_text(piece))
        else:
            out.append(piece)
        cursor = end
    return out


def regularize(segs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split segments > MAX_SEG and merge segments < MIN_SEG into adjacent neighbours."""
    split_segs: list[dict[str, Any]] = []
    for seg in segs:
        dur = seg["end"] - seg["start"]
        if dur > MAX_SEG:
            if seg.get("words"):
                split_segs.extend(_split_by_words(seg))
            else:
                split_segs.extend(_split_by_text(seg))
        else:
            split_segs.append({k: v for k, v in seg.items() if k != "words"})

    merged: list[dict[str, Any]] = []
    for seg in split_segs:
        dur = seg["end"] - seg["start"]
        if (
            merged
            and dur < MIN_SEG
            and (seg["start"] - merged[-1]["end"]) < 0.4
            and (seg["end"] - merged[-1]["start"]) <= MAX_SEG
        ):
            merged[-1]["end"] = seg["end"]
            merged[-1]["text"] = f"{merged[-1]['text']} {seg['text']}".strip()
        else:
            merged.append(dict(seg))

    for seg in merged:
        seg["start"] = round(float(seg["start"]), 3)
        seg["end"] = round(float(seg["end"]), 3)
    return merged


def transcribe(
    wav: Path,
    cache: Path,
    model_size: str = "medium",
    device: str = "auto",
) -> dict[str, Any]:
    """Transcribe ``wav`` with faster-whisper and cache ``transcript.json`` in ``cache``."""
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / "transcript.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))

    from faster_whisper import WhisperModel

    if device == "auto":
        device = "cpu"

    compute = _resolve_compute_type(device)
    model = WhisperModel(model_size, device=device, compute_type=compute)
    segs, info = model.transcribe(
        str(wav),
        task="transcribe",
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
        word_timestamps=True,
    )

    raw: list[dict[str, Any]] = []
    total_s = max(1, round(info.duration))
    with tqdm(total=total_s, unit="s", desc="Transcribing") as bar:
        last = 0
        for s in segs:
            if s.no_speech_prob > 0.6:
                continue
            words = (
                [
                    {"start": w.start, "end": w.end, "word": w.word}
                    for w in s.words
                ]
                if getattr(s, "words", None)
                else None
            )
            raw.append(
                {
                    "start": float(s.start),
                    "end": float(s.end),
                    "text": s.text.strip(),
                    "words": words,
                }
            )
            pos = round(s.end)
            bar.update(max(0, pos - last))
            last = max(last, pos)

    segments = regularize(dedupe(raw))
    for i, s in enumerate(segments):
        s["id"] = i

    data = {
        "language": info.language,
        "duration": round(float(info.duration), 3),
        "segments": segments,
    }
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data
