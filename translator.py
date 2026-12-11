"""Batched LLM translation with surrounding context, duration hints, and strict count validation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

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


def _parse(text: str, n: int) -> list[str]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        arr = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("no JSON array in LLM response")
        arr = json.loads(cleaned[start : end + 1])

    if not (isinstance(arr, list) and len(arr) == n):
        raise ValueError(f"count mismatch: expected {n}, got {len(arr) if isinstance(arr, list) else type(arr)}")
    return [str(x).strip() for x in arr]


def translate_batch(
    batch: list[dict[str, Any]],
    prev: list[dict[str, Any]],
    lang: str,
    context_hint: str | None = None,
) -> list[str]:
    """Translate a batch of segments, falling back to per-segment calls on validation errors."""
    system = SYSTEM
    if context_hint:
        system = f"{SYSTEM}\nVideo context: {context_hint}"

    ctx = "\n".join(f"- {p['text']} => {p['en']}" for p in prev)
    lines = [
        {
            "i": i,
            "seconds": round(max(0.2, s["end"] - s["start"]), 1),
            "text": s["text"],
        }
        for i, s in enumerate(batch)
    ]
    user = (
        f"Source language: {lang}\n"
        f"Previous lines for context:\n{ctx or '(none)'}\n\n"
        f"Translate these {len(batch)} lines:\n"
        f"{json.dumps(lines, ensure_ascii=False)}"
    )

    for _ in range(3):
        try:
            return _parse(complete(system, user), len(batch))
        except Exception:
            continue

    out: list[str] = []
    for s in batch:
        one_payload = json.dumps(
            [
                {
                    "i": 0,
                    "seconds": round(max(0.2, s["end"] - s["start"]), 1),
                    "text": s["text"],
                }
            ],
            ensure_ascii=False,
        )
        one_user = f"Source language: {lang}\nTranslate this 1 line:\n{one_payload}"
        try:
            out.append(_parse(complete(system, one_user), 1)[0])
        except Exception:
            out.append("")
    return out


def shorten(text_en: str, target_seconds: float) -> str:
    """Ask the LLM to condense an English line so it fits within ``target_seconds``."""
    words = max(3, int(target_seconds * 2.5))
    resp = complete(
        "Shorten the English line, keeping meaning and natural spoken tone. Return only the shortened line.",
        f"Max {words} words:\n{text_en}",
    )
    return resp.strip().strip('"').strip("'")


def translate(
    transcript: dict[str, Any],
    cache: Path,
    context_hint: str | None = None,
) -> dict[str, Any]:
    """Translate all segments in ``transcript`` and cache ``translated.json`` in ``cache``."""
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / "translated.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))

    segs = transcript["segments"]
    done: list[dict[str, Any]] = []
    for i in tqdm(range(0, len(segs), BATCH), desc="Translating"):
        batch = [dict(s) for s in segs[i : i + BATCH]]
        ens = translate_batch(
            batch,
            done[-CONTEXT:],
            transcript["language"],
            context_hint=context_hint,
        )
        for s, en in zip(batch, ens):
            s["en"] = en
            s["shortened"] = False
        done.extend(batch)

    data = {**transcript, "segments": done}
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data
