# 04 - Timing Algorithm

Graders weigh sync heavily. English is usually longer than the source, so naive placement overlaps or sounds rushed. This is the strategy.

## Definitions

For each segment `i` with `start_i`, `end_i`:

- `d_orig = end_i - start_i`
- `gap_i = start_{i+1} - end_i` (use `MAX_GAP` for the last segment)
- `borrow_i = min(max(gap_i, 0), GAP_BORROW)` with `GAP_BORROW = 0.5 s`
- `available_i = d_orig + borrow_i`
- `d_tts` = duration of the generated clip
- `ratio = d_tts / available_i`

## Constants (tunable)

| Name | Default | Meaning |
|---|---|---|
| `GAP_BORROW` | 0.5 s | Max silence after the segment a clip may use |
| `SOFT_TEMPO` | 1.35 | Above this, try shortening text first |
| `HARD_TEMPO` | 1.5 | Absolute speed-up cap |
| `MIN_SEG` | 1.0 s | Merge segments shorter than this |
| `MAX_SEG` | 12 s | Split segments longer than this |

## Decision table

| Condition | Action |
|---|---|
| `ratio <= 1.0` | Place at `start`, no change. Never slow down (sounds drawn out). Silence pads the rest |
| `1.0 < ratio <= SOFT_TEMPO` | `atempo = ratio` |
| `ratio > SOFT_TEMPO` | Ask LLM to shorten the English line to fit `available * 0.95`; regenerate TTS; re-measure; loop up to 2 times |
| Still `> SOFT_TEMPO` after shortening | `atempo = min(ratio, HARD_TEMPO)` |
| Still `> available` after HARD cap | Allow overrun into the next gap only if it does not reach the next `start`; otherwise trim the tail with a 60 ms fade-out and log a warning |

## Rules

1. **Absolute placement.** Every clip is overlaid at `start_i`. Never concatenate clips; drift would accumulate over 2 hours.
2. **No overlap.** A clip may not extend past `start_{i+1}`.
3. **atempo range.** The filter accepts 0.5-2.0. Our cap of 1.5 stays inside it, but a helper chains filters for generality.
4. **Short fade.** 10 ms fade-in and fade-out on each clip to avoid clicks.
5. **Normalize loudness** per clip to a common target (e.g. `loudnorm` or simple RMS match) so volume is consistent.

## Pseudocode

```python
def fit(seg, nxt_start, tts_path, shorten_fn, synth_fn):
    avail = (seg.end - seg.start) + min(max(nxt_start - seg.end, 0), GAP_BORROW)
    d = duration(tts_path)
    tries = 0
    while d / avail > SOFT_TEMPO and tries < 2:
        seg.en = shorten_fn(seg.en, target_seconds=avail * 0.95)
        tts_path = synth_fn(seg)
        d = duration(tts_path); tries += 1
    ratio = d / avail
    if ratio <= 1.0:
        return tts_path, 1.0
    tempo = min(ratio, HARD_TEMPO)
    return atempo(tts_path, tempo), tempo
```

## Chunked assembly

```
for chunk in range(0, duration, 600 s):
    base = silent(600 s)
    for clip in clips whose start in [chunk, chunk+600):
        base = base.overlay(clip, position=(start - chunk) * 1000)
    export chunks/chunk_{n}.wav
ffmpeg concat chunks -> dubbed.wav
```

A clip that begins near a chunk end and spills over: carry the tail into the next chunk (or end the chunk at the segment boundary). The simplest approach is to make every chunk 600 s plus 5 s of overlap padding and trim, or choose chunk edges at the largest silence near 600 s multiples. The reference code in [03-MODULES.md](03-MODULES.md) clamps clips to the chunk end after checking that no segment straddles the edge.

## Metrics to report in the walkthrough

- % of clips untouched, % atempo'd, % shortened, % trimmed
- Average and max tempo
- Total drift at the end (should be 0 by construction; verify audio duration equals video duration)

These come from `timing_report.json`.

## Tuning checklist

- Dub sounds rushed: lower `SOFT_TEMPO` to 1.25 and make the translation prompt stricter on brevity
- Too many gaps of silence: raise `GAP_BORROW` to 0.8 s, or merge short segments
- Overlaps: confirm clip trim logic and segment `end` values from VAD
