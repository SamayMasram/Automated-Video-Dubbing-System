# 06 - QA Checklist

Run on the 3 min dev clip after each significant change, and on slices of the final videos.

## A. Automated sanity checks

- [ ] `transcript.json` has segments; none empty; ids sequential
- [ ] `translated.json` segment count equals transcript count
- [ ] No segment has `en` identical to source text (untranslated)
- [ ] No `en` longer than 3.2 words/second of its slot (will be rushed)
- [ ] `failed.json` empty or tiny
- [ ] Dubbed audio duration is within 0.5 s of video duration
- [ ] `timing_report.json`: share of clips with tempo > 1.35 below ~10%

Quick script ideas: iterate `timing_report.json` and print worst 10 ratios; list segments where `shortened` is true.

## B. Listening checks (do by ear)

| Check | What to listen for | Fix |
|---|---|---|
| Translation | Natural spoken English, not literal | Improve prompt, add context hint |
| Names / numbers | Correct and pronounceable | "Keep proper nouns" rule, glossary |
| Speed | Rushed lines | Lower SOFT_TEMPO, stricter brevity |
| Sync | Speech starts when the speaker starts (check 0:30, 1:30, 2:30 and in long runs at several points) | Verify absolute placement, VAD edges |
| Overlaps | Two clips talking over each other | Trim logic, `GAP_BORROW` |
| Voice | Gender matches speaker; consistent volume | Pitch sampling, loudnorm |
| Silence | Long dead air where the speaker talks | Missing segments: VAD too aggressive, failed TTS |
| Hallucinations | Repeated phrases over music/silence | `no_speech_prob`, dedupe, `condition_on_previous_text=False` |
| Clicks | Pops at clip edges | Fades |
| Video | Original visuals unchanged, A/V in sync | `-c:v copy`, check mux |

## C. Language-specific

- **Hindi:** Hinglish (English words in Hindi speech) should not be mistranslated; check filler words and honorifics are handled naturally.
- **German:** long compound words and sentence-final verbs make English reordering important; check clause ordering still sounds natural.
- **French:** check formal/informal tone matches the original.

## D. Final acceptance (per submission video)

- [ ] Plays end to end on Drive without errors
- [ ] First minute, middle, last minute spot-checked
- [ ] Processing time and hardware recorded
- [ ] Drive link opens in incognito

## Problems and fixes log (template)

| # | Symptom | Cause | Fix | Result |
|---|---|---|---|---|
| 1 | | | | |

Use 2 or 3 entries from this log in the walkthrough.
