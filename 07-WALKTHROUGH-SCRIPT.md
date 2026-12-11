# 07 - Walkthrough Video Script (~2:00)

Format: screen recording with 3 simple slides (pipeline diagram, timing diagram, results table) and short before/after audio clips. Speak calmly; aim for ~270 words total.

| Time | Visual | Say |
|---|---|---|
| 0:00-0:15 | Pipeline diagram | "This tool takes a YouTube URL in any language and outputs the same video with natural English audio. Six stages: download, transcribe, translate, synthesize, fit and mix, mux." |
| 0:15-0:45 | Code layout, then diagram | "I used faster-whisper with VAD for speed and fewer hallucinations. I transcribe in the source language, then translate with an LLM in batches of twenty with previous lines as context, giving each line's duration so the English stays speakable. This beats Whisper's built-in translation for Hindi. For voice I use edge-tts, choosing male or female by estimating the speaker's pitch." |
| 0:45-1:20 | Timing slide + 10 s before/after clip | "Timing is the hard part, since English runs longer. For each segment I compare the speech length with its time slot plus up to half a second of the following silence. If it fits, I leave it. Slightly long, I speed it with atempo up to 1.35. Longer than that, I ask the LLM to shorten the line and re-synthesize before resorting to a capped 1.5x. Every clip is placed at its absolute timestamp, so no drift builds up over two hours, and clips never overlap." |
| 1:20-1:45 | Cache folder, results table | "For the two-hour video, every stage caches to disk so a crash resumes, TTS runs concurrently with retries, and audio is assembled in ten-minute chunks to keep memory flat. The 30-minute video took X minutes and the two-hour one Y, on [hardware]." |
| 1:45-2:00 | Limitations slide | "Next I would add diarization for different voices per speaker, Demucs to keep background music, and voice cloning. Thanks for watching." |

## Recording tips

- Record 2-3 takes; keep the best. Trim to under 2:15.
- Put exact processing numbers on screen.
- Play 5-10 s of original vs dubbed for one segment to prove quality.
- Mention one real problem and fix from your QA log (shows engineering judgement).
- Upload to Drive, share "Anyone with the link can view".

## Prepare for the 15 minute call (if shortlisted)

Be ready to explain: why each library; what the data schemas are; the timing decision table; what fails and how you handle it; how you would add diarization; how you would test; complexity and memory behaviour for long videos.
