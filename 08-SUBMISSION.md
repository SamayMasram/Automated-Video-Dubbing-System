# 08 - Submission

## Rules (from the brief)

- Email only: **careers@idealabsdigital.com**
- Links only. **Do not attach videos.**
- Drive sharing: **Anyone with the link can view**
- Do not contact them via Internshala
- Code is reviewed on the call if shortlisted; optionally include a GitHub link and your resume

## Pre-send checklist

- [ ] 30 min dubbed video uploaded; link tested in incognito
- [ ] 2 hr dubbed video uploaded; link tested in incognito
- [ ] Walkthrough (~2 min) uploaded; link tested
- [ ] Source YouTube links ready for both
- [ ] Processing time and hardware noted for both
- [ ] GitHub repo clean, README present, no API keys committed
- [ ] Resume attached (optional)

## Email template

**To:** careers@idealabsdigital.com
**Subject:** Assignment Submission - Automated Video Dubbing - [Your Name]

```
Hello,

I'm [Name], applying for the Agentic AI Developer internship. My
submission is below. All Drive links are set to "Anyone with the link
can view".

1. Hindi video (~30 min)
   Source:          <YouTube link>
   Dubbed output:   <Drive link>
   Processing time: XX min (hardware: ..., model: ..., concurrency: ...)

2. German/French video (~2 hr)
   Source:          <YouTube link>
   Dubbed output:   <Drive link>
   Processing time: XX min (hardware: ..., model: ..., concurrency: ...)

3. Walkthrough (~2 min): <Drive link>

Pipeline: yt-dlp -> faster-whisper -> LLM translation -> edge-tts ->
timing fit (atempo / shorten / gap borrow) -> ffmpeg mux.

GitHub: <link>
Resume attached.

Thank you,
[Name] | [Phone]
```

## After sending

- Keep the repo and `work/` outputs intact for the call.
- Re-read 07-WALKTHROUGH-SCRIPT.md's call-prep list.
- Reply only by email.
