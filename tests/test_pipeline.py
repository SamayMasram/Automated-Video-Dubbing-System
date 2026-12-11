"""Unit and mocked integration tests for the Automated Video Dubbing System."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Provide lightweight stub modules only when optional media dependencies are not installed
# in the test runner environment, so core logic tests can run anywhere.
if "pydub" not in sys.modules:
    try:
        import pydub  # noqa: F401
    except ImportError:
        pydub_stub = types.ModuleType("pydub")

        class _FakeAudioSegment:
            def __init__(self, duration_ms: int = 1000, dbfs: float = -20.0, max_dbfs: float = -3.0):
                self._ms = duration_ms
                self.dBFS = dbfs
                self.max_dBFS = max_dbfs

            def __len__(self) -> int:
                return self._ms

            def __getitem__(self, item):
                if isinstance(item, slice):
                    start = 0 if item.start is None else item.start
                    stop = self._ms if item.stop is None else min(self._ms, item.stop)
                    return _FakeAudioSegment(max(0, stop - start), self.dBFS, self.max_dBFS)
                raise TypeError("unsupported index")

            def __add__(self, other):
                return _FakeAudioSegment(self._ms + len(other), self.dBFS, self.max_dBFS)

            def set_frame_rate(self, _sr):
                return self

            def set_channels(self, _ch):
                return self

            def apply_gain(self, _g):
                return self

            def fade_in(self, _ms):
                return self

            def fade_out(self, _ms):
                return self

            def overlay(self, _other, position=0):
                return self

            def export(self, path, format="wav"):
                Path(path).write_bytes(b"RIFFfakewav")

            @classmethod
            def from_file(cls, _path):
                return cls(1000)

            @classmethod
            def from_wav(cls, _path):
                return cls(1000)

            @classmethod
            def silent(cls, duration=1000, frame_rate=44100):
                return cls(int(duration), dbfs=float("-inf"))

        pydub_stub.AudioSegment = _FakeAudioSegment
        sys.modules["pydub"] = pydub_stub

for _mod_name in ("edge_tts", "librosa"):
    if _mod_name not in sys.modules:
        try:
            __import__(_mod_name)
        except ImportError:
            sys.modules[_mod_name] = types.ModuleType(_mod_name)

import downloader
import dub
import llm
import mixer
import transcriber
import translator


def test_downloader_local_video_id_and_cached_download(tmp_path: Path):
    src = tmp_path / "My Sample Video (1).mp4"
    src.write_bytes(b"fake-mp4")
    assert downloader.is_local_file(str(src))
    assert downloader.video_id(str(src)) == "My_Sample_Video_1"

    wd = tmp_path / "work" / "My_Sample_Video_1"
    wd.mkdir(parents=True)
    # Pre-create audio.wav so ffmpeg is not invoked when testing copy/cache behavior
    (wd / "audio.wav").write_bytes(b"fake-wav")

    video, wav = downloader.download(str(src), wd)
    assert video == wd / "video.mp4"
    assert wav == wd / "audio.wav"
    assert video.read_bytes() == b"fake-mp4"

    with pytest.raises(ValueError, match="Placeholder URL"):
        downloader.video_id("<3-min-youtube-url>")


def test_transcriber_dedupe_and_regularize_merge_and_split():
    raw = [
        {"start": 0.0, "end": 2.0, "text": "Hello   world"},
        {"start": 2.1, "end": 3.0, "text": "Hello world"},  # consecutive duplicate -> drop
        {"start": 3.1, "end": 3.7, "text": "Short tail."},  # < MIN_SEG, gap 0.1 -> merge? Wait: gap from 2.0 is 1.1s
        {"start": 4.0, "end": 5.5, "text": "Second line."},
        {"start": 5.6, "end": 6.2, "text": "Tiny."},  # < MIN_SEG, gap 0.1 -> merges into 4.0..5.5
    ]
    deduped = transcriber.dedupe(raw)
    assert [s["text"] for s in deduped] == [
        "Hello world",
        "Short tail.",
        "Second line.",
        "Tiny.",
    ]

    reg = transcriber.regularize(deduped)
    assert len(reg) == 3
    assert reg[2]["start"] == 4.0
    assert reg[2]["end"] == 6.2
    assert reg[2]["text"] == "Second line. Tiny."


def test_transcriber_splits_long_segment_with_words():
    words = [
        {"start": 0.0, "end": 2.5, "word": " First"},
        {"start": 2.5, "end": 5.0, "word": " sentence"},
        {"start": 5.0, "end": 7.5, "word": " ends."},
        {"start": 8.0, "end": 10.5, "word": " Second"},
        {"start": 10.5, "end": 13.0, "word": " sentence"},
        {"start": 13.0, "end": 15.0, "word": " here."},
    ]
    segs = [
        {
            "start": 0.0,
            "end": 15.0,
            "text": "First sentence ends. Second sentence here.",
            "words": words,
        }
    ]
    reg = transcriber.regularize(segs)
    assert len(reg) == 2
    assert reg[0]["end"] == 7.5
    assert reg[1]["start"] == 8.0
    assert "words" not in reg[0]


def test_llm_detect_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DUB_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(llm.MissingAPIKeyError):
        llm._detect_provider()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert llm._detect_provider() == "gemini"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-ant")
    assert llm._detect_provider() == "anthropic"

    monkeypatch.setenv("DUB_LLM_PROVIDER", "gemini")
    assert llm._detect_provider() == "gemini"


def test_translator_parse_and_fallback_and_cache(tmp_path: Path):
    assert translator._parse('```json\n["Hi", "Bye"]\n```', 2) == ["Hi", "Bye"]
    assert translator._parse('Sure! Here it is:\n["One", "Two"]', 2) == ["One", "Two"]
    with pytest.raises(ValueError):
        translator._parse('["Only one"]', 2)

    transcript = {
        "language": "hi",
        "duration": 10.0,
        "segments": [
            {"id": 0, "start": 0.0, "end": 2.0, "text": "नमस्ते"},
            {"id": 1, "start": 2.5, "end": 5.0, "text": "कैसे हो"},
        ],
    }

    # First 3 batch attempts fail count validation, then 2 single-line calls succeed
    responses = iter(["bad", "[]", "[1]", '["Hello"]', '["How are you?"]'])
    with patch("translator.complete", side_effect=lambda _s, _u: next(responses)):
        tl = translator.translate(transcript, tmp_path)

    assert [s["en"] for s in tl["segments"]] == ["Hello", "How are you?"]
    assert (tmp_path / "translated.json").exists()

    # Subsequent call hits cache and does not invoke LLM
    with patch("translator.complete", side_effect=AssertionError("should use cache")):
        tl2 = translator.translate(transcript, tmp_path)
    assert tl2 == tl


def test_mixer_atempo_filter_chaining():
    captured_cmds = []

    def fake_run(cmd, **_kw):
        captured_cmds.append(cmd)
        return MagicMock(returncode=0, stderr="")

    with patch("mixer.subprocess.run", side_effect=fake_run):
        mixer.atempo(Path("in.mp3"), Path("out.wav"), 3.0)
        mixer.atempo(Path("in.mp3"), Path("out.wav"), 0.25)

    assert "atempo=2.0,atempo=1.5000" in captured_cmds[0]
    assert "atempo=0.5,atempo=0.5000" in captured_cmds[1]


def test_mixer_fit_all_decision_table_and_trim(tmp_path: Path):
    tts_dir = tmp_path / "tts"
    tts_dir.mkdir()
    for i in range(4):
        (tts_dir / f"{i}.mp3").write_bytes(b"fake")

    segs = [
        {"id": 0, "start": 0.0, "end": 2.0, "text": "a", "en": "ok", "shortened": False},
        {"id": 1, "start": 2.5, "end": 4.0, "text": "b", "en": "slightly long", "shortened": False},
        {"id": 2, "start": 4.5, "end": 6.0, "text": "c", "en": "way too long line here", "shortened": False},
        {"id": 3, "start": 6.0, "end": 7.0, "text": "d", "en": "still too long", "shortened": False},
    ]

    # Segment durations:
    # id 0: avail=2.5, d=2.0 -> ratio=0.80 -> keep (1.0)
    # id 1: avail=2.0, d=2.4 -> ratio=1.20 -> atempo 1.20
    # id 2: avail=1.5 (gap=0 to id 3 at 6.0), d=3.0 -> ratio=2.0 > 1.35 -> shorten -> new d=1.4 -> keep
    # id 3: avail=1.5 (last seg, +0.5), d=3.0 -> ratio=2.0 > 1.35 -> shorten twice, stays 3.0 -> cap 1.5x -> 2.0s > max_slot=1.5 -> trimmed!
    durations = {
        "0.mp3": 2.0,
        "1.mp3": 2.4,
        "2.mp3": 3.0,
        "3.mp3": 3.0,
    }
    shorten_calls = []

    def fake_dur(path: Path) -> float:
        return durations[path.name]

    def fake_shorten(text: str, _target: float) -> str:
        shorten_calls.append(text)
        return f"short: {text}"

    def fake_synth(seg: dict) -> bool:
        if seg["id"] == 2:
            durations["2.mp3"] = 1.4
        return True

    def fake_atempo(_src: Path, dst: Path, _tempo: float) -> None:
        dst.write_bytes(b"fake")

    class _FakeClip:
        def __init__(self, ms: int):
            self.ms = ms
            self.dBFS = -20.0
            self.max_dBFS = -3.0

        def __len__(self) -> int:
            return self.ms

        def __getitem__(self, item):
            stop = self.ms if item.stop is None else min(self.ms, item.stop)
            start = 0 if item.start is None else item.start
            return _FakeClip(max(0, stop - start))

        def set_frame_rate(self, _sr):
            return self

        def set_channels(self, _ch):
            return self

        def apply_gain(self, _g):
            return self

        def fade_out(self, _ms):
            return self

        def export(self, p, format="wav"):
            Path(p).write_bytes(b"wav")

    def fake_load_any(path: Path):
        if str(path).endswith(".wav"):
            seg_id = int(Path(path).stem)
            d_in = durations[f"{seg_id}.mp3"]
            tempo = 1.2 if seg_id == 1 else 1.5
            return _FakeClip(int(round(d_in / tempo * 1000)))
        return _FakeClip(int(round(durations[Path(path).name] * 1000)))

    with (
        patch("mixer.dur", side_effect=fake_dur),
        patch("mixer.atempo", side_effect=fake_atempo),
        patch("mixer.AudioSegment.from_file", side_effect=fake_load_any),
        patch("mixer.AudioSegment.from_wav", side_effect=fake_load_any),
    ):
        report = mixer.fit_all(segs, tmp_path, fake_shorten, fake_synth, workers=1)

    assert len(report) == 4
    assert report[0]["action"] == "keep" and report[0]["tempo"] == 1.0
    assert report[1]["action"] == "atempo" and report[1]["tempo"] == 1.2
    assert report[2]["shortened"] is True and report[2]["action"] == "shortened"
    assert report[3]["shortened"] is True and report[3]["tempo"] == 1.5 and report[3]["trimmed"] is True

    stats = mixer.summarize_timing(report)
    assert stats["total"] == 4
    assert stats["max_tempo"] == 1.5
    assert (tmp_path / "timing_report.json").exists()


def test_dub_cli_end_to_end_mocked(tmp_path: Path):
    src_video = tmp_path / "demo.mp4"
    src_video.write_bytes(b"video")
    out_video = tmp_path / "out.mp4"
    work_root = tmp_path / "work"

    # Pre-populate a stale file to verify --fresh deletes it
    stale_dir = work_root / "demo"
    stale_dir.mkdir(parents=True)
    (stale_dir / "stale.txt").write_text("old", encoding="utf-8")

    fake_tr = {
        "language": "hi",
        "duration": 5.0,
        "segments": [{"id": 0, "start": 0.5, "end": 2.5, "text": "नमस्ते"}],
    }

    def fake_download(_url, wd, _cookies):
        wd.mkdir(parents=True, exist_ok=True)
        v = wd / "video.mp4"
        w = wd / "audio.wav"
        v.write_bytes(b"v")
        w.write_bytes(b"w")
        return v, w

    def fake_translate(tr, wd, _ctx):
        tl = {
            **tr,
            "segments": [{**tr["segments"][0], "en": "Hello there", "shortened": False}],
        }
        (wd / "translated.json").write_text(json.dumps(tl), encoding="utf-8")
        return tl

    def fake_synthesize(segs, _voice, wd, _conc):
        tts_dir = wd / "tts"
        tts_dir.mkdir(exist_ok=True)
        # Fail on first call when concurrency==6, succeed on retry when concurrency==2
        if _conc == 6:
            return [s["id"] for s in segs]
        for s in segs:
            (tts_dir / f"{s['id']}.mp3").write_bytes(b"mp3")
        return []

    def fake_fit_all(segs, wd, _shorten, _synth):
        rep = [{"id": 0, "d_tts": 1.8, "available": 2.5, "ratio": 0.72, "tempo": 1.0, "action": "keep", "shortened": False, "trimmed": False}]
        (wd / "timing_report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    def fake_build_track(_segs, _dur, wd):
        t = wd / "dubbed.wav"
        t.write_bytes(b"wav")
        return t

    def fake_mux(_v, _t, out):
        out.write_bytes(b"dubbed-mp4")

    with (
        patch("downloader.download", side_effect=fake_download),
        patch("transcriber.transcribe", return_value=fake_tr),
        patch("translator.translate", side_effect=fake_translate),
        patch("tts.pick_voice", return_value="en-US-GuyNeural"),
        patch("tts.synthesize", side_effect=fake_synthesize),
        patch("mixer.fit_all", side_effect=fake_fit_all),
        patch("mixer.build_track", side_effect=fake_build_track),
        patch("mixer.mux", side_effect=fake_mux),
        patch("mixer.probe_duration", return_value=5.0),
    ):
        rc = dub.main(
            [
                str(src_video),
                "--out",
                str(out_video),
                "--workdir",
                str(work_root),
                "--fresh",
            ]
        )

    assert rc == 0
    assert out_video.exists()
    assert not (stale_dir / "stale.txt").exists()
    assert json.loads((stale_dir / "failed.json").read_text(encoding="utf-8")) == []
    saved_tl = json.loads((stale_dir / "translated.json").read_text(encoding="utf-8"))
    assert saved_tl["voice"] == "en-US-GuyNeural"


def test_mixer_build_track_chunks_and_carry(tmp_path: Path):
    fitted = tmp_path / "fitted"
    fitted.mkdir()
    (fitted / "0.wav").write_bytes(b"wav0")
    (fitted / "1.wav").write_bytes(b"wav1")

    segs = [
        {"id": 0, "start": 599.5, "end": 601.0},  # straddles 600s chunk boundary
        {"id": 1, "start": 602.0, "end": 604.0},
    ]

    recorded_cmds = []

    def fake_concat(cmd, **_kw):
        recorded_cmds.append(cmd)
        return MagicMock(returncode=0, stderr="")

    with (
        patch("mixer.AudioSegment.from_wav", side_effect=lambda _p: mixer.AudioSegment.silent(duration=1500)),
        patch("mixer.subprocess.run", side_effect=fake_concat),
    ):
        track = mixer.build_track(segs, 610.0, tmp_path)

    assert track == tmp_path / "dubbed.wav"
    assert (tmp_path / "chunks" / "chunk_000.wav").exists()
    assert (tmp_path / "chunks" / "chunk_001.wav").exists()
    listing = (tmp_path / "chunks.txt").read_text(encoding="utf-8")
    assert "chunk_000.wav" in listing and "chunk_001.wav" in listing
    assert "-f" in recorded_cmds[0] and "concat" in recorded_cmds[0]


def test_tts_pick_voice_and_synthesize_cache(tmp_path: Path):
    import numpy as np
    import tts

    with (
        patch("tts.librosa.load", return_value=(np.zeros(16000), 16000), create=True),
        patch("tts.librosa.pyin", return_value=(np.array([120.0, np.nan, 130.0]), None, None), create=True),
    ):
        assert tts.pick_voice(tmp_path / "a.wav", 10.0, n=2) == tts.MALE

    with (
        patch("tts.librosa.load", return_value=(np.zeros(16000), 16000), create=True),
        patch("tts.librosa.pyin", return_value=(np.array([210.0, 220.0]), None, None), create=True),
    ):
        assert tts.pick_voice(tmp_path / "a.wav", 10.0, n=2) == tts.FEMALE

    tts_dir = tmp_path / "tts"
    tts_dir.mkdir()
    (tts_dir / "0.mp3").write_bytes(b"cached")

    calls = []

    class _FakeComm:
        def __init__(self, text, voice, rate="+0%"):
            calls.append((text, voice, rate))

        async def save(self, path):
            Path(path).write_bytes(b"new-audio")

    segs = [
        {"id": 0, "en": "Already cached"},
        {"id": 1, "en": "Synthesize me"},
        {"id": 2, "en": "   "},  # empty -> skipped
    ]
    with patch("tts.edge_tts.Communicate", side_effect=_FakeComm, create=True):
        failed = tts.synthesize(segs, tts.MALE, tmp_path, concurrency=2)

    assert failed == []
    assert len(calls) == 1
    assert calls[0][0] == "Synthesize me"
    assert (tts_dir / "1.mp3").read_bytes() == b"new-audio"

