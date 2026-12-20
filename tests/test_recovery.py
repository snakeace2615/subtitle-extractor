import json
import wave
from array import array
from itertools import pairwise
from pathlib import Path

import pytest

from subtitle_extractor.asr.quality import QualityReport, RecognitionError
from subtitle_extractor.asr.qwen3 import Qwen3AsrBackend
from subtitle_extractor.asr.recovery import ChunkRecovery
from subtitle_extractor.models import SubtitleSegment


def audio(path: Path, seconds=4, sample=1000):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(array("h", [sample] * round(16000 * seconds)).tobytes())
    return path


def report(profile="p", source="s"):
    return QualityReport(source_fingerprint=source, profile_fingerprint=profile)


def segment(offset, core):
    return [SubtitleSegment(id=0, start=offset + core[0], end=offset + core[1], text="Hello")]


def test_failed_window_retries_locally_and_resumes_good_subwindows(tmp_path):
    path = audio(tmp_path / "audio.wav")
    calls = []
    failing = True

    def recognize(path, offset, core, issues):
        calls.append((offset, core))
        if core[1] - core[0] > 2 or (failing and offset + core[0] >= 2):
            raise RecognitionError("bad timestamp")
        return segment(offset, core)

    cache = tmp_path / "cache"
    with pytest.raises(RecognitionError):
        ChunkRecovery(recognize, report(), cache_dir=cache, retry_levels=1).run(path, 0)
    assert calls == [(0, (0, 4)), (0, (0, 2)), (1, (1, 3))]
    failing = False
    calls.clear()
    second = report()
    result = ChunkRecovery(recognize, second, cache_dir=cache, retry_levels=1).run(path, 0)
    assert calls == [(0, (0, 4)), (1, (1, 3))]
    assert second.reused_windows == 1
    assert [(s.start, s.end) for s in result] == [(0, 2), (2, 4)]
    calls.clear()
    ChunkRecovery(recognize, report(), cache_dir=cache).run(path, 0)
    assert calls == []


@pytest.mark.parametrize("tail_frames", [0, 1, 5, 6, 154, 170, 361, 3999, 4000])
def test_retry_merges_short_tail_without_losing_audio(tmp_path, tail_frames):
    duration = 60 + tail_frames / 16000
    path = audio(tmp_path / "audio.wav", seconds=duration)
    offset = 480.001875
    windows = []

    def recognize(path, start, core, issues):
        width = core[1] - core[0]
        if width > 31:
            raise RecognitionError("Retry the full chunk")
        if width < 0.25:
            raise RecognitionError("Speech detected but no transcript in tiny tail")
        with wave.open(str(path), "rb") as wav:
            assert core[0] >= 0
            assert core[1] <= wav.getnframes() / wav.getframerate() + 1 / 16000
        windows.append((start + core[0], start + core[1]))
        return [
            item.model_copy(update={"text": f"Window {len(windows)}"})
            for item in segment(start, core)
        ]

    cache = tmp_path / "cache"
    result = ChunkRecovery(recognize, report(), cache_dir=cache).run(path, offset)
    assert len(windows) == (3 if tail_frames == 4000 else 2)
    assert windows[0][0] == offset
    assert windows[-1][1] == pytest.approx(offset + duration)
    for left, right in pairwise(windows):
        assert left[1] == pytest.approx(right[0])
    assert sum(end - start for start, end in windows) == pytest.approx(duration)
    assert [s.id for s in result] == list(range(len(windows)))
    # Successful repaired windows remain resumable without another inference.
    windows.clear()
    resumed = report()
    assert ChunkRecovery(recognize, resumed, cache_dir=cache).run(path, offset) == result
    assert windows == []
    assert resumed.reused_windows == 1


def test_short_tail_is_merged_during_nested_retry(tmp_path):
    duration = 60.009625
    path = audio(tmp_path / "audio.wav", seconds=duration)
    windows = []

    def recognize(path, offset, core, issues):
        width = core[1] - core[0]
        if width > 16:
            raise RecognitionError("Needs smaller windows")
        if width < 0.25:
            raise RecognitionError("Tiny tail must not be recognized separately")
        windows.append((offset + core[0], offset + core[1]))
        return [
            item.model_copy(update={"text": f"Window {len(windows)}"})
            for item in segment(offset, core)
        ]

    ChunkRecovery(recognize, report(), retry_levels=2).run(path, 120)
    assert len(windows) == 4
    assert windows[0][0] == 120
    assert windows[-1][1] == pytest.approx(120 + duration)
    assert sum(end - start for start, end in windows) == pytest.approx(duration)
    for left, right in pairwise(windows):
        assert left[1] == pytest.approx(right[0])


def test_checkpoint_invalidated_by_profile_source_audio_and_corruption(tmp_path):
    path = audio(tmp_path / "audio.wav", seconds=2)
    calls = []

    def recognize(path, offset, core, issues):
        calls.append(offset)
        return segment(offset, core)

    cache = tmp_path / "cache"
    ChunkRecovery(recognize, report(), cache_dir=cache).run(path, 0)
    checkpoint = next(cache.glob("*.json"))
    value = json.loads(checkpoint.read_text())
    value["segments"][0]["text"] = "tampered"
    checkpoint.write_text(json.dumps(value))
    rpt = report()
    ChunkRecovery(recognize, rpt, cache_dir=cache).run(path, 0)
    assert any(i.code == "invalid_checkpoint" for i in rpt.issues)
    ChunkRecovery(recognize, report(profile="changed"), cache_dir=cache).run(path, 0)
    ChunkRecovery(recognize, report(source="changed"), cache_dir=cache).run(path, 0)
    audio(path, seconds=2, sample=900)
    ChunkRecovery(recognize, report(), cache_dir=cache).run(path, 0)
    assert len(calls) == 5


def test_runtime_failure_is_not_retried_as_audio_quality_problem(tmp_path):
    calls = []

    def recognize(*args):
        calls.append(1)
        raise RuntimeError("GPU unavailable")

    with pytest.raises(RuntimeError, match="GPU unavailable"):
        ChunkRecovery(recognize, report()).run(audio(tmp_path / "audio.wav"), 0)
    assert len(calls) == 1


def engine(tmp_path, **kwargs):
    return Qwen3AsrBackend(
        aligner_path=tmp_path / "aligner",
        model_path=tmp_path / "model",
        device="cpu",
        dtype="float32",
        attention="sdpa",
        task="transcribe",
        ffmpeg_path="ffmpeg",
        speech_detector="energy",
        chunk_seconds=60,
        temp_root=tmp_path,
        **kwargs,
    )


def test_retry_context_assigns_boundary_word_only_once(tmp_path, monkeypatch):
    path = audio(tmp_path / "audio.wav", 4)
    asr = engine(tmp_path)

    def pipeline(path, language, **kwargs):
        duration = asr._wav_duration(Path(path))
        if duration > 3:
            return {"text": "Broken", "chunks": []}
        # Each cropped window sees the same boundary word at absolute time 2s.
        start = 1.9 if Path(path).name == "0.wav" else 0.9
        return {"chunks": [{"text": "Boundary.", "timestamp": (start, start + 0.2)}]}

    monkeypatch.setattr(asr, "_infer", pipeline)
    recognize = lambda p, o, c, i: asr._recognize(p, "english", o, c, i)
    result = ChunkRecovery(recognize, report(), retry_levels=1).run(path, 0)
    assert len(result) == 1
    assert result[0].text == "Boundary."
    assert result[0].start == 2
    assert result[0].end == 2.1


def test_low_volume_text_kept_and_vad_conflict_triggers_retry(tmp_path, monkeypatch):
    path = audio(tmp_path / "audio.wav", 2, sample=1)
    asr = engine(tmp_path)
    monkeypatch.setattr(
        asr,
        "_infer",
        lambda *a, **k: {"chunks": [{"text": "Quiet speech.", "timestamp": (0.2, 1.2)}]},
    )
    issues = []
    assert asr._recognize(path, "english", 0, (0, 2), issues)[0].text == "Quiet speech."
    assert issues[0].code == "low_energy_text"
    asr._vad = lambda _: []
    with pytest.raises(RecognitionError, match="disagrees"):
        asr._recognize(path, "english", 0, (0, 2), [])


def test_detected_speech_without_transcript_is_not_silently_lost(tmp_path, monkeypatch):
    path = audio(tmp_path / "audio.wav", 2)
    asr = engine(tmp_path)
    asr._vad = lambda _: [(0.2, 1.2)]
    monkeypatch.setattr(asr, "_infer", lambda *a, **k: {"text": "", "chunks": []})
    with pytest.raises(RecognitionError, match="no transcript"):
        asr._recognize(path, "english", 0, (0, 2), [])


def test_full_job_checkpoints_survive_later_chunk_failure(tmp_path, monkeypatch):
    asr = engine(tmp_path, retry_levels=0)
    monkeypatch.setattr("subtitle_extractor.asr.chunked.shutil.which", lambda _: "/ffmpeg")

    def extract(media, directory, report):
        audio(directory / "chunk-000000.wav", 2)
        audio(directory / "chunk-000001.wav", 2, sample=900)
        return sorted(directory.glob("chunk-*.wav"))

    monkeypatch.setattr(asr, "_extract_audio_chunks", extract)
    calls = []
    failing = True

    def recognize(path, language, offset, core, issues):
        calls.append(offset)
        if failing and offset == 2:
            raise RecognitionError("bad second chunk")
        return segment(offset, core)

    monkeypatch.setattr(asr, "_recognize", recognize)
    job = tmp_path / "job"
    with pytest.raises(RecognitionError):
        asr.transcribe_job(
            tmp_path / "video.mp4",
            "english",
            job_dir=job,
            source_fingerprint="source",
            profile_fingerprint="profile",
        )
    assert json.loads((job / "extract.quality.json").read_text())["status"] == "failed"
    assert not (job / "source.subtitle.json").exists()
    calls.clear()
    failing = False
    doc = asr.transcribe_job(
        tmp_path / "video.mp4",
        "english",
        job_dir=job,
        source_fingerprint="source",
        profile_fingerprint="profile",
    )
    assert calls == [2]
    assert [s.id for s in doc.segments] == [0, 1]
    assert json.loads((job / "extract.quality.json").read_text())["reused_windows"] == 1


def test_long_word_recovers_locally_with_sentence_fallback_and_keeps_good_words(
    tmp_path, monkeypatch
):
    path = audio(tmp_path / "audio.wav", 14)
    asr = engine(tmp_path)
    calls = []

    def words(*items):
        return {"chunks": [{"timestamp": (a, b), "text": t} for a, b, t in items]}

    def pipeline(audio_path, language, **kwargs):
        calls.append((Path(audio_path), kwargs.get("sentences", False)))
        if Path(audio_path) == path:
            return words(
                (0, 1, "Keep."),
                (1.2, 1.4, "Before."),
                (2, 8, "Hello"),
                (8, 8.3, " world."),
                (10, 11, "After."),
                (12, 13, "Tail."),
            )
        if kwargs.get("sentences", False) is True:
            return words((0.2, 7.3, "Before. Hello world."))
        shift = 0.5 if len(calls) == 2 else 0
        return words(
            (1.2 - shift, 1.4 - shift, "Before."),
            (2 - shift, 8 - shift, "Hello"),
            (8 - shift, 8.3 - shift, " world."),
        )

    monkeypatch.setattr(asr, "_infer", pipeline)
    rpt = report()
    issues = rpt.issues
    recognize = lambda p, o, c, i: asr._recognize(p, "english", o, c, i)
    cache = tmp_path / "cache"
    segments = ChunkRecovery(recognize, rpt, cache_dir=cache).run(path, 60)
    assert [(s.start, s.end, s.text) for s in segments] == [
        (60, 61, "Keep."),
        (61.2, 68.3, "Before. Hello world."),
        (70, 71, "After."),
        (72, 73, "Tail."),
    ]
    assert [s.id for s in segments] == list(range(4))
    assert [mode for _, mode in calls] == [False, False, False, True]
    assert sum(p == path for p, _ in calls) == 1
    assert sum(i.code == "sentence_timestamp_fallback" for i in issues) == 1
    resumed = report()
    assert ChunkRecovery(recognize, resumed, cache_dir=cache).run(path, 60) == segments
    assert len(calls) == 4
    assert resumed.reused_windows == 1
    assert any(i.code == "sentence_timestamp_fallback" for i in resumed.issues)


def test_vad_repaired_word_needs_no_additional_inference(tmp_path, monkeypatch):
    path = audio(tmp_path / "audio.wav", 10)
    asr = engine(tmp_path)
    asr._vad = lambda _: [(5.4, 7)]
    calls = []

    def pipeline(*args, **kwargs):
        calls.append(kwargs)
        return {
            "chunks": [
                {"timestamp": (0, 6), "text": "Hello"},
                {"timestamp": (6, 6.4), "text": " world."},
            ]
        }

    monkeypatch.setattr(asr, "_infer", pipeline)
    issues = []
    [segment] = asr._recognize(path, "english", 60, (0, 10), issues)
    assert (segment.start, segment.end, segment.text) == (65.4, 66.4, "Hello world.")
    assert len(calls) == 1
    assert issues[0].code == "word_timestamp_repaired"


@pytest.mark.parametrize("gpu_failure", [False, True])
def test_local_word_retry_succeeds_without_sentence_fallback_or_propagates_gpu_error(
    tmp_path, monkeypatch, gpu_failure
):
    path = audio(tmp_path / "audio.wav", 10)
    asr = engine(tmp_path)
    calls = []

    def pipeline(audio_path, language, **kwargs):
        calls.append(kwargs.get("sentences", False))
        assert kwargs.get("sentences", False) is False
        if Path(audio_path) != path and gpu_failure:
            raise RuntimeError("GPU unavailable")
        start = 0 if Path(audio_path) == path else 5.4
        return {"chunks": [{"timestamp": (start, 6), "text": "Hello."}]}

    monkeypatch.setattr(asr, "_infer", pipeline)
    issues = []
    if gpu_failure:
        with pytest.raises(RuntimeError, match="GPU unavailable"):
            asr._recognize(path, "english", 60, (0, 10), issues)
    else:
        [segment] = asr._recognize(path, "english", 60, (0, 10), issues)
        assert (segment.start, segment.end, segment.text) == (65.4, 66, "Hello.")
    assert calls == [False, False]
    assert not any(i.code == "sentence_timestamp_fallback" for i in issues)


def test_long_word_vad_conflict_returns_empty_without_retrying_or_leaving_tail(
    tmp_path, monkeypatch
):
    path = audio(tmp_path / "music.wav", 16)
    asr = engine(tmp_path)
    asr._vad = lambda _: []
    calls = []

    def pipeline(*args, **kwargs):
        calls.append(kwargs)
        return {
            "text": " Thank you.",
            "chunks": [
                {"text": " Thank", "timestamp": (0, 13.6)},
                {"text": " you.", "timestamp": (13.6, 14.34)},
            ],
        }

    monkeypatch.setattr(asr, "_infer", pipeline)
    issues = []
    assert asr._recognize(path, "english", 510, (0, 16), issues) == []
    assert len(calls) == 1
    assert issues[0].code == "vad_overrode_long_word"


def test_best_effort_recovers_bad_window_and_continues_with_good_windows(tmp_path):
    path = audio(tmp_path / "audio.wav", seconds=4)
    fallback_calls = []

    def recognize(path, offset, core, issues):
        if core[1] - core[0] > 2 or offset + core[0] < 2:
            raise RecognitionError("Sentence fallback changed transcript")
        return segment(offset, core)

    def fallback(path, offset, core, issues):
        fallback_calls.append((offset, core))
        return []  # A completely unusable local window must not block later speech.

    rpt = report()
    result = ChunkRecovery(recognize, rpt, retry_levels=1, fallback=fallback).run(path, 0)
    assert [(s.start, s.end) for s in result] == [(2, 4)]
    assert fallback_calls == [(0, (0, 2))]
    assert rpt.needs_review
    assert any(
        i.code == "quality_error_tolerated" and i.start == 0 and i.end == 2 for i in rpt.issues
    )


def test_best_effort_cache_cannot_be_reused_by_strict_mode(tmp_path):
    path = audio(tmp_path / "audio.wav", seconds=2)
    cache = tmp_path / "cache"

    def recognize(*args):
        raise RecognitionError("bad recognition")

    def fallback(path, offset, core, issues):
        return segment(offset, core)

    result = ChunkRecovery(
        recognize, report(), cache_dir=cache, retry_levels=0, fallback=fallback
    ).run(path, 0)
    assert result
    with pytest.raises(RecognitionError, match="bad recognition"):
        ChunkRecovery(recognize, report(), cache_dir=cache, retry_levels=0).run(path, 0)


def test_best_effort_does_not_hide_runtime_errors_or_accept_invalid_timeline(tmp_path):
    path = audio(tmp_path / "audio.wav", seconds=2)

    def unavailable(*args):
        raise RuntimeError("GPU unavailable")

    def invalid(*args):
        raise RecognitionError("bad recognition")

    with pytest.raises(RuntimeError, match="GPU unavailable"):
        ChunkRecovery(unavailable, report(), fallback=lambda *a: []).run(path, 0)
    with pytest.raises(RecognitionError, match="crosses"):
        ChunkRecovery(
            invalid, report(), retry_levels=0, fallback=lambda *a: segment(0, (0, 3))
        ).run(path, 0)


def test_best_effort_sentence_keeps_changed_repeated_text_and_bounds_times(tmp_path, monkeypatch):
    path = audio(tmp_path / "audio.wav", seconds=4)
    asr = engine(tmp_path)
    monkeypatch.setattr(
        asr,
        "_infer",
        (
            lambda *a, **k: {
                "chunks": [
                    {"text": "New wording.", "timestamp": (0, 1)},
                    {"text": "New wording.", "timestamp": (0.9, 2)},
                    {"text": "New wording.", "timestamp": (2, 8)},
                    {"text": "Invalid.", "timestamp": (None, None)},
                ]
            }
        ),
    )
    issues = []
    result = asr._recognize_best_effort(path, "english", 20, (1, 4), issues)
    assert [(s.start, s.end) for s in result] == [(21, 22), (22, 23), (23, 24)]
    assert all(s.text == "New wording." for s in result)
    assert any(i.code == "unusable_sentence_omitted" for i in issues)
    assert any(i.code == "best_effort_sentence" for i in issues)
    asr._vad = lambda p: []
    assert asr._recognize_best_effort(path, "english", 20, (1, 4), []) == []


def test_best_effort_job_records_review_and_refuses_fully_empty_output(tmp_path, monkeypatch):
    asr = engine(tmp_path, retry_levels=0)
    monkeypatch.setattr("subtitle_extractor.asr.chunked.shutil.which", lambda _: "/ffmpeg")
    monkeypatch.setattr(
        asr,
        "_extract_audio_chunks",
        lambda media, directory, report: [audio(directory / "chunk-000000.wav", 4)],
    )

    def failed(*args):
        raise RecognitionError("bad recognition")

    monkeypatch.setattr(asr, "_recognize", failed)
    monkeypatch.setattr(
        asr,
        "_infer",
        (
            lambda *a, **k: {
                "chunks": [
                    {"text": "Hello", "timestamp": (0, 1)},
                    {"text": "Hello", "timestamp": (1, 2)},
                    {"text": "Hello", "timestamp": (2, 3)},
                ]
            }
        ),
    )
    context = {"job_dir": tmp_path / "job", "source_fingerprint": "s", "profile_fingerprint": "p"}
    doc = asr.transcribe_job_best_effort(tmp_path / "video.mp4", "english", **context)
    assert len(doc.segments) == 3
    quality = json.loads((context["job_dir"] / "extract.quality.json").read_text())
    assert quality["needs_review"]
    assert any(i["code"] == "repetition_retained" for i in quality["issues"])
    monkeypatch.setattr(asr, "_recognize_best_effort", lambda *a: [])
    context["job_dir"] = tmp_path / "empty-job"
    with pytest.raises(RecognitionError, match="No speech subtitles"):
        asr.transcribe_job_best_effort(tmp_path / "video.mp4", "english", **context)
