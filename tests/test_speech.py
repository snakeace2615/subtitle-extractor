import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from subtitle_extractor.asr import create_backend
from subtitle_extractor.asr.chunking import RATE
from subtitle_extractor.asr.vad import SileroDetector
from subtitle_extractor.batch import BatchExtractor, build_profile
from subtitle_extractor.config import Settings


def test_precheck_rechecks_brief_speech_and_unions_both_passes(tmp_path, monkeypatch):
    pcm = tmp_path / "short.pcm"
    pcm.write_bytes(bytes(10 * RATE * 2))
    detector = SileroDetector()
    detect = Mock(side_effect=[[(1, 2)], [(1.5, 2.5), (8, 8.25)]])
    monkeypatch.setattr(detector, "_detect", detect)
    stats = detector.inspect_pcm(pcm)
    assert stats.rechecked and stats.speech_regions == 2
    assert stats.speech_seconds == 1.75 and stats.speech_ratio == 0.175
    assert [call.kwargs["threshold"] for call in detect.call_args_list] == [0.5, 0.35]
    assert all(call.kwargs["padding_ms"] == 0 for call in detect.call_args_list)


@pytest.mark.parametrize("first,second", [([], [(0, 0.2)]), ([(0, 4)], [])])
def test_precheck_sparse_ratio_preserves_speech_in_either_pass(
    tmp_path, monkeypatch, first, second
):
    pcm = tmp_path / "long.pcm"
    with pcm.open("wb") as stream:
        stream.truncate(1000 * RATE * 2)
    detector = SileroDetector()
    scan = Mock(side_effect=[first, second])
    monkeypatch.setattr(detector, "_scan", scan)
    stats = detector.inspect_pcm(pcm)
    assert stats.rechecked and stats.speech_regions == 1 and stats.speech_seconds > 0


def test_precheck_does_not_double_count_context_or_miss_last_window(tmp_path, monkeypatch):
    path = tmp_path / "audio.pcm"
    path.write_bytes(bytes(125 * RATE * 2))
    detector = SileroDetector()
    detect = Mock(side_effect=[[(118, 121)], [(0, 3), (5, 6)]])
    monkeypatch.setattr(detector, "_detect", detect)
    stats = detector.inspect_pcm(path)
    assert not stats.rechecked
    assert stats.speech_seconds == 5 and stats.speech_regions == 2
    assert stats.speech_ratio == 5 / 125


def setup_job(tmp_path: Path, monkeypatch):
    settings = Settings(
        _env_file=None,
        input_dir=tmp_path,
        file_settle_seconds=0,
        log_dir=tmp_path / "logs",
        data_dir=tmp_path / "data",
    )
    media = tmp_path / "demo.mp4"
    media.write_bytes(b"video")
    backend = create_backend(settings)
    monkeypatch.setattr("subtitle_extractor.asr.chunked.shutil.which", lambda _: "ffmpeg")
    monkeypatch.setattr(backend, "_decode_audio", lambda _, path: path.write_bytes(b"ab" * RATE))
    return settings, media, backend


def test_no_speech_cached_without_gpu_or_empty_subtitles(tmp_path, monkeypatch):
    settings, media, backend = setup_job(tmp_path, monkeypatch)
    detect = Mock(return_value=[])
    monkeypatch.setattr(backend._vad, "_detect", detect)
    monkeypatch.setattr(backend, "_load_pipeline", lambda: pytest.fail("unexpected GPU inference"))
    batch = BatchExtractor(settings, lambda: backend)
    assert batch.run_one(media.name).no_speech == 1
    state_path = next(settings.data_dir.rglob("extract.state.json"))
    state = json.loads(state_path.read_text())
    assert state["status"] == "no_speech" and state["output"] is None
    assert state["duration_seconds"] == 1 and state["rechecked"]
    assert state["speech_ratio"] == state["speech_regions"] == state["speech_seconds"] == 0
    assert not state_path.with_name("source.subtitle.json").exists()
    assert (
        json.loads(state_path.with_name("extract.quality.json").read_text())["status"]
        == "no_speech"
    )
    assert batch.run({"no_speech"}).skipped == 1
    assert detect.call_count == 2
    media.write_bytes(b"new video")
    assert batch.run().no_speech == 1
    assert detect.call_count == 4
    settings.speech_precheck = False
    assert build_profile(settings).fingerprint != state["profile"]["fingerprint"]


def test_detect_only_does_not_create_job(tmp_path, monkeypatch):
    settings, media, backend = setup_job(tmp_path, monkeypatch)
    monkeypatch.setattr(backend._vad, "_detect", lambda *a, **k: [(0.2, 0.8)])
    batch = BatchExtractor(settings, lambda: backend)
    assert batch.detect_speech(media.name).speech_seconds == 0.6
    assert not settings.data_dir.exists()
    with pytest.raises(ValueError):
        batch.detect_speech("../escape.mp4")


def test_detector_error_is_not_no_speech(tmp_path, monkeypatch):
    settings, media, backend = setup_job(tmp_path, monkeypatch)
    monkeypatch.setattr(backend._vad, "_detect", Mock(side_effect=RuntimeError("VAD failed")))
    summary = BatchExtractor(settings, lambda: backend).run_one(media.name)
    assert summary.failed == 1 and not summary.no_speech


def test_speech_runs_inference_and_saves_stats(tmp_path, monkeypatch):
    settings, media, backend = setup_job(tmp_path, monkeypatch)
    monkeypatch.setattr(backend._vad, "_detect", lambda *a, **k: [(0.1, 0.9)])
    infer = Mock(return_value={"chunks": [{"text": "Hi.", "timestamp": (0.1, 0.9)}]})
    monkeypatch.setattr(backend, "_infer", infer)
    assert BatchExtractor(settings, lambda: backend).run_one(media.name).completed == 1
    infer.assert_called_once()
    state = json.loads(next(settings.data_dir.rglob("extract.state.json")).read_text())
    assert state["speech_seconds"] == 0.8 and state["speech_regions"] == 1


def test_brief_speech_only_seen_on_second_pass_is_not_rejected(tmp_path, monkeypatch):
    settings, media, backend = setup_job(tmp_path, monkeypatch)

    def brief(raw, *, threshold, **kwargs):
        return [(0.1, 0.3)] if threshold < 0.5 else []

    monkeypatch.setattr(backend._vad, "_detect", brief)
    infer = Mock(return_value={"chunks": [{"text": "Hi.", "timestamp": (0.1, 0.3)}]})
    monkeypatch.setattr(backend, "_infer", infer)
    assert BatchExtractor(settings, lambda: backend).run_one(media.name).completed == 1
    infer.assert_called_once()
