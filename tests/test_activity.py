import wave
from array import array
from pathlib import Path

import pytest

from subtitle_extractor.asr.activity import activity_regions
from subtitle_extractor.asr.qwen3 import Qwen3AsrBackend


def write_wav(path: Path, samples: list[int]) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(array("h", samples).tobytes())


def test_quiet_wav_has_no_activity(tmp_path: Path) -> None:
    path = tmp_path / "quiet.wav"
    write_wav(path, [0] * 16000)
    assert activity_regions(path) == []


def test_activity_retains_padding_without_filling_long_silence(tmp_path: Path) -> None:
    path = tmp_path / "audio.wav"
    write_wav(path, [0] * 16000 + [1000] * 16000 + [0] * 32000)
    [start_end] = activity_regions(path)
    assert start_end == pytest.approx((0.85, 2.15), abs=0.02)


def backend(tmp_path: Path) -> Qwen3AsrBackend:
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
    )


def test_transcription_skips_quiet_chunk_and_keeps_global_offset(
    tmp_path: Path, monkeypatch
) -> None:
    engine = backend(tmp_path)
    calls = []
    monkeypatch.setattr("subtitle_extractor.asr.chunked.shutil.which", lambda _: "/ffmpeg")

    def extract(media, directory, report):
        write_wav(directory / "chunk-000000.wav", [0] * 16000)
        write_wav(directory / "chunk-000001.wav", [1000] * 16000)
        return sorted(directory.glob("chunk-*.wav"))

    def pipeline(path, language, **kwargs):
        calls.append(language)
        return {
            "chunks": [
                {"text": "Hello", "timestamp": (0.1, 0.3)},
                {"text": " world.", "timestamp": (0.4, 0.8)},
            ]
        }

    monkeypatch.setattr(engine, "_extract_audio_chunks", extract)
    monkeypatch.setattr(engine, "_infer", pipeline)
    document = engine.transcribe(tmp_path / "video.mp4", "english")
    assert len(calls) == 1
    assert calls == ["english"]
    assert [(s.start, s.end, s.text) for s in document.segments] == [(1.1, 1.8, "Hello world.")]


def test_all_quiet_input_fails_before_model_loading(tmp_path: Path, monkeypatch) -> None:
    engine = backend(tmp_path)
    monkeypatch.setattr("subtitle_extractor.asr.chunked.shutil.which", lambda _: "/ffmpeg")

    def extract(media, directory, report):
        write_wav(directory / "chunk-000000.wav", [0] * 16000)
        return [directory / "chunk-000000.wav"]

    def unexpected():
        raise AssertionError("quiet input must not load the model")

    monkeypatch.setattr(engine, "_extract_audio_chunks", extract)
    monkeypatch.setattr(engine, "_load_pipeline", unexpected)
    with pytest.raises(RuntimeError, match="No speech subtitles"):
        engine.transcribe(tmp_path / "video.mp4", "english")
