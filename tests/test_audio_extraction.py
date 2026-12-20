from pathlib import Path
from subprocess import CompletedProcess

import pytest

from subtitle_extractor.asr.qwen3 import Qwen3AsrBackend


def make_backend(tmp_path: Path) -> Qwen3AsrBackend:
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


def test_segments_apply_global_chunk_offset() -> None:
    segments = Qwen3AsrBackend._segments_from_result(
        {
            "chunks": [
                {"timestamp": (1.25, 3.5), "text": " Hello "},
                {"timestamp": (4.0, None), "text": "world"},
            ]
        },
        offset=600.0,
        chunk_duration=10.0,
        first_id=3,
    )

    assert [(item.id, item.start, item.end, item.text) for item in segments] == [
        (3, 601.25, 604.6, "Hello world"),
    ]


def test_segments_reject_timestamp_reset_within_document() -> None:
    with pytest.raises(ValueError, match="ordered"):
        from subtitle_extractor.models import SubtitleDocument, SubtitleSegment

        SubtitleDocument(
            media_file="demo.mp4",
            source_language="english",
            segments=[
                SubtitleSegment(id=0, start=2, end=3, text="later"),
                SubtitleSegment(id=1, start=1, end=2, text="earlier"),
            ],
        )


def test_audio_extraction_uses_same_name_m4a_when_video_has_no_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "lesson.mp4"
    sidecar_path = tmp_path / "lesson.m4a"
    video_path.write_bytes(b"video")
    sidecar_path.write_bytes(b"audio")
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> CompletedProcess[str]:
        commands.append(command)
        if len(commands) == 1:
            return CompletedProcess(
                command,
                1,
                stderr="Stream map '0:a:0' matches no streams.",
            )
        return CompletedProcess(command, 0, stderr="")

    monkeypatch.setattr("subtitle_extractor.asr.chunked.subprocess.run", run)

    make_backend(tmp_path)._decode_audio(video_path, tmp_path / "audio.pcm")

    assert [command[command.index("-i") + 1] for command in commands] == [
        str(video_path),
        str(sidecar_path),
    ]


def test_audio_extraction_prefers_embedded_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "lesson.mp4"
    (tmp_path / "lesson.m4a").write_bytes(b"sidecar audio")
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> CompletedProcess[str]:
        commands.append(command)
        return CompletedProcess(command, 0, stderr="")

    monkeypatch.setattr("subtitle_extractor.asr.chunked.subprocess.run", run)

    make_backend(tmp_path)._decode_audio(video_path, tmp_path / "audio.pcm")

    assert len(commands) == 1
    assert commands[0][commands[0].index("-i") + 1] == str(video_path)


def test_audio_extraction_reports_missing_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = tmp_path / "lesson.mp4"

    def run(command: list[str], **kwargs: object) -> CompletedProcess[str]:
        return CompletedProcess(command, 1, stderr="Stream map '0:a:0' matches no streams.")

    monkeypatch.setattr("subtitle_extractor.asr.chunked.subprocess.run", run)

    with pytest.raises(RuntimeError, match="no same-name M4A sidecar"):
        make_backend(tmp_path)._decode_audio(video_path, tmp_path / "audio.pcm")
