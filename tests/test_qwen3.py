from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from subtitle_extractor.asr import Qwen3AsrBackend, create_backend
from subtitle_extractor.asr.quality import RecognitionError
from subtitle_extractor.asr.qwen3 import aligned_words
from subtitle_extractor.asr.segmentation import segments_from_words
from subtitle_extractor.batch import build_profile
from subtitle_extractor.config import Settings


def stamp(text: str, start: float, end: float) -> SimpleNamespace:
    return SimpleNamespace(text=text, start_time=start, end_time=end)


def test_qwen3_backend_and_unsupported_backend() -> None:
    settings = Settings(_env_file=None, backend="qwen3", model="Qwen3-ASR-1.7B")
    backend = create_backend(settings)
    assert isinstance(backend, Qwen3AsrBackend)
    assert backend.model_name == "Qwen3-ASR-1.7B"
    assert backend.aligner_path.name == "Qwen3-ForcedAligner-0.6B"
    settings.backend = "unsupported"
    with pytest.raises(RuntimeError, match="Unsupported ASR backend"):
        create_backend(settings)


def test_qwen3_inference_preserves_transcript_and_offsets() -> None:
    backend = create_backend(Settings(_env_file=None, backend="qwen3", model="Qwen3-ASR-1.7B"))
    assert isinstance(backend, Qwen3AsrBackend)
    pipeline = Mock()
    backend._pipeline = pipeline
    pipeline.transcribe.return_value = [
        SimpleNamespace(
            text="Let's go! 你好。",
            time_stamps=[
                stamp("Lets", 0.1, 0.3),
                stamp("go", 0.3, 0.6),
                stamp("你", 0.7, 0.9),
                stamp("好", 0.9, 1.2),
            ],
        )
    ]
    result = backend._infer(Path("test.wav"), "auto")
    pipeline.transcribe.assert_called_once_with(
        audio="test.wav", language=None, return_time_stamps=True
    )
    cues = segments_from_words(result, 60, 2, 0)
    assert [(s.start, s.end, s.text) for s in cues] == [
        (60.1, 60.6, "Let's go!"),
        (60.7, 61.2, "你好。"),
    ]
    retry = backend._infer(Path("test.wav"), "english", sentences=True)
    assert pipeline.transcribe.call_args.kwargs["language"] == "english"
    assert retry["chunks"] == [{"text": "Let's go! 你好。", "timestamp": (0.1, 1.2)}]


@pytest.mark.parametrize(
    "stamps",
    [None, [stamp("one", 0, 1)], [stamp("other", 0, 1)], [stamp("one", 1, 0), stamp("two", 1, 2)]],
)
def test_bad_alignment_triggers_recovery(stamps: list[SimpleNamespace] | None) -> None:
    with pytest.raises(RecognitionError):
        aligned_words("one two", stamps)


def test_qwen_profile_tracks_aligner_and_chunk_target() -> None:
    settings = Settings(_env_file=None, backend="qwen3", model="asr", aligner_model="aligner-a")
    original = build_profile(settings).fingerprint
    settings.aligner_model = "aligner-b"
    assert build_profile(settings).fingerprint != original
    settings.aligner_model = "aligner-a"
    settings.ffmpeg_chunk_seconds = 55
    assert build_profile(settings).fingerprint != original
