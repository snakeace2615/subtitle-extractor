from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from subtitle_extractor.asr import GraniteAsrBackend, create_backend
from subtitle_extractor.asr.granite import build_prompt
from subtitle_extractor.asr.quality import RecognitionError
from subtitle_extractor.config import Settings


def test_default_granite_backend() -> None:
    backend = create_backend(Settings(_env_file=None))
    assert isinstance(backend, GraniteAsrBackend)
    assert backend.model_name == "granite-speech-5.0-2b"
    assert backend.aligner_path.name == "Qwen3-ForcedAligner-0.6B"
    assert backend.dtype_name == "bfloat16"
    assert backend._pipeline is None


def test_transcription_prompt() -> None:
    task = "transcribe the speech with proper punctuation and capitalization."
    assert build_prompt("auto") == "<|audio|>" + task
    assert build_prompt("English") == (
        "<|audio|>The speech is in English. Transcribe it exactly; do not translate. " + task
    )


def test_granite_alignment_and_retry(monkeypatch) -> None:
    backend = create_backend(Settings(_env_file=None))
    assert isinstance(backend, GraniteAsrBackend)
    aligner = Mock()
    backend._pipeline = None, None, aligner
    recognize = Mock(return_value="Weld beads.")
    monkeypatch.setattr(backend, "_generate_text", recognize)
    path = Path("clip.wav")
    aligner.align.return_value = [
        [
            SimpleNamespace(text="Weld", start_time=0.1, end_time=0.5),
            SimpleNamespace(text="beads", start_time=0.6, end_time=1.1),
        ]
    ]
    result = backend._infer(path, "en")
    recognize.assert_called_once_with(path, "English")
    aligner.align.assert_called_once_with(audio="clip.wav", text="Weld beads.", language="English")
    assert "".join(w["text"] for w in result["chunks"]) == result["text"]
    assert backend._infer(path, "auto", sentences=True)["chunks"] == [
        {"text": "Weld beads.", "timestamp": (0.1, 1.1)}
    ]
    aligner.align.return_value = [[]]
    with pytest.raises(RecognitionError):
        backend._infer(path, "english")
    recognize.return_value = ""
    assert backend._infer(path, "auto") == {"text": "", "chunks": []}
    with pytest.raises(ValueError, match="Unsupported"):
        backend._infer(path, "russian")
