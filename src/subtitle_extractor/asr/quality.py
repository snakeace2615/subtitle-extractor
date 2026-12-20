"""Recognition diagnostics, kept outside the stable subtitle document contract."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from subtitle_extractor.models import SpeechStats


class RecognitionError(RuntimeError):
    """An audio-local quality error for which smaller windows may help."""


class WordTimestampError(RecognitionError):
    """A long word alignment that may be repaired without discarding the transcript."""


class QualityIssue(BaseModel):
    code: str
    start: float
    end: float
    message: str
    severity: Literal["info", "warning", "error"] = "warning"


class QualityReport(BaseModel):
    version: int = 1
    source_fingerprint: str
    profile_fingerprint: str
    status: Literal["processing", "recognized", "complete", "no_speech", "failed"] = "processing"
    published_source_sha256: str | None = None
    needs_review: bool = False
    speech: SpeechStats | None = None
    completed_chunks: int = 0
    reused_windows: int = 0
    retry_windows: int = 0
    issues: list[QualityIssue] = Field(default_factory=list)


def atomic_write(path: Path, value: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            name = handle.name
            handle.write(value.model_dump_json(indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)
