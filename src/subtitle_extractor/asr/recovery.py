"""Bounded, overlapping local retries and validated per-window checkpoints."""

from __future__ import annotations

import hashlib
import json
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from subtitle_extractor.asr.quality import (
    QualityIssue,
    QualityReport,
    RecognitionError,
    atomic_write,
)
from subtitle_extractor.asr.segmentation import reject_repeated_segments
from subtitle_extractor.models import SubtitleDocument, SubtitleSegment

# Match the existing minimum width for a retry window.
MIN_RETRY_SECONDS = 0.25

Recognizer = Callable[[Path, float, tuple[float, float], list[QualityIssue]], list[SubtitleSegment]]


class WindowCheckpoint(BaseModel):
    key: str
    segments: list[SubtitleSegment]
    issues: list[QualityIssue]
    checksum: str


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def crop_wav(source: Path, target: Path, start: float, end: float) -> None:
    with wave.open(str(source), "rb") as audio:
        rate = audio.getframerate()
        first, last = round(start * rate), min(round(end * rate), audio.getnframes())
        audio.setpos(first)
        data = audio.readframes(last - first)
        params = audio.getparams()
    with wave.open(str(target), "wb") as output:
        output.setparams(params)
        output.writeframes(data)


class ChunkRecovery:
    def __init__(
        self,
        recognize: Recognizer,
        report: QualityReport,
        *,
        cache_dir: Path | None = None,
        window_seconds: float = 30,
        overlap_seconds: float = 1,
        retry_levels: int = 2,
        fallback: Recognizer | None = None,
    ) -> None:
        self.fallback = fallback
        self.recognize = recognize
        self.report = report
        self.cache_dir = cache_dir
        self.window_seconds = window_seconds
        self.overlap_seconds = overlap_seconds
        self.retry_levels = retry_levels

    def run(self, path: Path, offset: float) -> list[SubtitleSegment]:
        return self._run(path, offset, (0, wav_duration(path)), 0)

    def _run(
        self, path: Path, offset: float, core: tuple[float, float], depth: int
    ) -> list[SubtitleSegment]:
        key = digest(
            [
                self.report.source_fingerprint,
                self.report.profile_fingerprint,
                hashlib.sha256(path.read_bytes()).hexdigest(),
                offset,
                core,
                depth,
                *(["best-effort-v1"] if self.fallback is not None else []),
            ]
        )
        cache = self.cache_dir / f"{key}.json" if self.cache_dir is not None else None
        if cache is not None and cache.exists():
            try:
                saved = WindowCheckpoint.model_validate_json(cache.read_text())
                if saved.key != key or saved.checksum != digest(
                    [
                        [s.model_dump() for s in saved.segments],
                        [i.model_dump() for i in saved.issues],
                    ]
                ):
                    raise ValueError("Checkpoint checksum mismatch")
                self._validate(
                    saved.segments, offset, core, allow_repetition=self.fallback is not None
                )
                self.report.issues.extend(saved.issues)
                self.report.reused_windows += 1
                return saved.segments
            except (OSError, ValueError, RecognitionError):
                self.report.issues.append(
                    QualityIssue(
                        code="invalid_checkpoint",
                        start=offset + core[0],
                        end=offset + core[1],
                        message="Invalid checkpoint ignored; window will be recognized again",
                    )
                )
        first_issue = len(self.report.issues)
        try:
            segments = self.recognize(path, offset, core, self.report.issues)
            self._validate(segments, offset, core, allow_repetition=self.fallback is not None)
        except RecognitionError as exc:
            self.report.issues.append(
                QualityIssue(
                    code="recognition_retry" if depth < self.retry_levels else "recognition_failed",
                    start=offset + core[0],
                    end=offset + core[1],
                    message=str(exc),
                    severity="warning" if depth < self.retry_levels else "error",
                )
            )
            width = min(self.window_seconds / (2**depth), (core[1] - core[0]) / 2)
            if depth >= self.retry_levels or width < MIN_RETRY_SECONDS:
                if self.fallback is None:
                    raise
                self.report.needs_review = True
                self.report.issues[-1].severity = "warning"
                self.report.issues.append(
                    QualityIssue(
                        code="quality_error_tolerated",
                        start=offset + core[0],
                        end=offset + core[1],
                        message=str(exc),
                    )
                )
                segments = self.fallback(path, offset, core, self.report.issues)
                self._validate(segments, offset, core, allow_repetition=True)
            else:
                segments = []
                cursor = core[0]
                with tempfile.TemporaryDirectory(prefix="retry-", dir=path.parent) as temporary:
                    number = 0
                    while cursor < core[1]:
                        stop = min(cursor + width, core[1])
                        # FFmpeg chunks can exceed the nominal duration by a few samples.
                        # Keep a short remainder in this window instead of recognizing a
                        # millisecond-sized core separately (or dropping its audio).
                        if core[1] - stop < MIN_RETRY_SECONDS:
                            stop = core[1]
                        begin = max(0, cursor - self.overlap_seconds)
                        end = min(wav_duration(path), stop + self.overlap_seconds)
                        child = Path(temporary) / f"{number}.wav"
                        crop_wav(path, child, begin, end)
                        self.report.retry_windows += 1
                        segments.extend(
                            self._run(
                                child, offset + begin, (cursor - begin, stop - begin), depth + 1
                            )
                        )
                        cursor, number = stop, number + 1
                segments = [
                    segment.model_copy(update={"id": i}) for i, segment in enumerate(segments)
                ]
                self._validate(segments, offset, core, allow_repetition=self.fallback is not None)
        if cache is not None:
            issues = self.report.issues[first_issue:]
            atomic_write(
                cache,
                WindowCheckpoint(
                    key=key,
                    segments=segments,
                    issues=issues,
                    checksum=digest(
                        [[s.model_dump() for s in segments], [i.model_dump() for i in issues]]
                    ),
                ),
            )
        return segments

    @staticmethod
    def _validate(
        segments: list[SubtitleSegment],
        offset: float,
        core: tuple[float, float],
        *,
        allow_repetition: bool = False,
    ) -> None:
        SubtitleDocument(media_file="window", source_language="und", segments=segments)
        previous_end = offset + core[0]
        for segment in segments:
            if segment.start < previous_end - 0.001 or segment.end > offset + core[1] + 0.001:
                raise RecognitionError("Recognition crosses owned window bounds or overlaps")
            previous_end = segment.end
        if not allow_repetition:
            reject_repeated_segments(segments)
