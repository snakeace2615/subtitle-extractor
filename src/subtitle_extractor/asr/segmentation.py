"""Conservative grouping of word timestamps into readable, bounded subtitle cues."""

from __future__ import annotations

import logging
import math
import re
from typing import Any

from pydantic import BaseModel, Field

from subtitle_extractor.asr.quality import QualityIssue, RecognitionError, WordTimestampError
from subtitle_extractor.models import SubtitleSegment

LOGGER = logging.getLogger(__name__)
SEGMENTATION_VERSION = 5


class SegmentationOptions(BaseModel):
    max_seconds: float = Field(default=6.0, ge=1, le=15)
    max_chars: int = Field(default=84, ge=20, le=200)
    pause_seconds: float = Field(default=0.6, gt=0, le=3)
    missing_end_seconds: float = Field(default=0.6, gt=0, le=2)
    max_word_seconds: float = Field(default=3.0, gt=0, le=10)


def join_words(left: str, right: str) -> str:
    if (
        left
        and right
        and not right[0].isspace()
        and left[-1].isascii()
        and left[-1].isalnum()
        and right[0].isascii()
        and right[0].isalnum()
    ):
        return left + " " + right
    return left + right


def segments_from_words(
    result: dict[str, Any],
    offset: float,
    chunk_duration: float,
    first_id: int,
    options: SegmentationOptions | None = None,
    activity: list[tuple[float, float]] | None = None,
    issues: list[QualityIssue] | None = None,
) -> list[SubtitleSegment]:
    options = options or SegmentationOptions()
    issues = issues if issues is not None else []
    chunks = result.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        if str(result.get("text", "")).strip():
            raise RecognitionError(
                "ASR returned text without word timestamps; cannot time subtitles"
            )
        return []
    words: list[tuple[float, float, str]] = []
    previous_start = -1.0
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
            raise RecognitionError("ASR returned a malformed word chunk")
        text = chunk["text"]
        if not text.strip():
            continue
        timestamp = chunk.get("timestamp")
        if not isinstance(timestamp, (list, tuple)) or len(timestamp) != 2:
            raise RecognitionError("ASR returned a malformed word timestamp")
        start, end = timestamp
        if not isinstance(start, (float, int)) or not math.isfinite(start) or start < 0:
            raise RecognitionError("ASR returned an invalid word start timestamp")
        if start < previous_start:
            raise RecognitionError("ASR word timestamps are not ordered")
        previous_start = start
        if start >= chunk_duration:
            raise RecognitionError("ASR word starts outside the audio chunk")
        if end is None:
            end = min(start + options.missing_end_seconds, chunk_duration)
            following = chunks[index + 1] if index + 1 < len(chunks) else None
            next_stamp = following.get("timestamp") if isinstance(following, dict) else None
            if isinstance(next_stamp, (list, tuple)) and len(next_stamp) == 2:
                next_start = next_stamp[0]
                if isinstance(next_start, (float, int)) and next_start > start:
                    end = min(end, next_start)
            issues.append(
                QualityIssue(
                    code="estimated_word_end",
                    start=offset + start,
                    end=offset + end,
                    message="Missing word end was estimated",
                )
            )
            LOGGER.warning(
                "Estimated missing word end at %.3fs with bounded fallback", offset + start
            )
        if not isinstance(end, (float, int)) or not math.isfinite(end) or end < start:
            raise RecognitionError("ASR returned an invalid word end timestamp")
        end = min(end, chunk_duration)
        if end == start:
            end = min(start + 0.08, chunk_duration)
            issues.append(
                QualityIssue(
                    code="zero_duration_word",
                    start=offset + start,
                    end=offset + end,
                    message="Zero-duration word was extended",
                )
            )
            LOGGER.warning("Estimated zero-duration word at %.3fs", offset + start)
        if activity is not None:
            intersections = [
                (max(start, a), min(end, b)) for a, b in activity if a < end and start < b
            ]
            if not intersections:
                issues.append(
                    QualityIssue(
                        code="low_energy_text",
                        start=offset + start,
                        end=offset + end,
                        message="Recognized text retained despite low audio energy",
                    )
                )
        if end - start > options.max_word_seconds:
            raise WordTimestampError(
                f"Unreliable word timestamp at {offset + start:.3f}s: duration {end - start:.3f}s; "
                "check audio or silence detection settings"
            )
        if len(text.strip()) > options.max_chars:
            raise RecognitionError(
                f"Oversized word chunk at {offset + start:.3f}s; check recognition"
            )
        if words and start < words[-1][1]:
            last_start, last_end, last_text = words[-1]
            if start <= last_start:
                words[-1] = (last_start, max(last_end, end), join_words(last_text, text))
                continue
            words[-1] = (last_start, start, last_text)
        words.append((float(start), float(end), text))

    phrase_words: list[str] = []
    last_end = -10.0
    phrase_start = offset
    for start, end, text in words:
        if start - last_end > 2:
            reject_phrase_loops(" ".join(phrase_words), phrase_start)
            phrase_words = []
            phrase_start = offset + start
        phrase_words.append(text)
        last_end = end
    reject_phrase_loops(" ".join(phrase_words), phrase_start)
    segments: list[SubtitleSegment] = []
    pending: tuple[float, float, str] | None = None

    def append_pending() -> None:
        if pending is None:
            return
        start, end, text = pending
        start, end = round(offset + start, 3), round(offset + end, 3)
        if end <= start:
            raise RecognitionError("Word timestamp collapses at millisecond precision")
        segments.append(
            SubtitleSegment(id=first_id + len(segments), start=start, end=end, text=text.strip())
        )

    for start, end, text in words:
        if len(text.strip()) > options.max_chars or end - start > options.max_seconds:
            raise RecognitionError(f"Unreliable merged word span at {offset + start:.3f}s")
        if pending is not None:
            p_start, p_end, p_text = pending
            combined = join_words(p_text, text)
            if (
                start - p_end >= options.pause_seconds
                or end - p_start > options.max_seconds
                or len(combined.strip()) > options.max_chars
                or re.search(r"[.!?。！？;；][\"'”’)]?$", p_text.strip())
            ):
                append_pending()
                pending = None
        pending = (
            (start, end, text)
            if pending is None
            else (pending[0], end, join_words(pending[2], text))
        )
    append_pending()
    reject_repeated_segments(segments)
    return segments


def reject_repeated_segments(segments: list[SubtitleSegment]) -> None:
    previous = ""
    repeat_count = 0
    previous_end = 0.0
    window: list[SubtitleSegment] = []
    for segment in segments:
        if segment.start - previous_end > 2:
            window.clear()
        window.append(segment)
        window = window[-12:]
        reject_phrase_loops(" ".join(item.text for item in window), window[0].start)
        normalized = re.sub(r"\W+", "", segment.text).casefold()
        repeat_count = (
            repeat_count + 1
            if (normalized and normalized == previous and segment.start - previous_end <= 1)
            else 1
        )
        if repeat_count >= 3:
            raise RecognitionError(
                f"Suspected repeated recognition near {segment.start:.3f}s; "
                "three consecutive identical subtitles, review audio before retrying"
            )
        tokens = re.findall(r"[A-Za-z]+|[\u3400-\u9fff]", segment.text.casefold())
        if any(tokens[i : i + 6] == [tokens[i]] * 6 for i in range(max(0, len(tokens) - 5))):
            raise RecognitionError(f"Suspected repetitive recognition near {segment.start:.3f}s")
        previous, previous_end = normalized, segment.end


def reject_phrase_loops(text: str, start: float) -> None:
    tokens = re.findall(r"[A-Za-z]+|[\u3400-\u9fff]", text.casefold())
    for width in range(2, min(20, len(tokens) // 4) + 1):
        run = 0
        for index in range(width, len(tokens)):
            run = run + 1 if tokens[index] == tokens[index - width] else 0
            if run + width >= max(24, 4 * width):
                raise RecognitionError(
                    f"Suspected repeated phrase near {start:.3f}s: "
                    f"phrase of {width} tokens repeats at least four times"
                )
