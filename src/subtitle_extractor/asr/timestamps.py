"""Evidence-based alignment repair and conservative sentence timestamp fallback."""

from __future__ import annotations

import math
import re
from typing import Any

from subtitle_extractor.asr.quality import QualityIssue, RecognitionError
from subtitle_extractor.asr.segmentation import join_words, reject_repeated_segments
from subtitle_extractor.models import SubtitleSegment


def transcript(chunks: list[dict[str, Any]]) -> str:
    text = ""
    for chunk in chunks:
        text = join_words(text, chunk["text"])
    return text.strip()


def normalized_text(text: str) -> str:
    return re.sub(r"[\W_]", "", text).casefold()


def bounds(chunk: dict[str, Any], *, allow_zero: bool = False) -> tuple[float, float]:
    stamp = chunk.get("timestamp")
    if not isinstance(stamp, (tuple, list)) or len(stamp) != 2:
        raise RecognitionError("Cannot repair missing timestamps")
    start, end = stamp
    if not all(isinstance(t, (int, float)) and math.isfinite(t) for t in stamp):
        raise RecognitionError("Cannot repair incomplete or non-finite timestamps")
    if start < 0 or end < start or (end == start and not allow_zero):
        raise RecognitionError("Cannot repair invalid timestamp bounds")
    return float(start), float(end)


def discard_long_word_non_speech(
    result: dict[str, Any],
    speech: list[tuple[float, float]],
    max_word_seconds: float,
    offset: float,
    issues: list[QualityIssue],
) -> dict[str, Any]:
    """Let VAD win only in speech-free gaps containing an implausibly long word.

    The whole affected gap is filtered, so a hallucinated long 'Thank' cannot
    leave a short 'you' behind. Other gaps and all overlapping speech are kept.
    """
    stamps = []
    gaps: set[tuple[float, float]] = set()
    for chunk in result["chunks"]:
        try:
            if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
                raise RecognitionError("Malformed word")
            start, end = bounds(chunk, allow_zero=True)
        except RecognitionError:
            stamps.append(None)
            continue
        stamps.append((start, end))
        if end - start <= max_word_seconds or any(a < end and start < b for a, b in speech):
            continue
        left = max((b for _, b in speech if b <= start), default=0.0)
        right = min((a for a, _ in speech if a >= end), default=math.inf)
        gaps.add((left, right))
    if not gaps:
        return result
    kept = []
    rejected: dict[tuple[float, float], list[tuple[float, float, str]]] = {}
    for chunk, stamp in zip(result["chunks"], stamps):
        gap = next(
            (
                g
                for g in sorted(gaps)
                if stamp is not None and g[0] <= stamp[0] < g[1] and stamp[1] <= g[1]
            ),
            None,
        )
        if gap is None:
            kept.append(chunk)
        else:
            rejected.setdefault(gap, []).append((*stamp, chunk["text"]))
    for words in rejected.values():
        issues.append(
            QualityIssue(
                code="vad_overrode_long_word",
                start=offset + min(w[0] for w in words),
                end=offset + max(w[1] for w in words),
                message="Long word exceeded alignment threshold in a VAD non-speech gap; "
                f"omitted {len(words)} word chunks: {transcript([{'text': w[2]} for w in words])[:300]!r}",
            )
        )
    text = (
        transcript(kept)
        if all(isinstance(c, dict) and isinstance(c.get("text"), str) for c in kept)
        else result.get("text", "")
    )
    return {**result, "chunks": kept, "text": text}


def repair_word_timestamps(
    result: dict[str, Any],
    speech: list[tuple[float, float]] | None,
    max_word_seconds: float,
    offset: float,
    issues: list[QualityIssue],
) -> dict[str, Any]:
    """Use VAD to reject non-speech hallucinations and bound long word spans.

    VAD already supplies padding. Energy activity is deliberately not used: music
    and low-volume speech are not reliably separated by amplitude alone.
    """
    if speech is None or not isinstance(result.get("chunks"), list):
        return result
    result = discard_long_word_non_speech(result, speech, max_word_seconds, offset, issues)
    chunks = []
    for chunk in result["chunks"]:
        if not isinstance(chunk, dict):
            chunks.append(chunk)
            continue
        try:
            start, end = bounds(chunk)
        except RecognitionError:
            chunks.append(chunk)
            continue
        overlaps = [(max(start, a), min(end, b)) for a, b in speech if a < end and start < b]
        if end - start > max_word_seconds and len(overlaps) == 1:
            begin, stop = overlaps[0]
            if 0.08 <= stop - begin <= max_word_seconds and end - start - (stop - begin) >= 0.3:
                issues.append(
                    QualityIssue(
                        code="word_timestamp_repaired",
                        start=offset + begin,
                        end=offset + stop,
                        message=f"VAD bounded {chunk.get('text')!r} from "
                        f"{offset + start:.3f}-{offset + end:.3f}s; review alignment",
                    )
                )
                chunk = {**chunk, "timestamp": (begin, stop)}
        chunks.append(chunk)
    return {**result, "chunks": chunks}


def retry_groups(chunks: list[dict[str, Any]], max_word_seconds: float) -> list[tuple[int, int]]:
    """Group suspect words with one neighboring word on each side for context."""
    stamps = [bounds(chunk) for chunk in chunks]
    if any(stamps[i][0] < stamps[i - 1][1] for i in range(1, len(stamps))):
        raise RecognitionError("Overlapping timestamps need window retry before local repair")
    groups: list[tuple[int, int]] = []
    for index, (start, end) in enumerate(stamps):
        if end - start <= max_word_seconds:
            continue
        first, last = max(0, index - 1), min(len(chunks), index + 2)
        if groups and first <= groups[-1][1]:
            groups[-1] = (groups[-1][0], max(last, groups[-1][1]))
        else:
            groups.append((first, last))
    return groups


def segments_from_sentences(
    result: dict[str, Any],
    expected_text: str,
    offset: float,
    duration: float,
    speech: list[tuple[float, float]] | None,
    issues: list[QualityIssue],
) -> list[SubtitleSegment]:
    """Keep model sentence boundaries; never synthesize word times or drop text."""
    chunks = result.get("chunks")
    if not isinstance(chunks, list) or not chunks:
        raise RecognitionError("Sentence fallback returned no timestamped text")
    if any(not isinstance(c, dict) or not isinstance(c.get("text"), str) for c in chunks):
        raise RecognitionError("Malformed sentence fallback")
    if not normalized_text(expected_text) or normalized_text(transcript(chunks)) != normalized_text(
        expected_text
    ):
        raise RecognitionError("Sentence fallback changed transcript; cannot confirm text coverage")
    segments = []
    previous_end = 0.0
    for chunk in chunks:
        start, end = bounds(chunk)
        if start < previous_end or end > duration + 0.02 or not chunk["text"].strip():
            raise RecognitionError("Sentence fallback has overlapping or out-of-window timestamps")
        end = min(end, duration)
        previous_end = end
        if speech is not None:
            overlaps = [(max(start, a), min(end, b)) for a, b in speech if a < end and start < b]
            if not overlaps:
                raise RecognitionError("Sentence fallback has no supporting VAD speech")
            # Retain every speech interval and internal pause, including VAD padding.
            start, end = overlaps[0][0], overlaps[-1][1]
        start, end = round(offset + start, 3), round(offset + end, 3)
        if end <= start:
            raise RecognitionError("Sentence fallback collapses at millisecond precision")
        segments.append(
            SubtitleSegment(id=len(segments), start=start, end=end, text=chunk["text"].strip())
        )
    reject_repeated_segments(segments)
    issues.append(
        QualityIssue(
            code="sentence_timestamp_fallback",
            start=offset,
            end=offset + duration,
            message="Word alignment remained unreliable; model sentence timestamps used with "
            "matching transcript. Review timing and cue length; word grouping limits may be exceeded.",
        )
    )
    return segments
