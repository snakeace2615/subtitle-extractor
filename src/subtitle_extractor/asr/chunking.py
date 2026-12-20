"""Find speech gaps in bounded PCM windows without changing the source timeline."""

import wave
from collections.abc import Callable, Iterator
from pathlib import Path

RATE = 16000
MIN_FRAMES = 45 * RATE
MAX_FRAMES = 75 * RATE
PROBE_START = MIN_FRAMES - RATE
PROBE_END = MAX_FRAMES + RATE
Detector = Callable[[Path], list[tuple[float, float]]]


def cut_ranges(remaining: int) -> list[tuple[int, int]]:
    """Leave a tail of 45–75 s or >=90 s, which can always be partitioned."""
    if remaining < 2 * MIN_FRAMES:
        # A short last chunk is unavoidable. Keep at least 30 seconds for it.
        return [(MIN_FRAMES, remaining - 30 * RATE)]
    ranges = []
    for low, high in (
        (MIN_FRAMES, remaining - 2 * MIN_FRAMES),
        (remaining - MAX_FRAMES, remaining - MIN_FRAMES),
    ):
        low, high = max(low, MIN_FRAMES), min(high, MAX_FRAMES)
        if low <= high:
            ranges.append((low, high))
    return ranges


def choose_cut(remaining: int, target: int, speech: list[tuple[float, float]]) -> int:
    """Speech times are relative to the probe. Return a chunk length in samples."""
    ranges = cut_ranges(remaining)
    gaps = []
    cursor = PROBE_START
    for start, end in speech:
        left = PROBE_START + round(start * RATE)
        if left > cursor:
            gaps.append((cursor, left))
        cursor = max(cursor, PROBE_START + round(end * RATE))
    if cursor < PROBE_END:
        gaps.append((cursor, PROBE_END))

    candidates = []
    for left, right in gaps:
        for low, high in ranges:
            start, end = max(low, left), min(high, right)
            if start > end:
                continue
            # Keep some distance from speech even when the target grazes a word.
            margin = min((right - left) // 2, RATE // 4)
            preferred = max(left + margin, min(target, right - margin))
            candidates.append(max(start, min(preferred, end)))
    if not candidates:
        candidates = [max(low, min(target, high)) for low, high in ranges]
    return min(candidates, key=lambda frame: abs(frame - target))


def write_wav(path: Path, data: bytes) -> None:
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(data)


def speech_chunks(pcm: Path, target_seconds: int, detect: Detector) -> Iterator[Path]:
    """Yield one temporary WAV at a time. Only probe around possible boundaries."""
    size = pcm.stat().st_size
    if not size or size % 2:
        raise RuntimeError("FFmpeg produced empty or incomplete 16-bit PCM")
    remaining = size // 2
    probe = pcm.with_name("probe.wav")
    chunk = pcm.with_name("chunk.wav")
    with pcm.open("rb") as source:
        while remaining:
            length = remaining
            if remaining > MAX_FRAMES:
                position = source.tell()
                source.seek(position + 2 * PROBE_START)
                write_wav(probe, source.read(2 * (PROBE_END - PROBE_START)))
                length = choose_cut(remaining, target_seconds * RATE, detect(probe))
                source.seek(position)
            data = source.read(2 * length)
            if len(data) != 2 * length:
                raise RuntimeError("Unexpected end of decoded audio")
            write_wav(chunk, data)
            yield chunk
            remaining -= length
