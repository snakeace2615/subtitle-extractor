"""Low-energy gating for PCM audio; complements, but is not a substitute for speech VAD."""

from __future__ import annotations

import audioop
import wave
from pathlib import Path


def activity_regions(path: Path, floor_db: float = -55.0) -> list[tuple[float, float]]:
    regions: list[tuple[float, float]] = []
    threshold = 32768 * 10 ** (floor_db / 20)
    with wave.open(str(path), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError("Activity detection requires mono 16-bit PCM audio")
        rate = audio.getframerate()
        frame_size = max(1, round(rate * 0.02))
        total = audio.getnframes() / rate
        position = 0
        run_start: float | None = None
        last_active = 0.0
        active_frames = 0
        while data := audio.readframes(frame_size):
            start = position / rate
            position += len(data) // 2
            end = position / rate
            if audioop.rms(data, 2) >= threshold:
                if run_start is None:
                    run_start = start
                    active_frames = 0
                last_active = end
                active_frames += len(data) // 2
            elif run_start is not None and start - last_active >= 0.2:
                if active_frames / rate >= 0.08:
                    regions.append((max(0, run_start - 0.15), min(total, last_active + 0.15)))
                run_start = None
        if run_start is not None and active_frames / rate >= 0.08:
            regions.append((max(0, run_start - 0.15), min(total, last_active + 0.15)))
    merged: list[tuple[float, float]] = []
    for start, end in regions:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
