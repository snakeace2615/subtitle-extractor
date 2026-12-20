"""Lazy CPU speech detection using the model bundled with silero-vad."""

from __future__ import annotations

import wave
from pathlib import Path

from subtitle_extractor.asr.chunking import RATE
from subtitle_extractor.models import SpeechStats


class SileroDetector:
    def __init__(
        self, threshold: float = 0.5, padding_ms: int = 200, *, recheck_empty: bool = False
    ) -> None:
        self.threshold = threshold
        self.padding_ms = padding_ms
        self.recheck_empty = recheck_empty
        self._model = None

    def __call__(self, path: Path) -> list[tuple[float, float]]:
        with wave.open(str(path), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError("Silero VAD requires mono 16-bit 16 kHz PCM")
            raw = bytearray(audio.readframes(audio.getnframes()))
        regions = self._detect(raw, threshold=self.threshold, padding_ms=self.padding_ms)
        if not regions and self.recheck_empty:
            # Keep short speech recovered in precheck eligible for chunk validation.
            return self._detect(
                raw, threshold=self.threshold * 0.7, padding_ms=self.padding_ms, min_speech_ms=100
            )
        return regions

    def _detect(
        self, raw: bytearray, *, threshold: float, padding_ms: int, min_speech_ms: int = 250
    ) -> list[tuple[float, float]]:
        try:
            import torch
            from silero_vad import get_speech_timestamps, load_silero_vad
        except ImportError as exc:
            raise RuntimeError(
                "Silero VAD is unavailable; install the extractor's asr extra"
            ) from exc
        if self._model is None:
            self._model = load_silero_vad()
        if not raw:
            return []
        samples = torch.frombuffer(raw, dtype=torch.int16).to(torch.float32) / 32768.0
        with torch.inference_mode():
            regions = get_speech_timestamps(
                samples,
                self._model,
                sampling_rate=16000,
                threshold=threshold,
                speech_pad_ms=padding_ms,
                min_speech_duration_ms=min_speech_ms,
                return_seconds=False,
            )
        return [(item["start"] / 16000, item["end"] / 16000) for item in regions]

    def inspect_pcm(self, path: Path) -> SpeechStats:
        size = path.stat().st_size
        if not size or size % 2:
            raise RuntimeError("FFmpeg produced empty or incomplete 16-bit PCM")
        frames = size // 2
        regions = self._scan(path, frames, sensitive=False)
        first = sum(end - start for start, end in regions)
        recheck = first < 3 * RATE or first / frames < 0.005
        if recheck:
            # Never discard evidence from either pass, or double-count their overlap.
            regions += self._scan(path, frames, sensitive=True)
        merged: list[tuple[int, int]] = []
        for start, end in sorted(regions):
            if merged and start <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(end, merged[-1][1])
            else:
                merged.append((start, end))
        speech = sum(end - start for start, end in merged)
        return SpeechStats(
            duration_seconds=frames / RATE,
            speech_seconds=speech / RATE,
            speech_ratio=speech / frames,
            speech_regions=len(merged),
            rechecked=recheck,
        )

    def _scan(self, path: Path, frames: int, *, sensitive: bool) -> list[tuple[int, int]]:
        # Keep one second of context on each side so short speech spanning a cut survives.
        window = 120 * RATE
        regions = []
        with path.open("rb") as stream:
            for start in range(0, frames, window):
                stop = min(frames, start + window)
                left, right = max(0, start - RATE), min(frames, stop + RATE)
                stream.seek(2 * left)
                raw = bytearray(stream.read(2 * (right - left)))
                if len(raw) != 2 * (right - left):
                    raise RuntimeError("Unexpected end of decoded audio during VAD")
                intervals = self._detect(
                    raw,
                    threshold=self.threshold * 0.7 if sensitive else self.threshold,
                    padding_ms=0,
                    min_speech_ms=100 if sensitive else 250,
                )
                for begin, end in intervals:
                    a = max(start, left + round(begin * RATE))
                    b = min(stop, left + round(end * RATE))
                    if b > a:
                        regions.append((a, b))
        return regions


def digitally_silent(path: Path) -> bool:
    """Only exact zero PCM is safe to skip without a speech detector."""
    with wave.open(str(path), "rb") as audio:
        while data := audio.readframes(16000):
            if any(data):
                return False
    return True
