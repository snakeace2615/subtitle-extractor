import wave
from pathlib import Path

import pytest
from pydantic import ValidationError

from subtitle_extractor.asr.chunking import RATE, choose_cut, speech_chunks
from subtitle_extractor.config import Settings


@pytest.mark.parametrize(
    ("speech", "expected"),
    [
        ([], 60),
        ([(0, 32)], 60),
        ([(0, 17.8), (18.2, 32)], 62),
        ([(0, 5), (7, 13.8), (14.2, 32)], 58),
        ([(0, 0.8), (1.2, 32)], 45),
        ([(0, 30.8), (31.2, 32)], 75),
    ],
)
def test_cut_uses_nearest_gap_in_probe(speech: list[tuple[float, float]], expected: int) -> None:
    # The probe begins at 44s, one second before the first legal cut.
    assert choose_cut(120 * RATE, 60 * RATE, speech) == expected * RATE


@pytest.mark.parametrize("target", [45, 60, 75])
def test_tail_is_in_range_whenever_possible(target: int) -> None:
    for seconds in range(75, 400):
        remaining = seconds * RATE + 1
        while remaining > 75 * RATE:
            length = choose_cut(remaining, target * RATE, [])
            assert 45 * RATE <= length <= 75 * RATE
            remaining -= length
        assert remaining >= (45 if seconds >= 90 else 30) * RATE


def test_chunks_preserve_every_sample_across_moving_boundaries(tmp_path: Path) -> None:
    pcm = tmp_path / "source.pcm"
    data = bytes(range(256)) * (180 * RATE // 128) + b"ab"
    pcm.write_bytes(data)
    blocks = []
    probes = []

    def detect(path: Path) -> list[tuple[float, float]]:
        with wave.open(str(path)) as audio:
            probes.append(audio.readframes(audio.getnframes()))
        return [(0, 17.8), (18.2, 32)]

    for chunk in speech_chunks(pcm, 60, detect):
        with wave.open(str(chunk)) as audio:
            blocks.append(audio.readframes(audio.getnframes()))
    assert [len(block) // 2 for block in blocks] == [62 * RATE, 62 * RATE, 56 * RATE + 1]
    assert b"".join(blocks) == data
    assert probes == [data[t * RATE * 2 : (t + 32) * RATE * 2] for t in (44, 106)]


def test_short_audio_needs_no_boundary_probe(tmp_path: Path) -> None:
    pcm = tmp_path / "source.pcm"
    pcm.write_bytes(b"ab" * RATE)
    assert len(list(speech_chunks(pcm, 60, lambda _: pytest.fail("unexpected probe")))) == 1


def test_chunk_target_defaults_and_limits() -> None:
    assert Settings(_env_file=None).ffmpeg_chunk_seconds == 60
    for target in (44, 76):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, ffmpeg_chunk_seconds=target)
