import math

import pytest

from subtitle_extractor.asr.segmentation import SegmentationOptions, segments_from_words


def result(*words):
    return {"chunks": [{"timestamp": (start, end), "text": text} for start, end, text in words]}


def test_word_grouping_ends_at_speech_and_preserves_silent_gap():
    segments = segments_from_words(
        result(
            (0.1, 0.4, "Hello"),
            (0.5, 1.0, " world."),
            (5.0, 5.5, "Next"),
            (5.6, 6.0, " sentence."),
        ),
        600,
        10,
        9,
    )
    assert [(s.id, s.start, s.end, s.text) for s in segments] == [
        (9, 600.1, 601.0, "Hello world."),
        (10, 605.0, 606.0, "Next sentence."),
    ]


def test_missing_end_is_bounded_by_next_word_not_chunk_end():
    segments = segments_from_words(result((2, None, "First."), (2.3, 2.6, "Next.")), 0, 600, 0)
    assert segments[0].end == 2.3
    assert segments[-1].end == 2.6
    last = segments_from_words(result((3, None, "End.")), 0, 600, 0)
    assert last[0].end == 3.6


def test_overlapping_word_times_and_chunk_overrun_are_bounded():
    segments = segments_from_words(result((0, 1.5, "First."), (1, 2.5, "Next.")), 0, 2, 0)
    assert [(s.start, s.end) for s in segments] == [(0, 1), (1, 2)]


@pytest.mark.parametrize("start,end", [(math.nan, 1), (0, math.inf), (-1, 1), (2, 1), (10, 11)])
def test_invalid_word_timestamps_are_rejected(start, end):
    with pytest.raises(RuntimeError):
        segments_from_words(result((start, end, "Word")), 0, 10, 0)


def test_missing_word_timestamps_never_turn_text_into_a_chunk_length_subtitle():
    with pytest.raises(RuntimeError, match="without word timestamps"):
        segments_from_words({"text": "Hello", "chunks": []}, 0, 600, 0)


def test_long_word_timestamps_are_flagged_instead_of_published():
    with pytest.raises(RuntimeError, match="Unreliable word timestamp"):
        segments_from_words(result((0, 29.98, "Thanks.")), 0, 600, 0)


def test_recognition_inside_quiet_interval_is_retained_and_reported():
    issues = []
    segments = segments_from_words(
        result((0, 1, "Quiet speech."), (5, 7, "Speech.")),
        0,
        10,
        0,
        activity=[(5, 6)],
        issues=issues,
    )
    assert [(s.start, s.end, s.text) for s in segments] == [
        (0, 1, "Quiet speech."),
        (5, 7, "Speech."),
    ]
    assert issues[0].code == "low_energy_text"


def test_character_and_duration_limits_split_at_word_boundaries():
    raw = [(i * 0.5, i * 0.5 + 0.4, " weathering") for i in range(5)]
    segments = segments_from_words(
        result(*raw), 0, 10, 0, SegmentationOptions(max_chars=24, max_seconds=1)
    )
    assert len(segments) == 3
    assert all(len(s.text) <= 24 and s.end - s.start <= 1 for s in segments)
    assert " ".join(s.text for s in segments).split() == ["weathering"] * 5


def test_repeated_recognition_is_a_diagnostic_failure():
    with pytest.raises(RuntimeError, match="Suspected repeated recognition"):
        segments_from_words(
            result((0, 0.5, "Thanks."), (0.6, 1.1, "Thanks."), (1.2, 1.7, "Thanks.")), 0, 10, 0
        )


def test_timestamp_resets_are_not_silently_reordered():
    with pytest.raises(RuntimeError, match="not ordered"):
        segments_from_words(result((2, 3, "Later"), (1, 2, "Earlier")), 0, 10, 0)


def test_phrase_loop_detected_before_grouping_can_hide_repetition():
    words = ("I think this looks good because " * 12).split()
    with pytest.raises(RuntimeError, match="repeated phrase"):
        segments_from_words(
            result(*[(i * 0.15, i * 0.15 + 0.12, " " + word) for i, word in enumerate(words)]),
            0,
            30,
            0,
        )


def test_phrase_loop_spanning_subtitles_detected():
    from subtitle_extractor.asr.segmentation import reject_repeated_segments
    from subtitle_extractor.models import SubtitleSegment

    texts = [
        "I think this looks good because I think this looks",
        "good because I think this looks good because I think",
        "this looks good because I think this looks good because",
    ]
    with pytest.raises(RuntimeError, match="repeated phrase"):
        reject_repeated_segments(
            [SubtitleSegment(id=i, start=i, end=i + 0.9, text=text) for i, text in enumerate(texts)]
        )


def test_legitimate_repeated_instruction_with_long_pauses_is_allowed():
    words = []
    for repeat in range(5):
        words.extend(
            (repeat * 10 + i * 0.2, repeat * 10 + i * 0.2 + 0.1, " " + word)
            for i, word in enumerate(["Now", "apply", "another", "thin", "layer."])
        )
    assert len(segments_from_words(result(*words), 0, 60, 0)) == 5


def test_estimated_times_are_in_quality_report():
    issues = []
    segments_from_words(result((0, None, "Hello."), (2, 2, "Goodbye.")), 100, 5, 0, issues=issues)
    assert [issue.code for issue in issues] == ["estimated_word_end", "zero_duration_word"]
    assert issues[0].start == 100
