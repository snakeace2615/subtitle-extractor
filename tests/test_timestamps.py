import math

import pytest

from subtitle_extractor.asr.quality import RecognitionError
from subtitle_extractor.asr.timestamps import (
    repair_word_timestamps,
    retry_groups,
    segments_from_sentences,
)


def result(*words):
    return {"chunks": [{"text": text, "timestamp": (a, b)} for a, b, text in words]}


def test_vad_repairs_only_long_word_and_preserves_original_result():
    raw = result((0, 6, "Hello"), (6, 6.4, " world."))
    issues = []
    fixed = repair_word_timestamps(raw, [(5.4, 6.5)], 3, 60, issues)
    assert fixed["chunks"][0]["timestamp"] == (5.4, 6)
    assert fixed["chunks"][1] == raw["chunks"][1]
    assert raw["chunks"][0]["timestamp"] == (0, 6)
    assert issues[0].code == "word_timestamp_repaired"
    assert (issues[0].start, issues[0].end) == (65.4, 66)


@pytest.mark.parametrize("speech", [None, [(0, 6)], [(0, 1), (5, 6)]])
def test_ambiguous_vad_does_not_shorten_or_delete_word(speech):
    raw = result((0, 6, "Hello"))
    issues = []
    assert repair_word_timestamps(raw, speech, 3, 0, issues) == raw
    assert issues == []


def test_retry_groups_merge_context_and_leave_distant_good_words_alone():
    raw = result(
        (0, 1, "Keep"),
        (1, 2, "Context"),
        (2, 8, "Long"),
        (8, 9, "Context"),
        (9, 15, "Long"),
        (15, 16, "Context"),
        (16, 17, "Keep"),
    )
    assert retry_groups(raw["chunks"], 3) == [(1, 6)]


def test_sentence_fallback_keeps_model_boundaries_and_requires_review():
    issues = []
    segments = segments_from_sentences(
        result((0, 7, "Hello, world!")),
        "Hello world",
        60,
        10,
        [(5.3, 7.1)],
        issues,
    )
    assert [(s.start, s.end, s.text) for s in segments] == [(65.3, 67, "Hello, world!")]
    assert issues[0].code == "sentence_timestamp_fallback"
    assert issues[0].severity == "warning"


@pytest.mark.parametrize(
    "raw",
    [
        result((0, 2, "Hello")),  # Missing word must not be silently dropped.
        result((0, None, "Hello world")),
        result((0, math.inf, "Hello world")),
        result((0, 12, "Hello world")),
        result((0, 5, "Hello"), (4, 6, "world")),
        {"text": "Hello world", "chunks": []},
    ],
)
def test_untrustworthy_sentence_fallback_fails(raw):
    with pytest.raises(RecognitionError):
        segments_from_sentences(raw, "Hello world", 0, 10, None, [])


def test_sentence_fallback_without_supporting_speech_fails():
    with pytest.raises(RecognitionError, match="supporting VAD"):
        segments_from_sentences(result((0, 5, "Hello")), "Hello", 0, 10, [], [])


def test_long_word_without_vad_speech_discards_whole_phrase_including_short_tail():
    raw = {**result((0, 13.6, " Thank"), (13.6, 14.34, " you.")), "text": " Thank you."}
    issues = []
    fixed = repair_word_timestamps(raw, [], 3, 510, issues)
    assert fixed["chunks"] == []
    assert fixed["text"] == ""
    assert raw["text"] == " Thank you."
    assert len(raw["chunks"]) == 2
    assert len(issues) == 1
    assert issues[0].code == "vad_overrode_long_word"
    assert issues[0].start == 510
    assert issues[0].end == pytest.approx(524.34)
    assert "Thank you." in issues[0].message


def test_vad_override_is_limited_to_gap_with_long_word():
    raw = result(
        (0, 1, "Keep quiet speech."),
        (3, 4, "Real speech."),
        (5, 11, "Thank"),
        (11, 11.5, " you."),
        (11.5, 11.5, "!"),
        (13, 14, "More speech."),
        (16, 17, "Keep too."),
    )
    fixed = repair_word_timestamps(raw, [(2, 4.5), (12, 15)], 3, 0, [])
    assert [c["text"] for c in fixed["chunks"]] == [
        "Keep quiet speech.",
        "Real speech.",
        "More speech.",
        "Keep too.",
    ]


def test_short_words_outside_vad_do_not_trigger_override():
    raw = result((0, 1, "Thank"), (1, 2, " you."))
    issues = []
    assert repair_word_timestamps(raw, [], 3, 0, issues) == raw
    assert issues == []


def test_no_override_when_long_word_overlaps_real_speech():
    raw = result((0, 6, "A sustained word"), (6, 6.3, " end"))
    issues = []
    assert repair_word_timestamps(raw, [(0, 6)], 3, 0, issues) == raw
    assert issues == []


def test_zero_duration_word_at_speech_boundary_is_not_discarded_with_previous_gap():
    raw = result((0, 6, "Noise"), (7, 7, "Hello"), (7, 8, " world"))
    fixed = repair_word_timestamps(raw, [(7, 9)], 3, 0, [])
    assert [c["text"] for c in fixed["chunks"]] == ["Hello", " world"]
