import pytest

from lighttts.data.check_transcripts import (
    char_error_rate,
    comparable,
    digits_only,
    edit_distance,
)


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("same", "same") == 0


def test_comparison_ignores_case_spacing_and_punctuation():
    assert comparable("Hello, World!") == "helloworld"
    assert char_error_rate("Hello, world.", "hello world") == 0.0


def test_char_error_rate_counts_edits_over_reference_length():
    assert char_error_rate("abcd", "abxd") == pytest.approx(0.25)


def test_digits_only_marks_numbers_written_as_digits():
    assert digits_only("in eighteen sixty-three", "In 1863")
    assert not digits_only("in 1863", "In 1863")
    assert not digits_only("one was askern", "One was a skirm.")


def test_empty_manifest_stops_with_a_message_before_loading_whisper(tmp_path):
    from lighttts.data import check_transcripts

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="nothing to check"):
        check_transcripts.main(["--manifest", str(empty), "--model", "no-such-model",
                                "--language", "en"])
