import pytest

from lighttts.text import PAD, Tokenizer, build_symbols, load_symbols, normalize_text, save_symbols


def test_normalize_unicode_case_and_spaces():
    composed, decomposed = "café", "café"
    assert normalize_text(decomposed, "NFC") == composed
    assert normalize_text(composed, "NFD") == decomposed
    assert normalize_text("  Hello,\tWorld!\n", lowercase=True) == "hello, world!"
    assert normalize_text("Hello", lowercase=False) == "Hello"


def test_symbols_start_with_pad_and_are_sorted_and_unique():
    symbols = build_symbols(["ba", "ab c"])
    assert symbols == [PAD, " ", "a", "b", "c"]


def test_encode_decode_round_trip():
    tok = Tokenizer(build_symbols(["hello world."]))
    ids = tok.encode("Hello   World.")
    assert 0 not in ids
    assert tok.decode(ids) == "hello world."


def test_unknown_characters_are_reported_and_skipped():
    tok = Tokenizer(build_symbols(["abc"]))
    assert tok.unknown("abz!") == {"z", "!"}
    assert tok.decode(tok.encode("abz!")) == "ab"


def test_symbols_file_round_trip(tmp_path):
    symbols = build_symbols(["a b", "é"])
    save_symbols(symbols, tmp_path / "symbols.json")
    assert load_symbols(tmp_path / "symbols.json") == symbols


def test_tokenizer_requires_pad_first():
    with pytest.raises(ValueError):
        Tokenizer(["a", PAD])
