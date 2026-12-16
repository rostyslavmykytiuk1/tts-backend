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


def test_normalization_is_stable_when_applied_twice():
    # lowercasing after NFC would leave j + combining caron, which NFC composes on a second pass
    text = "J̌avad"
    once = normalize_text(text, "NFC")
    assert normalize_text(once, "NFC") == once


def test_text_settings_mismatch_is_refused(tmp_path):
    from lighttts.text import check_text_settings, save_text_settings

    save_text_settings(tmp_path / "text.json", "NFC", True)
    check_text_settings(tmp_path / "text.json", "NFC", True)
    with pytest.raises(ValueError, match="prepared with text settings"):
        check_text_settings(tmp_path / "text.json", "NFD", True)
    check_text_settings(tmp_path / "missing.json", "NFD", False)  # older datasets: no check


def test_compatibility_forms_lowercase_what_normalizing_expands():
    # NFKC turns "℃" into "°C"; the capital C must still be lowercased
    assert normalize_text("25℃", "NFKC") == "25°c"
    assert normalize_text("25°c", "NFKC") == "25°c"
