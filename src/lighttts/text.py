"""Character tokenizer.

No language rules: text is Unicode-normalized, optionally lowercased, and each
character becomes one symbol. The symbol list is built from training transcripts
and saved with the data, so a model always reads text the way it was trained.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

PAD = "<pad>"  # index 0; also used as the blank between characters during training


def normalize_text(text: str, unicode_form: str = "NFC", lowercase: bool = True) -> str:
    text = unicodedata.normalize(unicode_form, text)
    if lowercase:  # normalize again: lowercasing can leave text that is not normalized
        text = unicodedata.normalize(unicode_form, text.lower())
    return " ".join(text.split())


def save_text_settings(path: str | Path, unicode_form: str, lowercase: bool) -> None:
    """Record how a dataset's text was normalized, next to its symbol list."""
    Path(path).write_text(json.dumps({"unicode_form": unicode_form, "lowercase": lowercase})
                          + "\n", encoding="utf-8")


def check_text_settings(path: str | Path, unicode_form: str, lowercase: bool) -> None:
    """Refuse training with text settings other than those the dataset was prepared with."""
    path = Path(path)
    if not path.exists():  # datasets prepared before this file existed
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved != {"unicode_form": unicode_form, "lowercase": lowercase}:
        raise ValueError(
            f"{path.parent} was prepared with text settings {saved}, but the config asks for "
            f"unicode_form={unicode_form!r}, lowercase={lowercase}. Use the same settings, or "
            "prepare the dataset again with this config (prepare --config ...).")


def count_characters(texts: Iterable[str]) -> Counter:
    counts: Counter = Counter()
    for t in texts:
        counts.update(t)
    return counts


def build_symbols(texts: Iterable[str]) -> list[str]:
    """PAD first, then every character seen, sorted so the list is reproducible."""
    return [PAD] + sorted(count_characters(texts))


def save_symbols(symbols: list[str], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(symbols, ensure_ascii=False, indent=0) + "\n",
                          encoding="utf-8")


def load_symbols(path: str | Path) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def intersperse(ids: list[int], blank: int = 0) -> list[int]:
    """Put a blank symbol between characters and at both ends, as Matcha and VITS do."""
    out = [blank] * (2 * len(ids) + 1)
    out[1::2] = ids
    return out


class Tokenizer:
    def __init__(self, symbols: list[str], unicode_form: str = "NFC", lowercase: bool = True):
        if not symbols or symbols[0] != PAD:
            raise ValueError(f"symbol list must start with {PAD}")
        self.symbols = symbols
        self.ids = {s: i for i, s in enumerate(symbols)}
        self.unicode_form = unicode_form
        self.lowercase = lowercase

    def unknown(self, text: str) -> set[str]:
        """Characters of `text` (after normalization) that the symbol list lacks."""
        return {c for c in normalize_text(text, self.unicode_form, self.lowercase)
                if c not in self.ids}

    def encode(self, text: str) -> list[int]:
        """Normalize and map characters to IDs; unknown characters are skipped."""
        norm = normalize_text(text, self.unicode_form, self.lowercase)
        return [self.ids[c] for c in norm if c in self.ids]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.symbols[i] for i in ids if i != 0)
