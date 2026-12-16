import json
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import torch

from lighttts import export_onnx
from lighttts.checkpoint import save_inference_checkpoint
from lighttts.config import load_config
from lighttts.models.acoustic import AcousticModel
from lighttts.onnx_tts import Synthesizer, hann_window, istft, split_sentences

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ljspeech"
HAS_VOCOS = (ROOT / "models" / "vocos-mel-24khz" / "pytorch_model.bin").exists()


def test_split_sentences():
    assert split_sentences("One. Two? Three!\nFour") == ["One.", "Two?", "Three!", "Four"]
    long = ", ".join(["word " * 10] * 10)
    parts = split_sentences(long, max_chars=120)
    assert all(len(p) <= 120 for p in parts) and " ".join(parts).split() == long.split()
    assert split_sentences("   ") == []


def test_numpy_istft_matches_torch():
    n_fft, hop = 1024, 256
    spec = torch.randn(1, n_fft // 2 + 1, 50, dtype=torch.complex64)
    ref = torch.istft(spec, n_fft, hop, n_fft, torch.hann_window(n_fft), center=True)[0]
    ours = istft(spec[0].numpy(), n_fft, hop, hann_window(n_fft))
    np.testing.assert_allclose(ours, ref.numpy(), atol=1e-5)


@pytest.mark.skipif(not (HAS_VOCOS and (DATA / "symbols.json").exists()),
                    reason="needs the Vocos weights and prepared LJSpeech")
def test_export_matches_pytorch_and_synthesizes(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = load_config()
    symbols = json.loads((DATA / "symbols.json").read_text())
    torch.manual_seed(0)
    model = AcousticModel(len(symbols), cfg, -1.46, 2.02)
    save_inference_checkpoint(tmp_path / "m.pt", model, cfg, symbols, step=0)
    errors = export_onnx.export(str(tmp_path / "m.pt"), None, tmp_path / "onnx")
    assert max(errors.values()) < 1e-3, errors

    tts = Synthesizer(tmp_path / "onnx", threads=2)
    audio = tts.synthesize("Hello there. How are you?", seed=0)
    assert audio.dtype == np.float32 and len(audio) > 0 and np.isfinite(audio).all()
    assert tts.unknown("hello #") == {"#"}


def test_split_sentences_handles_full_width_marks_and_long_clauses():
    cjk = "今天天气很好。" * 3  # three sentences, no spaces
    assert len(split_sentences(cjk)) == 3
    long = " ".join(["word"] * 80) + ", " + " ".join(["more"] * 30)
    assert max(len(p) for p in split_sentences(long, 250)) <= 250
    assert split_sentences('He said "stop." Then he left.') == ['He said "stop."', "Then he left."]
    assert all(len(p) <= 250 for p in split_sentences("a" * 600, 250))
    assert split_sentences("ab\u00a0cdef", 4) == ["ab", "cdef"]  # no-break space is a space


def test_hard_cut_keeps_combining_marks_with_their_letter():
    # U+0301 has a combining class; U+20DD and many vowel signs have class 0 but are marks too
    for mark in ("\u0301", "\u20dd"):
        text = "a" + ("e" + mark) * 200  # 401 code points, no spaces
        parts = split_sentences(text, 250)
        assert "".join(parts) == text
        assert all(len(p) <= 250 and not unicodedata.category(p[0]).startswith("M")
                   for p in parts)
    # a run of marks longer than the limit is still cut at the limit, not one by one
    assert len(split_sentences("a" + "\u0301" * 1000, 250)) == 5
