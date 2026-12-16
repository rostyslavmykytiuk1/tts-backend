"""Checks against the official Vocos checkpoint (skipped when it is not in models/)."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from lighttts.audio import MelSpectrogram, mel_filterbank
from lighttts.config import load_config
from lighttts.models.vocos import Vocos

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "vocos-mel-24khz"
VAL = ROOT / "data" / "ljspeech" / "val.jsonl"
needs_weights = pytest.mark.skipif(not (WEIGHTS / "pytorch_model.bin").exists(),
                                   reason="official Vocos weights not downloaded")


@needs_weights
def test_our_mel_filterbank_equals_the_one_vocos_was_trained_with():
    state = torch.load(WEIGHTS / "pytorch_model.bin", map_location="cpu", weights_only=True)
    theirs = state["feature_extractor.mel_spec.mel_scale.fb"].numpy()
    a = load_config().audio
    ours = mel_filterbank(a.sample_rate, a.n_fft, a.n_mels, 0.0, a.sample_rate / 2)
    # filter peaks are about 1; the 1e-5 slack covers 32- vs 64-bit rounding at triangle edges
    np.testing.assert_allclose(ours, theirs, atol=1e-5)


@needs_weights
def test_official_weights_load_strictly():
    cfg = load_config()
    vocos = Vocos(cfg.audio, cfg.vocoder)
    vocos.load_official(WEIGHTS)
    n_params = sum(p.numel() for p in vocos.parameters())
    assert 13.0e6 < n_params < 14.0e6


@needs_weights
@pytest.mark.skipif(not VAL.exists(), reason="LJSpeech not prepared")
def test_copy_synthesis_reconstructs_real_speech():
    """Vocoding real mels must give back nearly the same mels; random weights must not."""
    cfg = load_config()
    mel_fn = MelSpectrogram(cfg.audio)
    trained = Vocos(cfg.audio, cfg.vocoder).eval()
    trained.load_official(WEIGHTS)
    untrained = Vocos(cfg.audio, cfg.vocoder).eval()
    rows = [json.loads(x) for x in VAL.read_text().splitlines()[:3]]
    errors = {"trained": [], "untrained": []}
    with torch.no_grad():
        for row in rows:
            wav, _ = sf.read(VAL.parent / row["audio"], dtype="float32")
            mel = mel_fn(torch.from_numpy(wav)[None])
            for name, model in (("trained", trained), ("untrained", untrained)):
                again = mel_fn(model(mel)[:, : len(wav)])
                n = min(mel.shape[-1], again.shape[-1])
                errors[name].append((mel[..., :n] - again[..., :n]).abs().mean().item())
    trained_err, untrained_err = np.mean(errors["trained"]), np.mean(errors["untrained"])
    print(f"mel L1 after copy-synthesis: trained {trained_err:.3f}, untrained {untrained_err:.3f}")
    assert trained_err < 0.4
    assert trained_err < 0.2 * untrained_err
