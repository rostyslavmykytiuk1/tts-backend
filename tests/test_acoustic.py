from pathlib import Path

import pytest
import torch

from lighttts.config import load_config
from lighttts.models.acoustic import AcousticModel

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return AcousticModel(n_vocab=50, cfg=load_config(), mel_mean=-1.5, mel_std=2.0)


def batch(model):
    x = torch.randint(1, 50, (2, 9))
    x_lengths = torch.tensor([9, 6])
    frames = model.padded_length(41)
    y = torch.randn(2, 100, frames)
    y_lengths = torch.tensor([41, 30])
    y[1, :, 30:] = 0
    return x, x_lengths, y, y_lengths


def test_default_size_suits_100_hours_and_english_config_matches_matcha(model):
    n = sum(p.numel() for p in model.parameters())
    assert 38e6 < n < 43e6, n
    small = AcousticModel(n_vocab=50, cfg=load_config(ROOT / "configs/base.yaml",
                                                      ROOT / "configs/ljspeech.yaml"))
    assert 17e6 < sum(p.numel() for p in small.parameters()) < 21e6


def test_losses_are_finite_and_reach_every_part(model):
    model.train()
    model.zero_grad()
    losses = model(*batch(model))
    assert set(losses) == {"duration", "prior", "flow"}
    assert all(torch.isfinite(v) for v in losses.values())
    sum(losses.values()).backward()
    for name in ("encoder.emb", "encoder.proj_w", "encoder.encoder", "decoder.final_proj"):
        grads = [p.grad for n, p in model.named_parameters() if n.startswith(name)]
        assert any(g is not None and g.abs().sum() > 0 for g in grads), name


def test_synthesis_shapes_and_length_scale(model):
    model.eval()
    x, x_lengths, _, _ = batch(model)
    mel, lengths = model.synthesise(x, x_lengths, n_steps=2)
    assert mel.shape[:2] == (2, 100) and mel.shape[2] == int(lengths.max())
    assert torch.isfinite(mel).all()
    torch.manual_seed(0)
    _, slow = model.synthesise(x, x_lengths, n_steps=2, length_scale=2.0)
    assert (slow >= 2 * lengths - x_lengths).all()  # durations are rounded up per symbol


def test_decoder_output_is_zero_on_padded_frames(model):
    # GroupNorm sees padded frames, so real frames shift slightly with padding (as in Matcha);
    # what must hold is that padding itself stays silent.
    model.eval()
    mask = torch.zeros(1, 1, 40)
    mask[..., :30] = 1
    out = model.decoder(torch.randn(1, 100, 40), mask, torch.randn(1, 100, 40), torch.tensor([0.3]))
    assert out[..., 30:].abs().max() == 0


def test_encoder_works_when_the_rotary_width_is_odd():
    # 200 channels / 4 heads = 50 per head; rotary on 25 features would not pair up
    cfg = load_config(overrides=["model.encoder.n_channels=200", "model.encoder.n_heads=4"])
    model = AcousticModel(n_vocab=50, cfg=cfg)
    mu, logw, _ = model.encoder(torch.randint(1, 50, (2, 7)), torch.tensor([7, 5]))
    assert mu.shape == (2, 100, 7) and logw.shape == (2, 1, 7)


def test_alignment_is_the_same_under_bf16_autocast(model):
    """The log-prior terms cancel badly in bf16; alignment must stay in fp32. Near-identical
    symbols make near ties, where bf16 rounding moves the path if it is not prevented."""
    x_mask, y_mask = torch.ones(1, 1, 40), torch.ones(1, 1, 160)
    for seed in range(3):
        torch.manual_seed(seed)
        base = torch.randn(1, 100, 1) * 3
        mu_x = base + 0.05 * torch.randn(1, 100, 40)
        y = base + 0.05 * torch.randn(1, 100, 160) + 1.0
        plain = model._align(mu_x, x_mask, y, y_mask)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = model._align(mu_x, x_mask, y, y_mask)
        assert torch.equal(plain, mixed), seed
