"""Smoke test: train the vocoder from zero for 2 steps, resume to 3, load the result."""

from pathlib import Path

import pytest
import torch
from test_prepare import write_clip

from lighttts import train_vocoder
from lighttts.config import load_config
from lighttts.data.prepare import prepare
from lighttts.models.discriminators import (
    discriminator_loss,
    multi_period_discriminator,
    multi_resolution_discriminator,
)
from lighttts.models.vocos import Vocos

ROOT = Path(__file__).resolve().parents[1]


def test_discriminators_score_every_sub_discriminator():
    real, fake = torch.randn(2, 8192), torch.randn(2, 8192)
    for disc, n in ((multi_period_discriminator(), 5), (multi_resolution_discriminator(), 3)):
        s_real, s_fake, f_real, f_fake = disc(real, fake)
        assert len(s_real) == len(s_fake) == len(f_real) == n
        assert torch.isfinite(discriminator_loss(s_real, s_fake))


def test_train_resume_and_load(tmp_path):
    raw, data, runs = tmp_path / "raw", tmp_path / "data", tmp_path / "runs"
    (raw / "wavs").mkdir(parents=True)
    for i in range(6):
        write_clip(raw / "wavs" / f"c{i}.wav", 1.2 + 0.1 * i)
    (raw / "metadata.csv").write_text("".join(f"c{i}|clip {i}.\n" for i in range(6)))
    prepare(raw, data, load_config(), n_val=1, n_test=1, seed=0, workers=2)

    args = ["--config", str(ROOT / "configs" / "base.yaml"), "--set",
            f"data.train_manifest={data}/train.jsonl", f"data.val_manifest={data}/val.jsonl",
            f"train.out_dir={runs}", "train.run_name=voc", "train.log_every=1",
            "train.eval_every=2", "train.ckpt_every=2", "data.num_workers=0",
            "vocoder.init=scratch", "vocoder.batch_size=2", "vocoder.segment_samples=8192"]
    train_vocoder.main([*args, "vocoder.max_steps=2"])
    run = runs / "voc"
    assert (run / "vocoder_0000002.pt").exists()
    assert list((run / "samples" / "step_0000002").glob("*.wav"))

    train_vocoder.main([*args, "vocoder.max_steps=3"])
    assert torch.load(run / "latest.pt", weights_only=True)["step"] == 3

    with pytest.raises(SystemExit, match="fewer than one batch"):  # 4 clips, batch of 64
        train_vocoder.main([*args, "train.run_name=voc_small", "vocoder.batch_size=64"])

    cfg = load_config()
    vocos = Vocos(cfg.audio, cfg.vocoder)
    vocos.load(run / "vocoder_0000002.pt")
    assert vocos(torch.zeros(1, 100, 10)).shape == (1, 9 * 256)


def test_export_aligned_mels_and_train_vocoder_on_them(tmp_path):
    import json

    import numpy as np

    from lighttts import export_gta
    from lighttts.checkpoint import save_inference_checkpoint
    from lighttts.models.acoustic import AcousticModel
    from lighttts.text import load_symbols

    raw, data, runs = tmp_path / "raw", tmp_path / "data", tmp_path / "runs"
    (raw / "wavs").mkdir(parents=True)
    for i in range(5):
        write_clip(raw / "wavs" / f"c{i}.wav", 1.2 + 0.2 * i)
    (raw / "metadata.csv").write_text("".join(f"c{i}|clip {i}.\n" for i in range(5)))
    prepare(raw, data, load_config(), n_val=1, n_test=1, seed=0, workers=2)

    cfg = load_config()
    symbols = load_symbols(data / "symbols.json")
    stats = json.loads((data / "mel_stats.json").read_text())
    model = AcousticModel(len(symbols), cfg, stats["mel_mean"], stats["mel_std"])
    save_inference_checkpoint(tmp_path / "acoustic.pt", model, cfg, symbols, step=0)
    export_gta.main(["--checkpoint", str(tmp_path / "acoustic.pt"), "--manifest",
                     str(data / "train.jsonl"), "--out", str(data / "gta"), "--workers", "0"])
    for row in map(json.loads, (data / "train.jsonl").read_text().splitlines()):
        mel = np.load(data / "gta" / f"{row['id']}.npy")
        assert mel.shape == (100, 1 + int(row["duration"] * 24000) // 256)

    train_vocoder.main(["--config", str(ROOT / "configs" / "base.yaml"), "--set",
                        f"data.train_manifest={data}/train.jsonl",
                        f"data.val_manifest={data}/val.jsonl", f"train.out_dir={runs}",
                        "train.run_name=voc_gta", "data.num_workers=0", "vocoder.init=scratch",
                        "vocoder.batch_size=2", "vocoder.segment_samples=8192",
                        f"vocoder.gta_dir={data}/gta", "vocoder.max_steps=1"])
    assert torch.load(runs / "voc_gta" / "latest.pt", weights_only=True)["step"] == 1


def test_cosine_learning_rate_follows_the_step_and_extends_cleanly():
    assert train_vocoder.cosine_lr(1.0, 0, 100) == 1.0
    assert abs(train_vocoder.cosine_lr(1.0, 50, 100) - 0.5) < 1e-9
    assert train_vocoder.cosine_lr(1.0, 100, 100) == 0.0
    # a finished 100-step run extended to 150 steps continues from a nonzero rate
    assert train_vocoder.cosine_lr(1.0, 100, 150) > 0.2
