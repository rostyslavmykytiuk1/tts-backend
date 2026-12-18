"""Smoke test: prepare a tiny dataset, train 2 steps, resume to step 3, synthesize."""

from pathlib import Path

import pytest
import soundfile as sf
import torch
from test_prepare import write_clip

from lighttts import synthesize, train_acoustic
from lighttts.config import load_config
from lighttts.data.dataset import LengthBucketSampler, collate
from lighttts.data.prepare import prepare
from lighttts.text import intersperse

ROOT = Path(__file__).resolve().parents[1]
HAS_VOCOS = (ROOT / "models" / "vocos-mel-24khz" / "pytorch_model.bin").exists()


def test_intersperse_and_collate():
    assert intersperse([5, 6]) == [0, 5, 0, 6, 0]
    batch = [(torch.tensor([1, 2, 3]), torch.ones(4, 5)), (torch.tensor([1]), torch.ones(4, 2))]
    x, xl, y, yl = collate(batch, length_multiple=4)
    assert x.tolist() == [[1, 2, 3], [1, 0, 0]] and xl.tolist() == [3, 1]
    assert y.shape == (2, 4, 8) and yl.tolist() == [5, 2] and y[1, :, 2:].sum() == 0


def test_bucket_sampler_covers_everything_once_with_similar_lengths():
    lengths = list(range(100))
    batches = list(LengthBucketSampler(lengths, batch_size=10, seed=0, pool=10))
    assert sorted(i for b in batches for i in b) == lengths
    assert max(max(b) - min(b) for b in batches) == 9  # one pool: neighbours share a batch


def test_train_resume_and_synthesize(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the vocoder path in the config is relative to the project
    raw, data, runs = tmp_path / "raw", tmp_path / "data", tmp_path / "runs"
    (raw / "wavs").mkdir(parents=True)
    words = "one two three four five six seven eight".split()
    for i in range(len(words)):
        write_clip(raw / "wavs" / f"c{i}.wav", 1.2 + 0.1 * i)
    (raw / "metadata.csv").write_text("".join(f"c{i}|Clip number {w}.\n"
                                              for i, w in enumerate(words)))
    prepare(raw, data, load_config(), n_val=2, n_test=1, seed=0, workers=2)

    base = ["--config", str(ROOT / "configs" / "base.yaml"), "--set"]
    settings = [f"data.train_manifest={data}/train.jsonl", f"data.val_manifest={data}/val.jsonl",
                f"text.symbols_file={data}/symbols.json", f"train.out_dir={runs}",
                "train.run_name=smoke", "train.batch_size=2", "train.eval_every=2",
                "train.ckpt_every=2", "train.log_every=1", "data.num_workers=0"]
    train_acoustic.main([*base, *settings, "train.max_steps=2"])
    run = runs / "smoke"
    assert (run / "latest.pt").exists() and (run / "ema_0000002.pt").exists()
    if HAS_VOCOS:
        assert len(list((run / "samples" / "step_0000002").glob("*.wav"))) == 2  # 2 val clips

    train_acoustic.main([*base, *settings, "train.max_steps=3"])
    assert torch.load(run / "latest.pt", weights_only=True)["step"] == 3

    if not HAS_VOCOS:
        pytest.skip("official Vocos weights not downloaded")
    out = tmp_path / "out.wav"
    synthesize.main(["--checkpoint", str(run / "ema_0000002.pt"), "--text", "clip number one.",
                     "--out", str(out), "--steps", "2"])
    wav, sr = sf.read(out)
    assert sr == 24000 and len(wav) > 0


def test_bf16_only_where_the_gpu_supports_it(monkeypatch):
    from lighttts.train_acoustic import bf16_ok
    # emulated only (e.g. T4, V100): True with emulation, False without it -> fall back to fp32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported",
                        lambda including_emulation=True: including_emulation)
    assert not bf16_ok("cuda", "bf16")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert bf16_ok("cuda", "bf16")
    assert not bf16_ok("cuda", "fp32") and not bf16_ok("cpu", "bf16")
