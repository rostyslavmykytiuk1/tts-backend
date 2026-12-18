"""Train the acoustic model.

  python -m lighttts.train_acoustic --config configs/base.yaml configs/ljspeech.yaml \\
      [--set train.batch_size=16 ...]

Resumes from <run dir>/latest.pt when it exists. Every train.eval_every steps it reports
validation losses for the averaged (EMA) weights, saves them as ema_<step>.pt, and, when
the vocoder weights are present, writes a few synthesized sentences to samples/.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from functools import partial
from pathlib import Path

import soundfile as sf
import torch
from torch.utils.data import DataLoader

from lighttts.checkpoint import config_to_yaml, save_inference_checkpoint
from lighttts.config import load_config
from lighttts.data.dataset import LengthBucketSampler, TTSDataset, collate
from lighttts.models.acoustic import AcousticModel
from lighttts.models.vocos import Vocos
from lighttts.text import Tokenizer, check_text_settings, intersperse, load_symbols
from lighttts.utils import MetricWriter, prepare_run_dir, set_seed, single_thread_worker


def bf16_ok(device: str, precision: str) -> bool:
    """bf16 autocast only on GPUs that support it natively (RTX 30 / A-series and newer)."""
    return (device == "cuda" and precision == "bf16"
            and torch.cuda.is_bf16_supported(including_emulation=False))


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for e, p in zip(ema.parameters(), model.parameters(), strict=True):
        e.lerp_(p.detach(), 1.0 - decay)


@torch.no_grad()
def validate(model, loader, device) -> dict[str, float]:
    totals: dict[str, float] = {}
    n = 0
    for x, xl, y, yl in loader:
        losses = model(x.to(device), xl.to(device), y.to(device), yl.to(device))
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v.item() * len(xl)
        n += len(xl)
    return {k: v / n for k, v in totals.items()}


@torch.no_grad()
def write_samples(model, vocoder, rows, tokenizer, cfg, out_dir: Path, device) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        ids = torch.tensor([intersperse(tokenizer.encode(row["text"]))], device=device)
        mel, _ = model.synthesise(ids, torch.tensor([ids.shape[1]], device=device),
                                  cfg.model.flow.n_steps, cfg.model.flow.temperature)
        wav = vocoder(mel.float())[0].cpu().numpy()
        sf.write(out_dir / f"{row['id']}.wav", wav, cfg.audio.sample_rate)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=0,
                   help="train on the first N clips only (overfit test); samples come from them")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override settings, such as train.batch_size=16")
    args = p.parse_args(argv)
    cfg = load_config(*args.config, overrides=args.set)
    set_seed(cfg.train.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = prepare_run_dir(cfg)
    metrics = MetricWriter(run_dir, cfg.train.log_every)
    log = metrics.logger

    symbols = load_symbols(cfg.text.symbols_file)
    try:
        check_text_settings(Path(cfg.text.symbols_file).parent / "text.json",
                            cfg.text.unicode_form, cfg.text.lowercase)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    tokenizer = Tokenizer(symbols, cfg.text.unicode_form, cfg.text.lowercase)
    stats_file = Path(cfg.data.train_manifest).parent / "mel_stats.json"
    stats = json.loads(stats_file.read_text(encoding="utf-8"))

    def dataset(manifest: str) -> TTSDataset:
        return TTSDataset(manifest, tokenizer, cfg.audio, stats["mel_mean"], stats["mel_std"])

    train_set, val_set = dataset(cfg.data.train_manifest), dataset(cfg.data.val_manifest)
    if args.limit:
        train_set.rows = train_set.rows[: args.limit]
    if not train_set.rows:
        raise SystemExit(f"no training clips in {cfg.data.train_manifest}")

    model = AcousticModel(len(symbols), cfg, stats["mel_mean"], stats["mel_std"]).to(device)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.learning_rate)
    step = 0
    latest = run_dir / "latest.pt"
    if latest.exists():
        ckpt = torch.load(latest, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        set_seed(cfg.train.seed + step)  # fresh random stream, not a replay of step 0
        log.info("resumed from %s at step %d", latest, step)
    n_params = sum(p.numel() for p in model.parameters())
    log.info("%s: %.2f M parameters, %d training clips, device %s", cfg.train.run_name,
             n_params / 1e6, len(train_set), device)

    loader_args = dict(collate_fn=partial(collate, length_multiple=model.decoder.downsample_factor),
                       num_workers=cfg.data.num_workers, worker_init_fn=single_thread_worker,
                       pin_memory=device == "cuda", persistent_workers=cfg.data.num_workers > 0)
    sampler = LengthBucketSampler([train_set.frames(i) for i in range(len(train_set))],
                                  cfg.train.batch_size, cfg.train.seed)
    sampler.epoch = step  # a resumed run does not replay the same shuffles
    train_loader = DataLoader(train_set, batch_sampler=sampler, **loader_args)
    val_loader = DataLoader(val_set, batch_size=cfg.train.batch_size, **loader_args)

    vocoder = None
    source = Path(cfg.vocoder.pretrained_dir)
    if (source / "pytorch_model.bin").exists() or source.is_file():
        vocoder = Vocos(cfg.audio, cfg.vocoder)
        vocoder.load(source)
        vocoder = vocoder.to(device).eval()
    sample_rows = (train_set.rows if args.limit else val_set.rows)[:3]

    use_bf16 = bf16_ok(device, cfg.train.precision)
    if device == "cuda" and cfg.train.precision == "bf16" and not use_bf16:
        log.warning("this GPU has no native bf16, so training runs in fp32: slower and with "
                    "more memory. On a 16 GB GPU use the 12 GB settings in GUIDE.md: "
                    "train.batch_size=16 with train.max_steps and train.eval_every doubled")
    model.train()
    started = time.time()
    while step < cfg.train.max_steps:
        for x, xl, y, yl in train_loader:
            x, xl, y, yl = (t.to(device, non_blocking=True) for t in (x, xl, y, yl))
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                losses = model(x, xl, y, yl)
            opt.zero_grad(set_to_none=True)
            sum(losses.values()).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            opt.step()
            ema_update(ema, model, cfg.train.ema_decay)
            step += 1
            done = step >= cfg.train.max_steps

            if step % cfg.train.log_every == 0:
                metrics.log(step, {**{f"train/{k}": v.item() for k, v in losses.items()},
                                   "train/grad_norm": grad_norm.item(),
                                   "train/steps_per_s": cfg.train.log_every
                                   / (time.time() - started)})
                started = time.time()
            if step % cfg.train.ckpt_every == 0 or done:
                tmp = latest.with_suffix(".tmp")  # a killed save never corrupts latest.pt
                torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                            "optimizer": opt.state_dict(), "step": step,
                            "config": config_to_yaml(cfg), "symbols": symbols}, tmp)
                tmp.replace(latest)
            if step % cfg.train.eval_every == 0 or done:
                with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                    val = validate(ema.eval(), val_loader, device)
                for k, v in val.items():
                    metrics.writer.add_scalar(f"val/{k}", v, step)
                log.info("step %d validation: %s", step,
                         " ".join(f"{k}={v:.4f}" for k, v in val.items()))
                save_inference_checkpoint(run_dir / f"ema_{step:07d}.pt", ema, cfg, symbols, step)
                if vocoder is not None:
                    write_samples(ema, vocoder, sample_rows, tokenizer, cfg,
                                  run_dir / "samples" / f"step_{step:07d}", device)
            if done:
                break
    metrics.close()


if __name__ == "__main__":
    main()
