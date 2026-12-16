"""Train or fine-tune the Vocos vocoder (the Vocos recipe).

  python -m lighttts.train_vocoder --config configs/base.yaml configs/ljspeech.yaml \\
      --set train.run_name=ljspeech_vocoder [vocoder.init=scratch ...]

vocoder.init=pretrained starts from vocoder.pretrained_dir: the official weights folder or
a vocoder_<step>.pt from an earlier run; scratch starts from random weights. The input is
the mel of the real audio, or with vocoder.gta_dir the acoustic model's aligned predictions.
The generator learns from mel L1 (weight 45) plus adversarial and feature-matching losses
from two discriminators. Resumes from <run dir>/latest.pt. Every train.eval_every steps it
saves vocoder_<step>.pt and logs the mel error of copy-synthesis on validation clips.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lighttts.audio import MelSpectrogram
from lighttts.checkpoint import config_to_yaml
from lighttts.config import AudioConfig, load_config
from lighttts.data import read_manifest
from lighttts.models.discriminators import (
    discriminator_loss,
    feature_matching_loss,
    generator_loss,
    multi_period_discriminator,
    multi_resolution_discriminator,
)
from lighttts.models.vocos import Vocos
from lighttts.utils import MetricWriter, prepare_run_dir, set_seed, single_thread_worker


def cosine_lr(base: float, step: int, total: int) -> float:
    """Cosine decay from base to 0 over total steps, computed from the step alone, so a
    resumed or extended run (larger max_steps) continues on the right curve."""
    return base * 0.5 * (1 + math.cos(math.pi * min(step, total) / total))


class SegmentDataset(Dataset):
    """A random fixed-length audio segment from each clip, short clips zero-padded.

    With gta_dir, each item also carries the matching frames of the clip's predicted mel
    (from export_gta); otherwise the mel is computed from the audio during training.
    """

    def __init__(self, manifest: str | Path, segment: int, audio: AudioConfig,
                 gta_dir: str | Path | None = None):
        manifest = Path(manifest)
        self.root, self.segment, self.audio = manifest.parent, segment, audio
        self.gta_dir = None if gta_dir is None else Path(gta_dir)
        self.rows = read_manifest(manifest)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[i]
        wav, sr = sf.read(self.root / row["audio"], dtype="float32")
        if sr != self.audio.sample_rate:
            raise ValueError(f"{row['audio']}: {sr} Hz, expected {self.audio.sample_rate} Hz")
        hop = self.audio.hop_length
        if self.gta_dir is None:
            start = random.randint(0, max(0, len(wav) - self.segment)) // hop * hop
            mel = np.zeros((0,), dtype=np.float32)
        else:
            frames = self.segment // hop + 1  # centered frames covering the segment
            mel = np.load(self.gta_dir / f"{row['id']}.npy").astype(np.float32)
            first = random.randint(0, max(0, mel.shape[1] - frames))
            mel = mel[:, first:first + frames]
            if mel.shape[1] < frames:  # clip shorter than a segment: pad with silence
                mel = np.pad(mel, ((0, 0), (0, frames - mel.shape[1])),
                             constant_values=math.log(self.audio.log_clamp))
            start = first * hop
        wav = wav[start:start + self.segment]
        wav = np.pad(wav, (0, self.segment - len(wav)))
        return torch.from_numpy(wav), torch.from_numpy(mel)


@torch.no_grad()
def copy_synthesis(gen, mel_fn, rows, root: Path, out_dir: Path | None, sample_rate: int,
                   device) -> float:
    """Vocode real mels of whole clips; return the mean mel L1 against the originals."""
    errors = []
    for row in rows:
        wav, _ = sf.read(root / row["audio"], dtype="float32")
        mel = mel_fn(torch.from_numpy(wav)[None].to(device))
        fake = gen(mel)[:, : len(wav)]
        again = mel_fn(fake)
        n = min(mel.shape[-1], again.shape[-1])
        errors.append(F.l1_loss(again[..., :n], mel[..., :n]).item())
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            sf.write(out_dir / f"{row['id']}.wav", fake[0].cpu().numpy(), sample_rate)
    return float(np.mean(errors))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override settings, such as vocoder.init=scratch")
    args = p.parse_args(argv)
    cfg = load_config(*args.config, overrides=args.set)
    v, tr = cfg.vocoder, cfg.train
    set_seed(tr.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run_dir = prepare_run_dir(cfg)
    metrics = MetricWriter(run_dir, tr.log_every)
    log = metrics.logger

    gen = Vocos(cfg.audio, v)
    if v.init == "pretrained":
        gen.load(v.pretrained_dir)
    gen = gen.to(device)
    mpd, mrd = multi_period_discriminator().to(device), multi_resolution_discriminator().to(device)
    mel_fn = MelSpectrogram(cfg.audio).to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=v.learning_rate, betas=(0.8, 0.9))
    opt_d = torch.optim.AdamW([*mpd.parameters(), *mrd.parameters()], lr=v.learning_rate,
                              betas=(0.8, 0.9))
    parts = {"gen": gen, "mpd": mpd, "mrd": mrd, "opt_g": opt_g, "opt_d": opt_d}
    step = 0
    latest = run_dir / "latest.pt"
    if latest.exists():
        ckpt = torch.load(latest, map_location=device, weights_only=True)
        for name, part in parts.items():
            part.load_state_dict(ckpt[name])
        step = ckpt["step"]
        set_seed(tr.seed + step)  # fresh random stream, not a replay of step 0
        log.info("resumed from %s at step %d", latest, step)
    train_set = SegmentDataset(cfg.data.train_manifest, v.segment_samples, cfg.audio, v.gta_dir)
    log.info("vocoder %s from %s on %s mels, %d training clips, device %s", tr.run_name, v.init,
             "predicted" if v.gta_dir else "real", len(train_set), device)

    loader = DataLoader(train_set, batch_size=v.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.data.num_workers, worker_init_fn=single_thread_worker,
                        pin_memory=device == "cuda", persistent_workers=cfg.data.num_workers > 0)
    if len(loader) == 0:
        raise SystemExit(f"{len(train_set)} training clips is fewer than one batch "
                         f"(vocoder.batch_size={v.batch_size})")
    val_manifest = Path(cfg.data.val_manifest)
    val_rows = read_manifest(val_manifest)[:3]

    started = time.time()
    while step < v.max_steps:
        for audio, gta in loader:
            for opt in (opt_g, opt_d):
                for group in opt.param_groups:
                    group["lr"] = cosine_lr(v.learning_rate, step, v.max_steps)
            audio = audio.to(device, non_blocking=True)
            mel = mel_fn(audio)  # the target the generator's output is compared with
            mel_in = gta.to(device, non_blocking=True) if v.gta_dir else mel

            with torch.no_grad():
                fake = gen(mel_in)
            d_loss = discriminator_loss(*mpd(audio, fake)[:2]) \
                + v.mrd_loss_coeff * discriminator_loss(*mrd(audio, fake)[:2])
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()

            fake = gen(mel_in)
            _, fake_p, fmap_real_p, fmap_fake_p = mpd(audio, fake)
            _, fake_r, fmap_real_r, fmap_fake_r = mrd(audio, fake)
            mel_loss = F.l1_loss(mel_fn(fake), mel)
            adv = generator_loss(fake_p) + v.mrd_loss_coeff * generator_loss(fake_r)
            fm = feature_matching_loss(fmap_real_p, fmap_fake_p) \
                + v.mrd_loss_coeff * feature_matching_loss(fmap_real_r, fmap_fake_r)
            g_loss = adv + fm + v.mel_loss_coeff * mel_loss
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            opt_g.step()
            step += 1
            done = step >= v.max_steps

            if step % tr.log_every == 0:
                metrics.log(step, {"train/mel_l1": mel_loss.item(), "train/adversarial": adv.item(),
                                   "train/feature_matching": fm.item(),
                                   "train/discriminator": d_loss.item(),
                                   "train/steps_per_s": tr.log_every / (time.time() - started)})
                started = time.time()
            if step % tr.ckpt_every == 0 or done:
                tmp = latest.with_suffix(".tmp")  # a killed save never corrupts latest.pt
                torch.save({**{k: part.state_dict() for k, part in parts.items()}, "step": step,
                            "config": config_to_yaml(cfg)}, tmp)
                tmp.replace(latest)
            if step % tr.eval_every == 0 or done:
                gen.eval()
                err = copy_synthesis(gen, mel_fn, val_rows, val_manifest.parent,
                                     run_dir / "samples" / f"step_{step:07d}",
                                     cfg.audio.sample_rate, device)
                gen.train()
                metrics.writer.add_scalar("val/copy_synthesis_mel_l1", err, step)
                log.info("step %d validation: copy-synthesis mel L1 %.4f", step, err)
                torch.save({"model": gen.state_dict(), "config": config_to_yaml(cfg), "step": step},
                           run_dir / f"vocoder_{step:07d}.pt")
            if done:
                break
    metrics.close()


if __name__ == "__main__":
    main()
