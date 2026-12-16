"""Write predicted mels that line up frame by frame with the real recordings.

  python -m lighttts.export_gta --checkpoint runs/ljspeech_char/ema_0150000.pt \\
      --manifest data/ljspeech/train.jsonl data/ljspeech/val.jsonl --out data/ljspeech/gta

Each clip gets <out>/<id>.npy, a float16 log mel (n_mels, frames) predicted by the acoustic
model with durations taken from the real audio. Fine-tuning the vocoder on these
(vocoder.gta_dir=<out>) teaches it the acoustic model's small errors.
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lighttts.checkpoint import load_acoustic
from lighttts.data.dataset import TTSDataset, collate
from lighttts.text import Tokenizer
from lighttts.utils import single_thread_worker


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, symbols = load_acoustic(args.checkpoint, device)
    tokenizer = Tokenizer(symbols, cfg.text.unicode_form, cfg.text.lowercase)
    args.out.mkdir(parents=True, exist_ok=True)
    for manifest in args.manifest:
        data = TTSDataset(manifest, tokenizer, cfg.audio, model.mel_mean.item(),
                          model.mel_std.item())
        loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers,
                            collate_fn=partial(collate,
                                               length_multiple=model.decoder.downsample_factor),
                            worker_init_fn=single_thread_worker)
        rows = iter(data.rows)
        for x, xl, y, yl in tqdm(loader, desc=Path(manifest).name):
            mel = model.synthesise_aligned(x.to(device), xl.to(device), y.to(device),
                                           yl.to(device), cfg.model.flow.n_steps,
                                           cfg.model.flow.temperature)
            for j, frames in enumerate(yl.tolist()):
                np.save(args.out / f"{next(rows)['id']}.npy",
                        mel[j, :, :frames].float().cpu().numpy().astype(np.float16))


if __name__ == "__main__":
    main()
