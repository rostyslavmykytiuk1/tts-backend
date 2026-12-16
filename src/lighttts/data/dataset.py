"""Training data: manifest rows -> (symbol IDs with blanks, normalized log mel)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import soundfile as sf
import torch
from torch.utils.data import Dataset, Sampler

from lighttts.audio import MelSpectrogram
from lighttts.config import AudioConfig
from lighttts.text import Tokenizer, intersperse


class TTSDataset(Dataset):
    def __init__(self, manifest: str | Path, tokenizer: Tokenizer, audio: AudioConfig,
                 mel_mean: float, mel_std: float):
        manifest = Path(manifest)
        self.root = manifest.parent
        self.rows = [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines()]
        self.tokenizer = tokenizer
        self.audio = audio
        self.mel = MelSpectrogram(audio)
        self.mel_mean, self.mel_std = mel_mean, mel_std

    def __len__(self) -> int:
        return len(self.rows)

    def frames(self, i: int) -> int:
        return 1 + int(self.rows[i]["duration"] * self.audio.sample_rate) // self.audio.hop_length

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[i]
        wav, sr = sf.read(self.root / row["audio"], dtype="float32")
        if sr != self.audio.sample_rate:
            raise ValueError(f"{row['audio']}: {sr} Hz, expected {self.audio.sample_rate} Hz")
        with torch.no_grad():
            mel = self.mel(torch.from_numpy(wav)[None])[0]
        ids = torch.tensor(intersperse(self.tokenizer.encode(row["text"])), dtype=torch.long)
        return ids, (mel - self.mel_mean) / self.mel_std


def collate(batch, length_multiple: int = 1):
    """Pad IDs with 0 and mels with 0; mel length rounds up to a multiple the U-Net needs."""
    ids, mels = zip(*batch, strict=True)
    x_lengths = torch.tensor([len(i) for i in ids])
    y_lengths = torch.tensor([m.shape[-1] for m in mels])
    frames = math.ceil(int(y_lengths.max()) / length_multiple) * length_multiple
    x = torch.zeros(len(ids), int(x_lengths.max()), dtype=torch.long)
    y = torch.zeros(len(mels), mels[0].shape[0], frames)
    for i, (seq, mel) in enumerate(zip(ids, mels, strict=True)):
        x[i, : len(seq)] = seq
        y[i, :, : mel.shape[-1]] = mel
    return x, x_lengths, y, y_lengths


class LengthBucketSampler(Sampler[list[int]]):
    """Batches of clips with similar lengths, so little of each batch is padding.

    Each epoch: shuffle, cut into pools of `pool` batches, sort each pool by length,
    cut it into batches, then shuffle the order of all batches.
    """

    def __init__(self, lengths: list[int], batch_size: int, seed: int, pool: int = 50):
        self.lengths, self.batch_size, self.seed, self.pool = lengths, batch_size, seed, pool
        self.epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        size = self.batch_size * self.pool
        batches = []
        for start in range(0, len(order), size):
            chunk = sorted(order[start:start + size], key=self.lengths.__getitem__)
            batches += [chunk[j:j + self.batch_size] for j in range(0, len(chunk),
                                                                     self.batch_size)]
        rng.shuffle(batches)
        yield from batches
