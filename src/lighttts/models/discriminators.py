"""Discriminators and losses for vocoder training (as in Vocos, after HiFi-GAN and UnivNet).

The multi-period discriminator looks at the waveform folded at periods 2, 3, 5, 7 and 11;
the multi-resolution discriminator looks at magnitude spectrograms at three resolutions.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

LRELU = 0.1


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, kernel: int = 5, stride: int = 3):
        super().__init__()
        self.period = period
        chans = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList(
            weight_norm(nn.Conv2d(chans[i], chans[i + 1], (kernel, 1), (stride if i < 4 else 1, 1),
                                  padding=(kernel // 2, 0)))
            for i in range(5))
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor):
        b, t = x.shape
        if t % self.period:
            x = F.pad(x, (0, self.period - t % self.period), mode="reflect")
        x = x.view(b, 1, -1, self.period)
        fmap = []
        for i, conv in enumerate(self.convs):
            x = F.leaky_relu(conv(x), LRELU)
            if i > 0:
                fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class ResolutionDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop: int, channels: int = 64):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        c = channels
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, c, (7, 5), (2, 2), padding=(3, 2))),
            weight_norm(nn.Conv2d(c, c, (5, 3), (2, 1), padding=(2, 1))),
            weight_norm(nn.Conv2d(c, c, (5, 3), (2, 2), padding=(2, 1))),
            weight_norm(nn.Conv2d(c, c, 3, (2, 1), padding=1)),
            weight_norm(nn.Conv2d(c, c, 3, (2, 2), padding=1)),
        ])
        self.post = weight_norm(nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x: torch.Tensor):
        x = torch.stft(x.float(), self.n_fft, self.hop, self.n_fft, self.window, center=True,
                       return_complex=True).abs().unsqueeze(1)
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class MultiDiscriminator(nn.Module):
    """Runs every sub-discriminator on real and generated audio."""

    def __init__(self, discriminators: list[nn.Module]):
        super().__init__()
        self.discriminators = nn.ModuleList(discriminators)

    def forward(self, real: torch.Tensor, fake: torch.Tensor):
        scores_real, scores_fake, fmaps_real, fmaps_fake = [], [], [], []
        for d in self.discriminators:
            s_r, f_r = d(real)
            s_f, f_f = d(fake)
            scores_real.append(s_r)
            scores_fake.append(s_f)
            fmaps_real.append(f_r)
            fmaps_fake.append(f_f)
        return scores_real, scores_fake, fmaps_real, fmaps_fake


def multi_period_discriminator() -> MultiDiscriminator:
    return MultiDiscriminator([PeriodDiscriminator(p) for p in (2, 3, 5, 7, 11)])


def multi_resolution_discriminator() -> MultiDiscriminator:
    return MultiDiscriminator([ResolutionDiscriminator(n, h) for n, h in
                               ((1024, 256), (2048, 512), (512, 128))])


def discriminator_loss(scores_real, scores_fake) -> torch.Tensor:
    """Hinge loss, averaged over sub-discriminators."""
    total = sum(torch.mean(F.relu(1 - r)) + torch.mean(F.relu(1 + f))
                for r, f in zip(scores_real, scores_fake, strict=True))
    return total / len(scores_real)


def generator_loss(scores_fake) -> torch.Tensor:
    return sum(torch.mean(F.relu(1 - f)) for f in scores_fake) / len(scores_fake)


def feature_matching_loss(fmaps_real, fmaps_fake) -> torch.Tensor:
    total = sum(torch.mean(torch.abs(r.detach() - f))
                for fr, ff in zip(fmaps_real, fmaps_fake, strict=True)
                for r, f in zip(fr, ff, strict=True))
    return total / len(fmaps_real)
