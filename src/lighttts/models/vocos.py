"""Vocos vocoder: log mel spectrogram -> waveform.

A ConvNeXt backbone predicts, for every frame, the log magnitude and the phase of
the STFT; an inverse STFT turns them into audio. Because it works at frame rate
(about 94 frames per second) instead of sample rate, it is fast on a CPU.

Matches the official implementation (github.com/gemelo-ai/vocos, MIT license),
so the official weights load into it unchanged.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from lighttts.config import AudioConfig, VocoderConfig


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, intermediate_dim: int, layer_scale: float):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (batch, dim, frames)
        y = self.dwconv(x).transpose(1, 2)
        y = self.pwconv2(self.act(self.pwconv1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)


class VocosBackbone(nn.Module):
    def __init__(self, input_channels: int, dim: int, intermediate_dim: int, num_layers: int):
        super().__init__()
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList(
            ConvNeXtBlock(dim, intermediate_dim, 1.0 / num_layers) for _ in range(num_layers)
        )
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:  # (batch, mels, frames)
        x = self.norm(self.embed(mel).transpose(1, 2)).transpose(1, 2)
        for block in self.convnext:
            x = block(x)
        return self.final_layer_norm(x.transpose(1, 2))  # (batch, frames, dim)


class ISTFTHead(nn.Module):
    def __init__(self, dim: int, n_fft: int, hop_length: int):
        super().__init__()
        self.n_fft, self.hop_length = n_fft, hop_length
        self.out = nn.Linear(dim, n_fft + 2)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (batch, frames, dim)
        mag, phase = self.out(x).transpose(1, 2).float().chunk(2, dim=1)
        mag = torch.exp(mag).clamp(max=1e2)
        spec = mag * torch.polar(torch.ones_like(phase), phase)
        return torch.istft(spec, self.n_fft, self.hop_length, self.n_fft, self.window, center=True)


class Vocos(nn.Module):
    """Log mel (batch, n_mels, frames) -> waveform (batch, samples)."""

    def __init__(self, audio: AudioConfig, cfg: VocoderConfig):
        super().__init__()
        self.backbone = VocosBackbone(audio.n_mels, cfg.dim, cfg.intermediate_dim, cfg.num_layers)
        self.head = ISTFTHead(cfg.dim, audio.n_fft, audio.hop_length)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(mel))

    def load(self, source: str | Path) -> None:
        """A folder holding the official weights, or a .pt file saved by train_vocoder."""
        source = Path(source)
        if source.is_dir():
            self.load_official(source)
        else:
            self.load_state_dict(torch.load(source, map_location="cpu", weights_only=True)["model"])

    def load_official(self, model_dir: str | Path) -> None:
        """Load pytorch_model.bin from a local copy of the official checkpoint."""
        state = torch.load(Path(model_dir) / "pytorch_model.bin", map_location="cpu",
                           weights_only=True)
        ours = {k: v for k, v in state.items() if k.startswith(("backbone.", "head.out."))}
        self.load_state_dict(ours, strict=True)
