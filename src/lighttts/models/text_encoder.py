"""Text encoder and duration predictor (Matcha-TTS design, after Glow-TTS).

Characters -> embeddings -> 3 convolution layers -> Transformer with rotary positions
-> mu: one 'average mel frame' per symbol. A small convolutional network predicts each
symbol's log duration from the encoder output, with gradients stopped at the encoder.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from lighttts.config import DurationConfig, EncoderConfig
from lighttts.models.alignment import sequence_mask


class LayerNorm(nn.Module):
    """Layer norm over the channel axis of (batch, channels, time)."""

    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        var = ((x - mean) ** 2).mean(1, keepdim=True)
        x = (x - mean) * torch.rsqrt(var + self.eps)
        return x * self.gamma[None, :, None] + self.beta[None, :, None]


class ConvReluNorm(nn.Module):
    """Residual stack of conv -> layer norm -> ReLU -> dropout; the projection starts at zero."""

    def __init__(self, channels: int, kernel_size: int, n_layers: int, p_dropout: float):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(channels, channels, kernel_size,
                                             padding=kernel_size // 2) for _ in range(n_layers))
        self.norms = nn.ModuleList(LayerNorm(channels) for _ in range(n_layers))
        self.relu_drop = nn.Sequential(nn.ReLU(), nn.Dropout(p_dropout))
        self.proj = nn.Conv1d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = x
        for conv, norm in zip(self.convs, self.norms, strict=True):
            h = self.relu_drop(norm(conv(h * mask)))
        return (x + self.proj(h)) * mask


class RotaryEmbedding(nn.Module):
    """Rotary position embedding on the first `dim` features of each attention head."""

    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        self.dim, self.base = dim - dim % 2, base  # rotation pairs need an even width

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (batch, heads, time, head_dim)
        t, d = x.shape[2], self.dim
        theta = 1.0 / self.base ** (torch.arange(0, d, 2, device=x.device).float() / d)
        angles = torch.outer(torch.arange(t, device=x.device).float(), theta)
        angles = torch.cat([angles, angles], dim=-1)
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        rot, rest = x[..., :d], x[..., d:]
        half = torch.cat([-rot[..., d // 2:], rot[..., : d // 2]], dim=-1)
        return torch.cat([rot * cos + half * sin, rest], dim=-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, channels: int, n_heads: int, p_dropout: float):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, channels // n_heads
        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)
        self.conv_o = nn.Conv1d(channels, channels, 1)
        self.rope = RotaryEmbedding(self.head_dim // 2)
        self.drop = nn.Dropout(p_dropout)
        for conv in (self.conv_q, self.conv_k, self.conv_v):
            nn.init.xavier_uniform_(conv.weight)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape

        def heads(h: torch.Tensor) -> torch.Tensor:
            return h.view(b, self.n_heads, self.head_dim, t).transpose(2, 3)

        q, k, v = heads(self.conv_q(x)), heads(self.conv_k(x)), heads(self.conv_v(x))
        q, k = self.rope(q), self.rope(k)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(attn_mask == 0, -1e4)
        out = self.drop(torch.softmax(scores, dim=-1)) @ v
        return self.conv_o(out.transpose(2, 3).reshape(b, c, t))


class FFN(nn.Module):
    def __init__(self, channels: int, filter_channels: int, kernel_size: int, p_dropout: float):
        super().__init__()
        self.conv_1 = nn.Conv1d(channels, filter_channels, kernel_size, padding=kernel_size // 2)
        self.conv_2 = nn.Conv1d(filter_channels, channels, kernel_size, padding=kernel_size // 2)
        self.drop = nn.Dropout(p_dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.drop(torch.relu(self.conv_1(x * mask)))
        return self.conv_2(x * mask) * mask


class Encoder(nn.Module):
    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        c = cfg.n_channels
        self.attn = nn.ModuleList(MultiHeadAttention(c, cfg.n_heads, cfg.p_dropout)
                                  for _ in range(cfg.n_layers))
        self.norm_1 = nn.ModuleList(LayerNorm(c) for _ in range(cfg.n_layers))
        self.ffn = nn.ModuleList(FFN(c, cfg.filter_channels, cfg.kernel_size, cfg.p_dropout)
                                 for _ in range(cfg.n_layers))
        self.norm_2 = nn.ModuleList(LayerNorm(c) for _ in range(cfg.n_layers))
        self.drop = nn.Dropout(cfg.p_dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        attn_mask = mask.unsqueeze(2) * mask.unsqueeze(-1)
        for attn, norm_1, ffn, norm_2 in zip(self.attn, self.norm_1, self.ffn, self.norm_2,
                                             strict=True):
            x = norm_1(x + self.drop(attn(x, attn_mask)))
            x = norm_2(x + self.drop(ffn(x, mask)))
        return x * mask


class DurationPredictor(nn.Module):
    def __init__(self, in_channels: int, cfg: DurationConfig):
        super().__init__()
        k, f = cfg.kernel_size, cfg.filter_channels
        self.conv_1 = nn.Conv1d(in_channels, f, k, padding=k // 2)
        self.norm_1 = LayerNorm(f)
        self.conv_2 = nn.Conv1d(f, f, k, padding=k // 2)
        self.norm_2 = LayerNorm(f)
        self.proj = nn.Conv1d(f, 1, 1)
        self.drop = nn.Dropout(cfg.p_dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.norm_1(torch.relu(self.conv_1(x * mask))))
        x = self.drop(self.norm_2(torch.relu(self.conv_2(x * mask))))
        return self.proj(x * mask) * mask  # log durations (batch, 1, text)


class TextEncoder(nn.Module):
    def __init__(self, n_vocab: int, n_feats: int, enc: EncoderConfig, dur: DurationConfig):
        super().__init__()
        c = enc.n_channels
        self.n_channels = c
        self.emb = nn.Embedding(n_vocab, c)
        nn.init.normal_(self.emb.weight, 0.0, c**-0.5)
        self.prenet = ConvReluNorm(c, kernel_size=5, n_layers=3, p_dropout=0.5) \
            if enc.use_prenet else None
        self.encoder = Encoder(enc)
        self.proj_m = nn.Conv1d(c, n_feats, 1)
        self.proj_w = DurationPredictor(c, dur)

    def forward(self, x: torch.Tensor, x_lengths: torch.Tensor):
        """Symbol IDs (batch, text) -> mu (batch, n_feats, text), log durations, mask."""
        h = (self.emb(x) * math.sqrt(self.n_channels)).transpose(1, 2)
        mask = sequence_mask(x_lengths, x.shape[1]).unsqueeze(1).to(h.dtype)
        if self.prenet is not None:
            h = self.prenet(h, mask)
        h = self.encoder(h, mask)
        return self.proj_m(h) * mask, self.proj_w(h.detach(), mask), mask
