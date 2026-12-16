"""Flow-matching decoder (Matcha-TTS design): a 1D U-Net with Transformer blocks.

Given a noisy mel x_t, the time t and the aligned text prior mu, it predicts the
velocity that moves x_t toward the clean mel along a straight path.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from lighttts.config import DecoderConfig


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor, scale: float = 1000.0) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device).float()
                          * -(math.log(10000.0) / (half - 1)))
        angles = scale * t.float().reshape(-1, 1) * freqs[None, :]
        return torch.cat([angles.sin(), angles.cos()], dim=-1)


class Block1D(nn.Module):
    def __init__(self, dim: int, dim_out: int, groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(dim, dim_out, 3, padding=1),
                                   nn.GroupNorm(groups, dim_out), nn.Mish())

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.block(x * mask) * mask


class ResnetBlock1D(nn.Module):
    def __init__(self, dim: int, dim_out: int, time_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(nn.Mish(), nn.Linear(time_dim, dim_out))
        self.block1 = Block1D(dim, dim_out)
        self.block2 = Block1D(dim_out, dim_out)
        self.res_conv = nn.Conv1d(dim, dim_out, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        h = self.block1(x, mask) + self.mlp(t).unsqueeze(-1)
        return self.block2(h, mask) + self.res_conv(x * mask)


class SnakeBeta(nn.Module):
    """Linear projection followed by x + 1/beta * sin^2(alpha * x), per channel."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)
        self.log_alpha = nn.Parameter(torch.zeros(out_features))
        self.log_beta = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        alpha, beta = self.log_alpha.exp(), self.log_beta.exp()
        return x + (1.0 / (beta + 1e-9)) * torch.sin(x * alpha) ** 2


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, dropout: float):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        inner = heads * head_dim
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_k = nn.Linear(dim, inner, bias=False)
        self.to_v = nn.Linear(dim, inner, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape

        def heads(h: torch.Tensor) -> torch.Tensor:
            return h.view(b, t, self.heads, self.head_dim).transpose(1, 2)

        out = F.scaled_dot_product_attention(heads(self.to_q(x)), heads(self.to_k(x)),
                                             heads(self.to_v(x)),
                                             attn_mask=key_mask[:, None, None, :])
        return self.to_out(out.transpose(1, 2).reshape(b, t, -1))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads, head_dim, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(SnakeBeta(dim, 4 * dim), nn.Dropout(dropout),
                                nn.Linear(4 * dim, dim))

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_mask)
        return x + self.ff(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, n_feats: int, cfg: DecoderConfig):
        super().__init__()
        channels = tuple(cfg.channels)
        in_ch, time_dim = 2 * n_feats, channels[0] * 4
        self.downsample_factor = 2 ** (len(channels) - 1)
        self.time_emb = SinusoidalPosEmb(in_ch)
        self.time_mlp = nn.Sequential(nn.Linear(in_ch, time_dim), nn.SiLU(),
                                      nn.Linear(time_dim, time_dim))

        def transformers(dim: int) -> nn.ModuleList:
            return nn.ModuleList(TransformerBlock(dim, cfg.num_heads, cfg.attention_head_dim,
                                                  cfg.dropout) for _ in range(cfg.n_blocks))

        self.down = nn.ModuleList()
        prev = in_ch
        for i, ch in enumerate(channels):
            last = i == len(channels) - 1
            resample = nn.Conv1d(ch, ch, 3, padding=1) if last else nn.Conv1d(ch, ch, 3, 2, 1)
            self.down.append(nn.ModuleList([ResnetBlock1D(prev, ch, time_dim), transformers(ch),
                                            resample]))
            prev = ch
        self.mid = nn.ModuleList(
            nn.ModuleList([ResnetBlock1D(channels[-1], channels[-1], time_dim),
                           transformers(channels[-1])]) for _ in range(cfg.num_mid_blocks))
        up_channels = channels[::-1] + (channels[0],)
        self.up = nn.ModuleList()
        for i in range(len(up_channels) - 1):
            ch_in, ch = up_channels[i] * 2, up_channels[i + 1]
            last = i == len(up_channels) - 2
            resample = (nn.Conv1d(ch, ch, 3, padding=1) if last
                        else nn.ConvTranspose1d(ch, ch, 4, 2, 1))
            self.up.append(nn.ModuleList([ResnetBlock1D(ch_in, ch, time_dim), transformers(ch),
                                          resample]))
        self.final_block = Block1D(channels[0], channels[0])
        self.final_proj = nn.Conv1d(channels[0], n_feats, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _attend(x: torch.Tensor, blocks: nn.ModuleList, mask: torch.Tensor) -> torch.Tensor:
        key_mask = mask[:, 0, :].bool()
        x = x.transpose(1, 2)
        for block in blocks:
            x = block(x, key_mask)
        return x.transpose(1, 2)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, mu: torch.Tensor,
                t: torch.Tensor) -> torch.Tensor:
        """x, mu: (batch, n_feats, frames); mask: (batch, 1, frames); t: (batch,) in [0, 1]."""
        t = self.time_mlp(self.time_emb(t).to(x.dtype))
        x = torch.cat([x, mu], dim=1)
        skips, masks = [], [mask]
        for resnet, blocks, downsample in self.down:
            m = masks[-1]
            x = self._attend(resnet(x, m, t), blocks, m)
            skips.append(x)
            x = downsample(x * m)
            masks.append(m[:, :, ::2])
        masks = masks[:-1]
        m = masks[-1]
        for resnet, blocks in self.mid:
            x = self._attend(resnet(x, m, t), blocks, m)
        for resnet, blocks, upsample in self.up:
            m = masks.pop()
            x = self._attend(resnet(torch.cat([x, skips.pop()], dim=1), m, t), blocks, m)
            x = upsample(x * m)
        x = self.final_block(x, m)
        return self.final_proj(x * m) * mask
