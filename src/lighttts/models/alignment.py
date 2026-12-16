"""Monotonic alignment search and duration-to-path helpers (as in Glow-TTS and Matcha-TTS).

Alignment search finds, for each utterance, the monotonic assignment of mel frames to
text symbols with the highest total log-likelihood, every symbol getting at least one
frame. It runs on the CPU with numba, outside the gradient.
"""

from __future__ import annotations

import numba
import numpy as np
import torch


@numba.njit(cache=True)
def _maximum_path_one(path, value, t_x, t_y):
    # value[x, y]: log-likelihood of frame y under symbol x; overwritten with best path scores
    neg = -1e9
    for y in range(t_y):
        for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
            stay = neg if x == y else value[x, y - 1]
            if x == 0:
                move = 0.0 if y == 0 else neg
            else:
                move = value[x - 1, y - 1]
            value[x, y] += max(stay, move)
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index != 0 and (index == y or value[index, y - 1] < value[index - 1, y - 1]):
            index -= 1


# Sequential on purpose: numba's parallel threads keep spinning after the loop and
# starve PyTorch's own threads (measured: a CPU training step went from 16 s to 0.2 s).
@numba.njit(cache=True)
def _maximum_path_batch(paths, values, t_xs, t_ys):
    for b in range(paths.shape[0]):
        _maximum_path_one(paths[b], values[b], t_xs[b], t_ys[b])


def maximum_path(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """value, mask: (batch, text, frames) -> 0/1 path of the same shape."""
    device, dtype = value.device, value.dtype
    values = (value * mask).detach().float().cpu().numpy().copy()
    paths = np.zeros(values.shape, dtype=np.int32)
    m = mask.detach().cpu()
    t_xs = m.sum(1)[:, 0].int().numpy()
    t_ys = m.sum(2)[:, 0].int().numpy()
    _maximum_path_batch(paths, values, t_xs, t_ys)
    return torch.from_numpy(paths).to(device=device, dtype=dtype)


def sequence_mask(lengths: torch.Tensor, max_length: int | None = None) -> torch.Tensor:
    max_length = int(lengths.max()) if max_length is None else max_length
    return torch.arange(max_length, device=lengths.device)[None, :] < lengths[:, None]


def generate_path(durations: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Integer durations (batch, text) and mask (batch, text, frames) -> 0/1 path."""
    b, t_x, t_y = mask.shape
    ends = torch.cumsum(durations, dim=1)
    path = sequence_mask(ends.reshape(-1), t_y).reshape(b, t_x, t_y).to(mask.dtype)
    path = path - torch.nn.functional.pad(path, (0, 0, 1, 0))[:, :-1]
    return path * mask
