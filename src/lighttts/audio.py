"""Audio loading, cleanup and mel spectrograms.

The mel spectrogram matches the one Vocos was trained on: torchaudio's
MelSpectrogram with power 1, HTK mel scale, no filter normalization,
centered frames with reflect padding, then the natural log after clamping.
It is written here with plain torch so the project does not depend on torchaudio.
"""

from __future__ import annotations

import math

import numpy as np
import pyloudnorm
import soundfile as sf
import torch
from scipy.signal import resample_poly

from lighttts.config import AudioConfig


def load_mono(path) -> tuple[np.ndarray, int]:
    """Read a file as float32 mono, averaging channels if needed."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    return audio.mean(axis=1), sr


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    g = math.gcd(sr_in, sr_out)
    return resample_poly(audio, sr_out // g, sr_in // g).astype(np.float32)


def trim_silence(audio: np.ndarray, sr: int, top_db: float = 40.0, pad_ms: float = 100.0,
                 frame_ms: float = 20.0) -> np.ndarray:
    """Cut leading and trailing frames quieter than (loudest frame - top_db), keeping pad_ms."""
    frame = max(1, int(sr * frame_ms / 1000))
    n_frames = len(audio) // frame
    if n_frames == 0:
        return audio
    rms = np.sqrt(np.mean(audio[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-10))
    loud = np.flatnonzero(db > db.max() - top_db)
    pad = int(sr * pad_ms / 1000)
    start = max(0, loud[0] * frame - pad)
    end = min(len(audio), (loud[-1] + 1) * frame + pad)
    return audio[start:end]


def normalize_loudness(audio: np.ndarray, sr: int, target_lufs: float = -23.0,
                       peak_db: float = -1.0) -> np.ndarray:
    """Scale to target integrated loudness, then lower the gain if the peak would pass peak_db."""
    loudness = pyloudnorm.Meter(sr).integrated_loudness(audio)
    if not np.isfinite(loudness):  # silence: nothing to measure
        return audio
    out = audio * 10 ** ((target_lufs - loudness) / 20)
    peak_limit = 10 ** (peak_db / 20)
    peak = np.abs(out).max()
    if peak > peak_limit:
        out = out * (peak_limit / peak)
    return out.astype(np.float32)


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> np.ndarray:
    """Triangular HTK-scale filters, unnormalized; shape (n_fft // 2 + 1, n_mels)."""
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_freqs = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2))
    widths = np.diff(mel_freqs)
    slopes = mel_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / widths[:-1]
    up = slopes[:, 2:] / widths[1:]
    return np.maximum(0.0, np.minimum(down, up)).astype(np.float32)


class MelSpectrogram(torch.nn.Module):
    """Waveform (batch, samples) -> log mel (batch, n_mels, frames)."""

    def __init__(self, cfg: AudioConfig):
        super().__init__()
        self.n_fft, self.hop, self.win = cfg.n_fft, cfg.hop_length, cfg.win_length
        self.log_clamp = cfg.log_clamp
        f_max = cfg.sample_rate / 2 if cfg.f_max is None else cfg.f_max
        fb = mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels, cfg.f_min, f_max)
        self.register_buffer("fb", torch.from_numpy(fb), persistent=False)
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(wav, self.n_fft, self.hop, self.win, self.window, center=True,
                          pad_mode="reflect", return_complex=True).abs()
        mel = torch.matmul(spec.transpose(-1, -2), self.fb).transpose(-1, -2)
        return torch.log(torch.clamp(mel, min=self.log_clamp))
