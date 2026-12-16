import librosa
import numpy as np
import pyloudnorm
import pytest
import torch

from lighttts.audio import (
    MelSpectrogram,
    mel_filterbank,
    normalize_loudness,
    resample,
    trim_silence,
)
from lighttts.config import AudioConfig

SR = 24000


def tone(freq=440.0, seconds=1.0, sr=SR, amp=0.3):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_filterbank_matches_librosa_htk():
    ours = mel_filterbank(SR, 1024, 100, 0.0, SR / 2)
    ref = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=100, fmin=0.0, fmax=SR / 2,
                              htk=True, norm=None).T
    assert ours.shape == (513, 100)
    np.testing.assert_allclose(ours, ref, atol=1e-6)


def test_log_mel_matches_librosa():
    y = np.random.default_rng(0).standard_normal(SR).astype(np.float32) * 0.1
    ours = MelSpectrogram(AudioConfig())(torch.from_numpy(y)[None])[0].numpy()
    ref = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=256, win_length=1024,
                                         window="hann", center=True, pad_mode="reflect",
                                         power=1.0, n_mels=100, fmin=0.0, fmax=SR / 2,
                                         htk=True, norm=None)
    ref = np.log(np.maximum(ref, AudioConfig().log_clamp))
    assert ours.shape == (100, 1 + SR // 256)
    np.testing.assert_allclose(ours, ref, atol=1e-3)


def test_resample_keeps_length_ratio_and_pitch():
    y = tone(1000.0, sr=22050)
    out = resample(y, 22050, SR)
    assert len(out) == SR
    peak_hz = np.argmax(np.abs(np.fft.rfft(out))) * SR / len(out)
    assert peak_hz == pytest.approx(1000.0, abs=2)


def test_trim_keeps_speech_plus_padding():
    silence = np.zeros(SR // 2, dtype=np.float32)
    y = np.concatenate([silence, tone(), silence])
    out = trim_silence(y, SR, pad_ms=100)
    assert len(out) == pytest.approx(SR + 2 * SR // 10, abs=SR // 50)


def test_loudness_reaches_target_and_respects_peak():
    out = normalize_loudness(tone(amp=0.05), SR)
    assert pyloudnorm.Meter(SR).integrated_loudness(out) == pytest.approx(-23.0, abs=0.1)
    spiky = tone(amp=0.01)
    spiky[100] = 1.0  # one loud click: the peak limit must win over the loudness target
    out = normalize_loudness(spiky, SR)
    assert np.abs(out).max() <= 10 ** (-1 / 20) + 1e-6
