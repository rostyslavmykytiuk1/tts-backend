"""Experiment configuration.

Every setting lives in a dataclass below. A run's config is built in layers:
the dataclass defaults, then YAML files (configs/base.yaml, then an experiment
file), then command-line overrides such as ``train.batch_size=16``.
The merged result is validated and saved next to the run's checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf

UNICODE_FORMS = ("NFC", "NFD", "NFKC", "NFKD")
PRECISIONS = ("fp32", "bf16")  # bf16 applies on GPU; CPU runs in fp32
VOCODER_INITS = ("pretrained", "scratch")


@dataclass
class AudioConfig:
    """Waveform and mel-spectrogram settings, shared by both models."""

    sample_rate: int = 24000
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 100
    f_min: float = 0.0
    f_max: float | None = None  # None means sample_rate / 2
    log_clamp: float = 1e-7  # floor before the log of mel magnitudes, as in Vocos


@dataclass
class TextConfig:
    """Character tokenizer settings. No language-specific rules live here."""

    unicode_form: str = "NFC"
    lowercase: bool = True
    symbols_file: str | None = None  # written by the symbol-list builder


@dataclass
class DataConfig:
    train_manifest: str = ""
    val_manifest: str = ""
    min_duration: float = 1.0  # seconds
    max_duration: float = 15.0  # seconds
    num_workers: int = 4


@dataclass
class EncoderConfig:
    n_channels: int = 256
    filter_channels: int = 1024
    n_heads: int = 2
    n_layers: int = 8
    kernel_size: int = 3
    p_dropout: float = 0.1
    use_prenet: bool = True


@dataclass
class DurationConfig:
    filter_channels: int = 256
    kernel_size: int = 3
    p_dropout: float = 0.1


@dataclass
class DecoderConfig:
    channels: list[int] = field(default_factory=lambda: [384, 384])
    dropout: float = 0.05
    attention_head_dim: int = 64
    n_blocks: int = 1
    num_mid_blocks: int = 2
    num_heads: int = 2


@dataclass
class FlowMatchingConfig:
    sigma_min: float = 1e-4
    n_steps: int = 4  # Euler steps at inference
    temperature: float = 0.667  # scale of the starting noise at inference


@dataclass
class ModelConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    duration: DurationConfig = field(default_factory=DurationConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    flow: FlowMatchingConfig = field(default_factory=FlowMatchingConfig)


@dataclass
class VocoderConfig:
    init: str = "pretrained"  # "pretrained" (official Vocos weights) or "scratch"
    # official weights folder, or a vocoder_<step>.pt file from train_vocoder
    pretrained_dir: str = "models/vocos-mel-24khz"
    dim: int = 512
    intermediate_dim: int = 1536
    num_layers: int = 8
    # vocoder training (train_vocoder.py); intervals and seed come from the train section
    segment_samples: int = 16384  # random audio segment per example, about 0.68 s at 24 kHz
    batch_size: int = 16
    learning_rate: float = 2e-4  # Vocos used 5e-4 from zero; fine-tuning uses less
    max_steps: int = 100_000
    mel_loss_coeff: float = 45.0
    mrd_loss_coeff: float = 0.1  # weight of the multi-resolution discriminator's losses
    gta_dir: str | None = None  # predicted mels from export_gta; None = train on real mels


@dataclass
class TrainConfig:
    run_name: str = "default"
    out_dir: str = "runs"
    seed: int = 1234
    batch_size: int = 32
    learning_rate: float = 1e-4
    max_steps: int = 500_000
    precision: str = "bf16"
    ema_decay: float = 0.999
    grad_clip: float = 5.0
    log_every: int = 100
    eval_every: int = 25_000
    ckpt_every: int = 10_000


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    text: TextConfig = field(default_factory=TextConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    vocoder: VocoderConfig = field(default_factory=VocoderConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


class ConfigError(ValueError):
    """Raised when a merged config holds an impossible combination of settings."""


def validate(cfg: Config) -> Config:
    """Check settings that would otherwise fail deep inside training."""
    a = cfg.audio
    problems = []
    if a.win_length > a.n_fft:
        problems.append(f"audio.win_length ({a.win_length}) must not exceed n_fft ({a.n_fft})")
    if not 0 < a.hop_length <= a.win_length:
        problems.append(f"audio.hop_length ({a.hop_length}) must be in 1..win_length")
    nyquist = a.sample_rate / 2
    f_max = nyquist if a.f_max is None else a.f_max
    if not 0 <= a.f_min < f_max <= nyquist:
        problems.append(f"audio band must satisfy 0 <= f_min < f_max <= {nyquist:g} Hz")
    if a.n_mels <= 0:
        problems.append("audio.n_mels must be positive")
    if cfg.text.unicode_form not in UNICODE_FORMS:
        problems.append(f"text.unicode_form must be one of {UNICODE_FORMS}")
    if a.hop_length > 0 and cfg.vocoder.segment_samples % a.hop_length:
        problems.append("vocoder.segment_samples must be a multiple of audio.hop_length")
    if cfg.vocoder.init not in VOCODER_INITS:
        problems.append(f"vocoder.init must be one of {VOCODER_INITS}")
    if cfg.train.precision not in PRECISIONS:
        problems.append(f"train.precision must be one of {PRECISIONS}")
    if not cfg.model.decoder.channels:
        problems.append("model.decoder.channels must list at least one width")
    if cfg.model.encoder.n_channels % cfg.model.encoder.n_heads:
        problems.append("model.encoder.n_channels must be divisible by n_heads")
    if not 0.5 <= cfg.data.min_duration < cfg.data.max_duration:
        problems.append("data durations must satisfy 0.5 <= min_duration < max_duration "
                        "(loudness measurement needs at least 0.4 s)")
    if problems:
        raise ConfigError("; ".join(problems))
    return cfg


def load_config(*yaml_paths: str | Path, overrides: list[str] | None = None) -> Config:
    """Merge defaults, YAML files (in order) and dotlist overrides, then validate."""
    merged = OmegaConf.structured(Config)
    for path in yaml_paths:
        merged = OmegaConf.merge(merged, OmegaConf.load(path))
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))
    cfg = OmegaConf.to_object(merged)
    assert isinstance(cfg, Config)
    return validate(cfg)


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.structured(cfg), path)
