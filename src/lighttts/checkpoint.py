"""Saving and loading acoustic-model checkpoints. Everything needed for inference travels in
the file: weights, mel statistics, the merged config and the symbol list."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf

from lighttts.config import Config, validate
from lighttts.models.acoustic import AcousticModel


def config_to_yaml(cfg: Config) -> str:
    return OmegaConf.to_yaml(OmegaConf.structured(cfg))


def config_from_yaml(text: str) -> Config:
    merged = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.create(text))
    return validate(OmegaConf.to_object(merged))


def save_inference_checkpoint(path: str | Path, model: AcousticModel, cfg: Config,
                              symbols: list[str], step: int) -> None:
    torch.save({"model": model.state_dict(), "config": config_to_yaml(cfg),
                "symbols": symbols, "step": step}, path)


def load_acoustic(path: str | Path, device: str = "cpu"):
    """Checkpoint -> (model in eval mode, config, symbols)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    cfg = config_from_yaml(ckpt["config"])
    model = AcousticModel(len(ckpt["symbols"]), cfg)
    weights = ckpt["ema"] if "ema" in ckpt else ckpt["model"]
    model.load_state_dict(weights)
    return model.to(device).eval(), cfg, ckpt["symbols"]
