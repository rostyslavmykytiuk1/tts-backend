"""Export a trained model to ONNX, for CPU inference without PyTorch (lighttts.onnx_tts).

  python -m lighttts.export_onnx --checkpoint runs/ljspeech_char/ema_0150000.pt \\
      --vocoder runs/ljspeech_vocoder/vocoder_0050000.pt --out exported/ljspeech

Writes to --out:
  encoder.onnx   symbol IDs -> mu and log durations
  decoder.onnx   one flow-matching step: (x_t, mask, mu, t) -> velocity
  vocoder.onnx   log mel -> STFT log magnitude and phase (the inverse STFT runs in NumPy)
  model.json     symbols, text and audio settings, mel statistics, synthesis defaults
Each graph is checked against PyTorch on random inputs before the command finishes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from lighttts.checkpoint import load_acoustic
from lighttts.models.vocos import Vocos

OPSET = 17


class EncoderGraph(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder

    def forward(self, ids: torch.Tensor):
        lengths = (ids >= 0).sum(1)  # one unpadded sentence per call
        mu, logw, _ = self.encoder(ids, lengths)
        return mu, logw


class VocoderGraph(nn.Module):
    def __init__(self, vocos: Vocos):
        super().__init__()
        self.backbone, self.out = vocos.backbone, vocos.head.out

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.out(self.backbone(mel)).transpose(1, 2)


def _export(module: nn.Module, inputs: tuple, path: Path, names_in: list[str],
            names_out: list[str], dynamic: dict) -> None:
    torch.onnx.export(module, inputs, str(path), input_names=names_in, output_names=names_out,
                      dynamic_axes=dynamic, opset_version=OPSET, dynamo=False)


def _check(module: nn.Module, inputs: tuple, path: Path, names_in: list[str]) -> float:
    """Largest absolute difference between PyTorch and ONNX Runtime outputs."""
    with torch.no_grad():
        ref = module(*inputs)
    ref = ref if isinstance(ref, tuple) else (ref,)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {n: t.numpy() for n, t in zip(names_in, inputs, strict=True)})
    return max(float(np.abs(r.numpy() - g).max()) for r, g in zip(ref, got, strict=True))


def export(checkpoint: str, vocoder: str | None, out: Path) -> dict[str, float]:
    model, cfg, symbols = load_acoustic(checkpoint)
    vocos = Vocos(cfg.audio, cfg.vocoder)
    vocos.load(vocoder or cfg.vocoder.pretrained_dir)
    vocos.eval()
    out.mkdir(parents=True, exist_ok=True)
    n_mels, frames = cfg.audio.n_mels, 40
    graphs = {
        "encoder": (EncoderGraph(model.encoder).eval(),
                    (torch.randint(1, len(symbols), (1, 23)),), ["ids"], ["mu", "logw"],
                    {"ids": {1: "symbols"}, "mu": {2: "symbols"}, "logw": {2: "symbols"}}),
        "decoder": (model.decoder.eval(),
                    (torch.randn(1, n_mels, frames), torch.ones(1, 1, frames),
                     torch.randn(1, n_mels, frames), torch.tensor([0.25])),
                    ["x", "mask", "mu", "t"], ["velocity"],
                    {"x": {2: "frames"}, "mask": {2: "frames"}, "mu": {2: "frames"},
                     "velocity": {2: "frames"}}),
        "vocoder": (VocoderGraph(vocos).eval(), (torch.randn(1, n_mels, frames) - 2.0,),
                    ["mel"], ["spectrum"], {"mel": {2: "frames"}, "spectrum": {2: "frames"}}),
    }
    errors = {}
    for name, (module, inputs, names_in, names_out, dynamic) in graphs.items():
        _export(module, inputs, out / f"{name}.onnx", names_in, names_out, dynamic)
        # check on a different length than the one traced, so dynamic shapes are exercised
        if name == "encoder":
            check_inputs = (torch.randint(1, len(symbols), (1, 57)),)
        else:
            check_inputs = tuple(t[..., : frames // 2] if t.dim() == 3 else t for t in inputs)
        errors[name] = _check(module, check_inputs, out / f"{name}.onnx", names_in)
    meta = {
        "symbols": symbols, "unicode_form": cfg.text.unicode_form,
        "lowercase": cfg.text.lowercase, "sample_rate": cfg.audio.sample_rate,
        "n_fft": cfg.audio.n_fft, "hop_length": cfg.audio.hop_length, "n_mels": n_mels,
        "mel_mean": model.mel_mean.item(), "mel_std": model.mel_std.item(),
        "n_steps": cfg.model.flow.n_steps, "temperature": cfg.model.flow.temperature,
        "downsample_factor": model.decoder.downsample_factor,
    }
    (out / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    return errors


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vocoder", help="Vocos folder or train_vocoder .pt (default: config's)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    errors = export(args.checkpoint, args.vocoder, args.out)
    for name, err in errors.items():
        print(f"{name}.onnx: largest difference from PyTorch {err:.2e}")
    if max(errors.values()) > 1e-3:
        raise SystemExit("ONNX outputs differ from PyTorch by more than 1e-3")
    print(f"exported to {args.out}")


if __name__ == "__main__":
    main()
