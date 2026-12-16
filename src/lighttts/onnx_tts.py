"""Text -> speech on a CPU with ONNX Runtime and NumPy only; PyTorch is not needed.

  python -m lighttts.onnx_tts --model exported/ljspeech --text "Hello there." --out out.wav

From Python:

  from lighttts.onnx_tts import Synthesizer
  tts = Synthesizer("exported/ljspeech")
  audio = tts.synthesize("Text written exactly as it should be spoken.")  # float32
  for chunk in tts.stream(long_text): ...                                   # one per sentence

Long text is split into sentences; each is synthesized on its own and joined with a short
pause, so the first sentence can play while the rest is made.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnxruntime as ort

from lighttts.text import Tokenizer, intersperse

_CLOSERS = "\"'”’)\\]」』"  # quotes and brackets that may follow an end mark
# Latin-style marks end a sentence only before a space; full-width marks (CJK) and other
# scripts' marks (danda, Arabic question mark, Ethiopic full stop) end one with or without.
_SENTENCE_END = re.compile(f"[.!?;][{_CLOSERS}]*\\s+"
                           f"|[。！？；।؟።][{_CLOSERS}]*\\s*"
                           "|\\n+")
_CLAUSE_END = re.compile(",\\s+|[，、]\\s*")


def _pieces(text: str, pattern: re.Pattern) -> list[str]:
    """Split after each match, keeping the mark (and original spacing) with its piece."""
    pieces, start = [], 0
    for m in pattern.finditer(text):
        pieces.append(text[start:m.end()])
        start = m.end()
    pieces.append(text[start:])
    return [p for p in pieces if p.strip()]


def _cut(text: str, max_chars: int) -> list[str]:
    """Cut at the last whitespace before the limit, or at the limit when there is none."""
    out = []
    while len(text) > max_chars:  # any whitespace: raw text may use tabs or no-break spaces
        cut = max((i for i in range(1, max_chars + 1) if text[i].isspace()), default=0)
        if cut == 0:  # no space: cut at the limit, but keep combining marks with their letter
            cut = max_chars
            while cut > 0 and unicodedata.category(text[cut]).startswith("M"):
                cut -= 1
            cut = cut or max_chars  # only marks before the limit: cut there anyway
        out.append(text[:cut].strip())
        text = text[cut:].strip()
    return out + [text] if text else out


def split_sentences(text: str, max_chars: int = 250) -> list[str]:
    """Split at sentence ends and line breaks; split parts longer than max_chars at clause
    marks, then at spaces, so no part exceeds max_chars."""
    parts: list[str] = []
    for sentence in _pieces(text, _SENTENCE_END):
        long = len(sentence.strip()) > max_chars
        chunk = ""
        for clause in _pieces(sentence, _CLAUSE_END) if long else [sentence]:
            if chunk.strip() and len((chunk + clause).strip()) > max_chars:
                parts += _cut(chunk.strip(), max_chars)
                chunk = ""
            chunk += clause
        if chunk.strip():
            parts += _cut(chunk.strip(), max_chars)
    return parts


def hann_window(n: int) -> np.ndarray:
    """Periodic Hann window, as torch.hann_window."""
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


def istft(spec: np.ndarray, n_fft: int, hop: int, window: np.ndarray) -> np.ndarray:
    """Inverse STFT of (n_fft // 2 + 1, frames), centered frames, as torch.istft(center=True)."""
    frames = np.fft.irfft(spec, n=n_fft, axis=0).astype(np.float32) * window[:, None]
    n = spec.shape[1]
    length = n_fft + hop * (n - 1)
    out = np.zeros(length, dtype=np.float32)
    envelope = np.zeros(length, dtype=np.float32)
    w2 = window**2
    for i in range(n):
        out[i * hop: i * hop + n_fft] += frames[:, i]
        envelope[i * hop: i * hop + n_fft] += w2
    half = n_fft // 2
    out, envelope = out[half: length - half], envelope[half: length - half]
    return out / np.where(envelope > 1e-11, envelope, 1.0)


class Synthesizer:
    def __init__(self, model_dir: str | Path, threads: int = 4):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        def session(name: str) -> ort.InferenceSession:
            return ort.InferenceSession(str(model_dir / f"{name}.onnx"), opts,
                                        providers=["CPUExecutionProvider"])

        self.encoder, self.decoder, self.vocoder = (session(n) for n in
                                                    ("encoder", "decoder", "vocoder"))
        m = self.meta
        self.tokenizer = Tokenizer(m["symbols"], m["unicode_form"], m["lowercase"])
        self.sample_rate = m["sample_rate"]
        self.window = hann_window(m["n_fft"])

    def unknown(self, text: str) -> set[str]:
        """Characters the model never saw; they are skipped."""
        return self.tokenizer.unknown(text)

    def _sentence(self, text: str, n_steps: int, temperature: float, length_scale: float,
                  rng: np.random.Generator) -> np.ndarray:
        m = self.meta
        ids = self.tokenizer.encode(text)
        if not ids:
            return np.zeros(0, dtype=np.float32)
        mu, logw = self.encoder.run(None, {"ids": np.array([intersperse(ids)], dtype=np.int64)})
        durations = np.ceil(np.exp(logw[0, 0]) * length_scale).astype(np.int64).clip(min=0)
        frames = int(durations.sum())
        if frames == 0:
            return np.zeros(0, dtype=np.float32)
        f = m["downsample_factor"]
        padded = -(-frames // f) * f
        mu_y = np.zeros((1, m["n_mels"], padded), dtype=np.float32)
        mu_y[0, :, :frames] = np.repeat(mu[0], durations, axis=1)
        mask = np.zeros((1, 1, padded), dtype=np.float32)
        mask[..., :frames] = 1.0
        x = rng.standard_normal(mu_y.shape).astype(np.float32) * temperature
        for i in range(n_steps):  # Euler steps from noise (t=0) to mel (t=1)
            t = np.array([i / n_steps], dtype=np.float32)
            x = x + self.decoder.run(None, {"x": x, "mask": mask, "mu": mu_y, "t": t})[0] / n_steps
        mel = (x[:, :, :frames] * m["mel_std"] + m["mel_mean"]).astype(np.float32)
        spec = self.vocoder.run(None, {"mel": mel})[0][0]
        bins = m["n_fft"] // 2 + 1
        magnitude = np.minimum(np.exp(spec[:bins]), 100.0)
        return istft(magnitude * np.exp(1j * spec[bins:]), m["n_fft"], m["hop_length"],
                     self.window)

    def stream(self, text: str, n_steps: int | None = None, temperature: float | None = None,
               length_scale: float = 1.0, seed: int | None = None) -> Iterator[np.ndarray]:
        rng = np.random.default_rng(seed)
        unknown = self.unknown(text)
        if unknown:
            warnings.warn(f"skipping characters the model never saw: {' '.join(sorted(unknown))}",
                          stacklevel=2)
        for sentence in split_sentences(text):
            yield self._sentence(sentence, n_steps or self.meta["n_steps"],
                                 self.meta["temperature"] if temperature is None else temperature,
                                 length_scale, rng)

    def synthesize(self, text: str, n_steps: int | None = None, temperature: float | None = None,
                   length_scale: float = 1.0, seed: int | None = None,
                   pause: float = 0.2) -> np.ndarray:
        gap = np.zeros(int(pause * self.sample_rate), dtype=np.float32)
        pieces: list[np.ndarray] = []
        for audio in self.stream(text, n_steps, temperature, length_scale, seed):
            pieces += [audio, gap] if len(audio) else []
        return np.concatenate(pieces[:-1]) if pieces else np.zeros(0, dtype=np.float32)


def main(argv: list[str] | None = None) -> None:
    import soundfile as sf

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="folder written by lighttts.export_onnx")
    p.add_argument("--text", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--length-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int)
    args = p.parse_args(argv)

    tts = Synthesizer(args.model, args.threads)
    start = time.perf_counter()
    audio = tts.synthesize(args.text, args.steps, args.temperature, args.length_scale, args.seed)
    seconds = time.perf_counter() - start
    sf.write(args.out, audio, tts.sample_rate)
    length = len(audio) / tts.sample_rate
    print(f"{args.out}: {length:.2f} s of audio in {seconds:.2f} s "
          f"(real-time factor {seconds / max(length, 1e-9):.3f})")


if __name__ == "__main__":
    main()
