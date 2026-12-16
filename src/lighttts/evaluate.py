"""Evaluate a trained model, with Whisper as the listener.

  python -m lighttts.evaluate --checkpoint runs/ljspeech_char/ema_0150000.pt \\
      --vocoder runs/ljspeech_vocoder/vocoder_0050000.pt --manifest data/ljspeech/test.jsonl \\
      --sentences eval/english_hard.txt eval/english_robustness.txt \\
      --whisper models/faster-whisper-large-v3-turbo --language en --out runs/eval

For the manifest's clips it compares real recordings, real recordings passed through the
vocoder, and speech synthesized from the text. It also measures how closely predicted mels
follow the real ones when durations come from the real audio. Sentence files are
synthesized and checked for skipped, repeated or garbled words. Writes report.md,
results.json and every synthesized and vocoded clip to --out.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader

from lighttts.audio import MelSpectrogram, load_mono, resample
from lighttts.checkpoint import load_acoustic
from lighttts.data import read_manifest
from lighttts.data.check_transcripts import char_error_rate, comparable, digits_only, edit_distance
from lighttts.data.dataset import TTSDataset, collate
from lighttts.models.vocos import Vocos
from lighttts.text import Tokenizer, intersperse

FAIL_CER = 0.3  # a sentence above this counts as a failure: skipped, repeated or garbled words


def word_error_rate(reference: str, hypothesis: str) -> float:
    def words(text: str) -> Sequence[str]:
        return [w for w in (comparable(x) for x in text.split()) if w]

    ref = words(reference)
    return edit_distance(ref, words(hypothesis)) / max(len(ref), 1)


class Evaluator:
    def __init__(self, checkpoint: str, vocoder: str | None, whisper: str, language: str,
                 device: str):
        from faster_whisper import WhisperModel

        self.device = device
        self.model, self.cfg, symbols = load_acoustic(checkpoint, device)
        self.tokenizer = Tokenizer(symbols, self.cfg.text.unicode_form, self.cfg.text.lowercase)
        self.vocoder = Vocos(self.cfg.audio, self.cfg.vocoder)
        self.vocoder.load(vocoder or self.cfg.vocoder.pretrained_dir)
        self.vocoder = self.vocoder.to(device).eval()
        self.mel = MelSpectrogram(self.cfg.audio).to(device)
        self.whisper = WhisperModel(whisper, device=device, local_files_only=True,
                                    compute_type="float16" if device == "cuda" else "int8")
        self.language = language
        self.sr = self.cfg.audio.sample_rate
        self.synth_seconds = 0.0  # compute time spent synthesizing
        self.audio_seconds = 0.0  # length of the audio synthesized

    def _sync(self) -> None:
        if self.device == "cuda":
            torch.cuda.synchronize()

    @torch.no_grad()
    def synthesize(self, text: str) -> np.ndarray:
        encoded = self.tokenizer.encode(text)
        if not encoded:  # nothing the model knows: count it as a failure, not a crash
            return np.zeros(0, dtype=np.float32)
        ids = torch.tensor([intersperse(encoded)], device=self.device)
        self._sync()
        start = time.perf_counter()
        mel, _ = self.model.synthesise(ids, torch.tensor([ids.shape[1]], device=self.device),
                                       self.cfg.model.flow.n_steps, self.cfg.model.flow.temperature)
        wav = self.vocoder(mel)[0]
        self._sync()
        self.synth_seconds += time.perf_counter() - start
        wav = wav.float().cpu().numpy()
        self.audio_seconds += len(wav) / self.sr
        return wav

    @torch.no_grad()
    def vocode(self, wav: np.ndarray) -> np.ndarray:
        mel = self.mel(torch.from_numpy(wav)[None].to(self.device))
        return self.vocoder(mel)[0, : len(wav)].float().cpu().numpy()

    def score(self, text: str, wav: np.ndarray) -> dict:
        if len(wav) == 0:
            return {"heard": "", "cer": 1.0, "wer": 1.0, "numbers_as_digits": False}
        segments, _ = self.whisper.transcribe(resample(wav, self.sr, 16000), language=self.language)
        heard = " ".join(s.text.strip() for s in segments)
        return {"heard": heard, "cer": char_error_rate(text, heard),
                "wer": word_error_rate(text, heard), "numbers_as_digits": digits_only(text, heard)}

    @torch.no_grad()
    def aligned_mel_error(self, manifest: Path) -> float:
        """Mean |predicted - real| log mel with durations from the real audio (natural units)."""
        m = self.model
        data = TTSDataset(manifest, self.tokenizer, self.cfg.audio, m.mel_mean.item(),
                          m.mel_std.item())
        loader = DataLoader(data, batch_size=16, collate_fn=partial(
            collate, length_multiple=m.decoder.downsample_factor))
        total, frames = 0.0, 0
        for x, xl, y, yl in loader:
            x, xl, y, yl = (t.to(self.device) for t in (x, xl, y, yl))
            pred = m.synthesise_aligned(x, xl, y, yl, self.cfg.model.flow.n_steps,
                                        self.cfg.model.flow.temperature)
            real = y * m.mel_std + m.mel_mean
            mask = (torch.arange(y.shape[-1], device=self.device)[None, :] < yl[:, None])
            total += ((pred - real).abs() * mask[:, None, :]).sum().item()
            frames += int(mask.sum()) * y.shape[1]
        return total / frames


def mean(values) -> float:
    return float(statistics.fmean(values)) if values else float("nan")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vocoder", help="Vocos folder or train_vocoder .pt (default: config's)")
    p.add_argument("--manifest", type=Path, help="clips with real recordings, e.g. test.jsonl")
    p.add_argument("--sentences", nargs="*", type=Path, default=[], help="text files, one per line")
    p.add_argument("--whisper", required=True, help="local faster-whisper model folder")
    p.add_argument("--language", required=True, help="Whisper language code, e.g. en")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ev = Evaluator(args.checkpoint, args.vocoder, args.whisper, args.language, device)
    args.out.mkdir(parents=True, exist_ok=True)
    results: dict = {"checkpoint": args.checkpoint, "vocoder": args.vocoder, "device": device}
    lines = [f"# Evaluation: {args.checkpoint}", "",
             f"- Vocoder: {args.vocoder or ev.cfg.vocoder.pretrained_dir}",
             f"- Listener: Whisper {args.whisper}, language {args.language}; device {device}", ""]

    if args.manifest:
        rows = read_manifest(args.manifest)
        items = []
        for row in rows:
            real, _ = load_mono(args.manifest.parent / row["audio"])
            vocoded, synth = ev.vocode(real), ev.synthesize(row["text"])
            for kind, wav in (("vocoded", vocoded), ("synth", synth)):
                (args.out / kind).mkdir(exist_ok=True)
                sf.write(args.out / kind / f"{row['id']}.wav", wav, ev.sr)
            items.append({"id": row["id"], "text": row["text"],
                          "real": ev.score(row["text"], real),
                          "vocoded": ev.score(row["text"], vocoded),
                          "synth": ev.score(row["text"], synth),
                          "seconds_real": len(real) / ev.sr, "seconds_synth": len(synth) / ev.sr})
        aligned = ev.aligned_mel_error(args.manifest)
        summary = {kind: {"wer": mean([i[kind]["wer"] for i in items]),
                          "cer": mean([i[kind]["cer"] for i in items])}
                   for kind in ("real", "vocoded", "synth")}
        for rate in ("wer", "cer"):  # undefined when the real recordings had no errors at all
            real = summary["real"][rate]
            summary[f"{rate}_ratio_synth_to_real"] = summary["synth"][rate] / real if real else None
        summary["aligned_mel_l1"] = aligned
        summary["length_ratio_synth_to_real"] = (sum(i["seconds_synth"] for i in items)
                                                 / sum(i["seconds_real"] for i in items))
        results["manifest"] = {"path": str(args.manifest), "summary": summary, "items": items}
        lines += [f"## {args.manifest} ({len(items)} clips)", "",
                  "| Audio | Word error rate | Character error rate |", "| --- | --- | --- |"]
        for kind, name in (("real", "Real recordings"), ("vocoded", "Real, through the vocoder"),
                           ("synth", "Synthesized from text")):
            lines.append(f"| {name} | {summary[kind]['wer']:.1%} | {summary[kind]['cer']:.1%} |")
        def ratio(name: str) -> str:
            value = summary[f"{name}_ratio_synth_to_real"]
            return "n/a (real recordings had no errors)" if value is None else f"{value:.2f}"

        lines += ["", "- Synthesized error rate relative to real recordings (target: at most "
                  f"1.5): words {ratio('wer')}, characters {ratio('cer')}. For languages "
                  "written without spaces between words, use the character figure.",
                  f"- Predicted vs real log mel with real durations: mean error {aligned:.3f}.",
                  f"- Synthesized speech is {summary['length_ratio_synth_to_real']:.2f} times "
                  "as long as the real recordings.", "", "Worst synthesized clips:", ""]
        for i in sorted(items, key=lambda i: -i["synth"]["cer"])[:10]:
            lines += [f"- {i['id']} ({i['synth']['cer']:.0%}): text: {i['text']}",
                      f"  heard: {i['synth']['heard']}"]
        lines.append("")

    results["sentences"] = {}
    for path in args.sentences:
        texts = [t for t in path.read_text(encoding="utf-8-sig").splitlines() if t.strip()]
        if not texts:
            lines += [f"## {path}", "", "- No sentences in this file.", ""]
            continue
        (args.out / path.stem).mkdir(exist_ok=True)
        items = []
        for n, text in enumerate(texts):
            wav = ev.synthesize(text)
            sf.write(args.out / path.stem / f"{n:03d}.wav", wav, ev.sr)
            items.append({"n": n, "text": text, **ev.score(text, wav)})
        failures = [i for i in items if i["cer"] > FAIL_CER and not i["numbers_as_digits"]]
        results["sentences"][str(path)] = {"cer": mean([i["cer"] for i in items]),
                                           "failures": len(failures), "items": items}
        lines += [f"## {path} ({len(items)} sentences)", "",
                  f"- Character error rate: mean {mean([i['cer'] for i in items]):.1%}",
                  f"- Failures (error above {FAIL_CER:.0%}, numbers-as-digits excluded): "
                  f"{len(failures)} ({len(failures) / len(items):.1%})", ""]
        for i in failures:
            lines += [f"- {i['n']:03d} ({i['cer']:.0%}): text: {i['text']}",
                      f"  heard: {i['heard']}"]
        lines.append("")

    rtf = ev.synth_seconds / max(ev.audio_seconds, 1e-9)
    results["real_time_factor"] = rtf
    lines.append(f"Real-time factor on {device} (PyTorch, acoustic model and vocoder): {rtf:.3f}")
    (args.out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
