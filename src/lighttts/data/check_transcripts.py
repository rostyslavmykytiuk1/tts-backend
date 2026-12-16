"""Spot-check transcripts against their audio with Whisper.

Transcribes a random sample of a manifest's clips and reports each transcript's
character error rate against the clip's text. Clips above the threshold are worth
a listen: their text may not match what is said.

The Whisper model is read from a local folder; nothing is downloaded here.

  python -m lighttts.data.check_transcripts --manifest data/ljspeech/train.jsonl \\
      --model models/faster-whisper-large-v3-turbo --language en --sample 200
"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from lighttts.audio import load_mono, resample
from lighttts.data import read_manifest


def comparable(text: str) -> str:
    """Lowercase, NFC, and only letters, marks and digits: spacing and punctuation are ignored."""
    text = unicodedata.normalize("NFC", text.lower())
    return "".join(c for c in text if unicodedata.category(c)[0] in "LMN")


def edit_distance(a: Sequence, b: Sequence) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = comparable(reference), comparable(hypothesis)
    return edit_distance(ref, hyp) / max(len(ref), 1)


def digits_only(reference: str, hypothesis: str) -> bool:
    """Whisper wrote digits where the text has none: usually a number the text spells out."""
    return any(c.isdigit() for c in hypothesis) and not any(c.isdigit() for c in reference)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model", required=True, help="local faster-whisper model folder")
    p.add_argument("--language", required=True, help="Whisper language code, e.g. en")
    p.add_argument("--sample", type=int, default=200)
    p.add_argument("--threshold", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cpu")
    p.add_argument("--compute-type", default="int8")
    args = p.parse_args(argv)

    from faster_whisper import WhisperModel

    rows = read_manifest(args.manifest)
    rows = random.Random(args.seed).sample(rows, min(args.sample, len(rows)))
    if not rows:
        raise SystemExit(f"nothing to check: {args.manifest} has no clips, or --sample is 0")
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type,
                         cpu_threads=os.cpu_count() or 1, local_files_only=True)
    results = []
    for i, row in enumerate(rows, 1):
        # Pass samples, not a path: faster-whisper's own decoder breaks with newer PyAV.
        audio, sr = load_mono(args.manifest.parent / row["audio"])
        segments, _ = model.transcribe(resample(audio, sr, 16000), language=args.language)
        hyp = " ".join(s.text.strip() for s in segments)
        results.append((char_error_rate(row["text"], hyp), row["id"], row["text"], hyp))
        print(f"\r{i}/{len(rows)}", end="", flush=True)
    print()

    cers = [r[0] for r in results]
    flagged = sorted((r for r in results if r[0] > args.threshold), reverse=True)
    lines = [f"# Transcript check: {args.manifest}", "",
             f"- Clips checked: {len(results)} (random sample, seed {args.seed})",
             f"- Model: {args.model}, language {args.language}",
             f"- Character error rate: median {statistics.median(cers):.3f}, "
             f"mean {statistics.fmean(cers):.3f}",
             f"- Above {args.threshold:.0%}: {len(flagged)}, of which "
             f"{sum(digits_only(r, h) for _, _, r, h in flagged)} are probably number formatting "
             "(Whisper wrote digits, the text has none)", ""]
    for cer, cid, ref, hyp in flagged:
        tag = " (probably number formatting)" if digits_only(ref, hyp) else ""
        lines += [f"## {cid}: {cer:.1%}{tag}", "", f"- text:    {ref}", f"- whisper: {hyp}", ""]
    out = args.manifest.parent / f"transcript_check_{args.manifest.stem}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:6]))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
