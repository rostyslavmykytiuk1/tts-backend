"""Prepare a dataset for training.

Input: a folder with wavs/ and metadata.csv, one line per clip: `id|text`.
Columns between id and text are ignored; the last column is the text, so
LJSpeech's `id|raw|normalized` works as is. Text must be written as spoken.

Output in --out: wavs/ (resampled, trimmed, loudness-normalized), train/val/test.jsonl,
symbols.json, text.json, mel_stats.json and report.md. Each run rewrites --out/wavs from scratch.
--exclude names a file of clip IDs to leave out, one per line (clips found bad on review).

  python -m lighttts.data.prepare --raw data/raw/LJSpeech-1.1 --out data/ljspeech \
      --exclude configs/ljspeech_exclude.txt
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyloudnorm
import soundfile as sf
import torch
from tqdm import tqdm

from lighttts.audio import MelSpectrogram, load_mono, normalize_loudness, resample, trim_silence
from lighttts.config import AudioConfig, Config, load_config
from lighttts.data import read_id_list
from lighttts.text import (
    build_symbols,
    count_characters,
    normalize_text,
    save_symbols,
    save_text_settings,
)

SPLITS = ("train", "val", "test")


def read_metadata(path: Path) -> list[tuple[str, str]]:
    rows = []
    # utf-8-sig drops a byte-order mark; split on "\n" only, since splitlines() would also
    # break transcripts at rare Unicode separators
    for line in path.read_text(encoding="utf-8-sig").split("\n"):
        line = line.rstrip("\r")
        if not line.strip():
            continue
        parts = line.split("|")
        if len(parts) < 2:
            raise ValueError(f"metadata line needs `id|text`: {line[:80]!r}")
        rows.append((parts[0].strip(), parts[-1].strip()))
    ids = [cid for cid, _ in rows]
    seen: set[str] = set()
    duplicates = sorted({cid for cid in ids if cid in seen or seen.add(cid)})
    if duplicates:
        raise ValueError(f"duplicate clip IDs in {path}: {', '.join(duplicates[:10])}")
    return rows


def process_clip(clip_id: str, raw_dir: Path, out_dir: Path, audio_cfg: AudioConfig,
                 min_dur: float, max_dur: float) -> dict:
    torch.set_num_threads(1)
    try:
        audio, sr = load_mono(raw_dir / "wavs" / f"{clip_id}.wav")
    except Exception:  # noqa: BLE001 - any unreadable file is reported, not fatal
        return {"id": clip_id, "dropped": "missing or unreadable audio file"}
    result = {"id": clip_id, "source_sr": sr, "clipped": float(np.mean(np.abs(audio) >= 0.999))}
    audio = trim_silence(resample(audio, sr, audio_cfg.sample_rate), audio_cfg.sample_rate)
    result["duration"] = len(audio) / audio_cfg.sample_rate
    if not min_dur <= result["duration"] <= max_dur:
        result["dropped"] = f"duration outside {min_dur:g}-{max_dur:g} s"
        return result
    level = pyloudnorm.Meter(audio_cfg.sample_rate).integrated_loudness(audio)
    if not np.isfinite(level) or level < -70:
        result["dropped"] = "silent or nearly silent"
        return result
    audio = normalize_loudness(audio, audio_cfg.sample_rate)
    sf.write(out_dir / "wavs" / f"{clip_id}.wav", audio, audio_cfg.sample_rate, subtype="PCM_16")
    mel = MelSpectrogram(audio_cfg)(torch.from_numpy(audio)[None])[0].double()
    result.update(mel_sum=float(mel.sum()), mel_sq=float((mel**2).sum()), mel_n=mel.numel())
    return result


def histogram(values, bins: int = 10, unit: str = "") -> list[str]:
    counts, edges = np.histogram(values, bins=bins)
    scale = 40 / max(counts.max(), 1)
    return [f"    {lo:6.2f}-{hi:6.2f}{unit} | {'#' * int(round(c * scale)):<40} {c}"
            for lo, hi, c in zip(edges[:-1], edges[1:], counts, strict=True)]


def prepare(raw_dir: Path, out_dir: Path, cfg: Config, n_val: int, n_test: int, seed: int,
            workers: int, exclude: frozenset[str] = frozenset()) -> dict:
    raw_wavs, out_wavs = (raw_dir / "wavs").resolve(), (out_dir / "wavs").resolve()
    if out_wavs == raw_wavs or raw_wavs.is_relative_to(out_wavs):
        raise ValueError("--out must be a different folder from --raw: its wavs/ is rewritten")
    rows = read_metadata(raw_dir / "metadata.csv")
    texts = {cid: normalize_text(t, cfg.text.unicode_form, cfg.text.lowercase) for cid, t in rows}
    shutil.rmtree(out_dir / "wavs", ignore_errors=True)  # no stale clips from an earlier run
    (out_dir / "wavs").mkdir(parents=True)
    todo = [cid for cid, _ in rows if cid not in exclude]

    work = partial(process_clip, raw_dir=raw_dir, out_dir=out_dir, audio_cfg=cfg.audio,
                   min_dur=cfg.data.min_duration, max_dur=cfg.data.max_duration)
    # spawn, not fork: torch starts threads, and forking a threaded process can deadlock
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(tqdm(pool.map(work, todo, chunksize=16), total=len(todo), desc="clips"))
    results += [{"id": cid, "dropped": "excluded by list"} for cid, _ in rows if cid in exclude]
    hop, sr = cfg.audio.hop_length, cfg.audio.sample_rate
    for r in results:
        if "dropped" in r:
            continue
        if not texts[r["id"]]:
            r["dropped"] = "empty text"
        # alignment search needs at least one frame per symbol (characters plus blanks)
        elif 2 * len(texts[r["id"]]) + 1 > 1 + int(r["duration"] * sr) // hop:
            r["dropped"] = "text too long for the audio"
    kept = [r for r in results if "dropped" not in r]
    if len(kept) <= n_val + n_test:
        raise ValueError(f"only {len(kept)} usable clips; need more than val + test")

    rates = np.array([len(texts[r["id"]].replace(" ", "")) / r["duration"] for r in kept])
    z = (rates - rates.mean()) / max(rates.std(), 1e-9)
    flags = {
        "speaking rate 3+ standard deviations from the mean":
            [r["id"] for r, zi in zip(kept, z, strict=True) if abs(zi) > 3],
        "clipping on more than 0.1% of samples": [r["id"] for r in kept if r["clipped"] > 0.001],
        "source sample rate below 22.05 kHz": [r["id"] for r in kept if r["source_sr"] < 22050],
        "digits in text (should be written as words)":
            [r["id"] for r in kept if re.search(r"\d", texts[r["id"]])],
    }

    order = sorted(r["id"] for r in kept)
    random.Random(seed).shuffle(order)
    split_of = {cid: "val" for cid in order[:n_val]}
    split_of.update({cid: "test" for cid in order[n_val:n_val + n_test]})
    for cid in order[n_val + n_test:]:
        split_of[cid] = "train"

    train = [r for r in kept if split_of[r["id"]] == "train"]
    char_counts = count_characters(texts[r["id"]] for r in train)
    symbols = build_symbols(texts[r["id"]] for r in train)
    save_symbols(symbols, out_dir / "symbols.json")
    save_text_settings(out_dir / "text.json", cfg.text.unicode_form, cfg.text.lowercase)
    rare = {c: n for c, n in char_counts.items() if n < 10}
    unknown = sorted({c for r in kept if split_of[r["id"]] != "train"
                      for c in texts[r["id"]] if c not in char_counts})

    for split in SPLITS:
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for r in kept:
                if split_of[r["id"]] == split:
                    fh.write(json.dumps({"id": r["id"], "audio": f"wavs/{r['id']}.wav",
                                         "duration": round(r["duration"], 3),
                                         "text": texts[r["id"]], "speaker": 0, "language": 0},
                                        ensure_ascii=False) + "\n")

    n = sum(r["mel_n"] for r in train)
    mean = sum(r["mel_sum"] for r in train) / n
    std = (sum(r["mel_sq"] for r in train) / n - mean**2) ** 0.5
    (out_dir / "mel_stats.json").write_text(json.dumps({"mel_mean": mean, "mel_std": std}) + "\n",
                                            encoding="utf-8")

    dropped: dict[str, int] = {}
    for r in results:
        if "dropped" in r:
            dropped[r["dropped"]] = dropped.get(r["dropped"], 0) + 1
    hours = {s: sum(r["duration"] for r in kept if split_of[r["id"]] == s) / 3600 for s in SPLITS}
    counts = {s: sum(1 for r in kept if split_of[r["id"]] == s) for s in SPLITS}

    lines = [f"# Data report: {raw_dir.name}", "",
             f"- Clips in metadata: {len(rows)}",
             f"- Kept: {len(kept)} ({sum(hours.values()):.2f} h); "
             + ", ".join(f"{s} {counts[s]} ({hours[s]:.2f} h)" for s in SPLITS),
             f"- Dropped: {sum(dropped.values())}"]
    lines += [f"    - {reason}: {n}" for reason, n in sorted(dropped.items())]
    lines += ["", "## Flags (kept, worth a listen)", ""]
    for name, ids in flags.items():
        shown = ", ".join(ids[:20]) + (" ..." if len(ids) > 20 else "")
        lines.append(f"- {name}: {len(ids)}" + (f" ({shown})" if ids else ""))
    lines += ["", "## Durations after trimming", "", *histogram([r["duration"] for r in kept],
                                                              unit=" s"),
              "", "## Speaking rate (characters per second, spaces excluded)", "",
              *histogram(rates), "",
              "## Symbols", "",
              f"- {len(symbols)} symbols (padding included): "
              + " ".join(repr(s) for s in symbols[1:]),
              "- Seen fewer than 10 times in training text: "
              + (", ".join(f"{c!r} x{n}" for c, n in sorted(rare.items())) or "none"),
              "- In val/test but not in training text: "
              + (", ".join(repr(c) for c in unknown) or "none"),
              "", "## Mel statistics (training set)", "",
              f"- mean {mean:.4f}, standard deviation {std:.4f}", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return {"kept": len(kept), "dropped": dropped, "counts": counts, "hours": hours,
            "symbols": len(symbols), "unknown": unknown,
            "flags": {k: len(v) for k, v in flags.items()}}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, required=True, help="folder with wavs/ and metadata.csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", nargs="*", default=["configs/base.yaml"])
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--test", type=int, default=100)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--exclude", type=Path, help="file of clip IDs to leave out, one per line")
    args = p.parse_args(argv)
    exclude = read_id_list(args.exclude) if args.exclude else frozenset()
    summary = prepare(args.raw, args.out, load_config(*args.config), args.val, args.test,
                      args.seed, args.workers, exclude)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
