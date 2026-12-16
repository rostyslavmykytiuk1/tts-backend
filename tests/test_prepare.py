"""End-to-end run of the preparation script on a tiny synthetic dataset."""

import json

import numpy as np
import soundfile as sf

from lighttts.config import load_config
from lighttts.data.prepare import prepare
from lighttts.text import PAD, load_symbols


def write_clip(path, seconds, sr=22050):
    t = np.arange(int(seconds * sr)) / sr
    speech = 0.2 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
    pad = np.zeros(sr // 4)
    sf.write(path, np.concatenate([pad, speech, pad]).astype(np.float32), sr)


def test_prepare_writes_splits_symbols_stats_and_report(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    (raw / "wavs").mkdir(parents=True)
    lines = []
    words = ["one", "two", "three", "four", "five", "six"]
    for i, seconds in enumerate([2.0, 2.5, 3.0, 1.5, 2.2, 0.3]):  # the last is too short
        write_clip(raw / "wavs" / f"c{i}.wav", seconds)
        lines.append(f"c{i}|RAW {i}|Clip number {words[i]}.")
    (raw / "metadata.csv").write_text("\n".join(lines) + "\n")

    (out / "wavs").mkdir(parents=True)
    (out / "wavs" / "stale.wav").write_bytes(b"left from an earlier run")

    summary = prepare(raw, out, load_config(), n_val=1, n_test=1, seed=0, workers=2,
                      exclude=frozenset({"c4"}))

    assert summary["kept"] == 4
    assert summary["dropped"] == {"duration outside 1-15 s": 1, "excluded by list": 1}
    assert summary["counts"] == {"train": 2, "val": 1, "test": 1}
    assert sorted(f.name for f in (out / "wavs").iterdir()) == ["c0.wav", "c1.wav", "c2.wav",
                                                                "c3.wav"]

    rows = {s: [json.loads(x) for x in (out / f"{s}.jsonl").read_text().splitlines()]
            for s in ("train", "val", "test")}
    first = rows["train"][0]
    assert set(first) == {"id", "audio", "duration", "text", "speaker", "language"}
    assert first["text"].startswith("clip number ")  # last column, lowercased
    audio, sr = sf.read(out / first["audio"])
    assert sr == 24000 and audio.ndim == 1

    symbols = load_symbols(out / "symbols.json")
    assert symbols[0] == PAD and " " in symbols

    stats = json.loads((out / "mel_stats.json").read_text())
    assert np.isfinite(stats["mel_mean"]) and stats["mel_std"] > 0
    assert "Dropped: 2" in (out / "report.md").read_text()


def test_text_longer_than_the_audio_allows_is_dropped(tmp_path):
    """Alignment needs one frame per symbol; a 1.2 s clip has about 113 frames."""
    raw, out = tmp_path / "raw", tmp_path / "out"
    (raw / "wavs").mkdir(parents=True)
    lines = []
    for i in range(5):
        write_clip(raw / "wavs" / f"c{i}.wav", 1.2)
        text = "short clip." if i < 4 else "far too many words for such a short clip, " * 3
        lines.append(f"c{i}|{text}")
    (raw / "metadata.csv").write_text("\n".join(lines) + "\n")
    summary = prepare(raw, out, load_config(), n_val=1, n_test=1, seed=0, workers=2)
    assert summary["dropped"] == {"text too long for the audio": 1}
    assert summary["kept"] == 4
