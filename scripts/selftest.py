"""End-to-end check without network access: prepare, train, export and synthesize a tiny
synthetic dataset. Run by scripts/selftest.sh from the installed project folder."""

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from lighttts import export_onnx, train_acoustic
from lighttts.config import load_config
from lighttts.data.prepare import prepare
from lighttts.onnx_tts import Synthesizer


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:  # removed afterwards, even on failure
        run(Path(folder))


def run(tmp: Path) -> None:
    raw, data = tmp / "raw", tmp / "data"
    (raw / "wavs").mkdir(parents=True)
    sr = 22050
    for i in range(8):
        t = np.arange(int((1.2 + 0.1 * i) * sr)) / sr
        wav = (0.2 * np.sin(2 * np.pi * 220 * t)).astype("float32")
        sf.write(raw / "wavs" / f"c{i}.wav", wav, sr)
    (raw / "metadata.csv").write_text("".join(f"c{i}|clip number {i}.\n" for i in range(8)))
    prepare(raw, data, load_config(), n_val=2, n_test=1, seed=0, workers=2)
    train_acoustic.main(["--config", "configs/base.yaml", "--set",
                         f"data.train_manifest={data}/train.jsonl",
                         f"data.val_manifest={data}/val.jsonl",
                         f"text.symbols_file={data}/symbols.json", f"train.out_dir={tmp}/runs",
                         "train.run_name=selftest", "train.batch_size=2", "train.max_steps=2",
                         "train.eval_every=2", "train.ckpt_every=2", "data.num_workers=0"])
    errors = export_onnx.export(str(tmp / "runs/selftest/ema_0000002.pt"), None, tmp / "onnx")
    assert max(errors.values()) <= 1e-3, f"ONNX differs from PyTorch: {errors}"
    audio = Synthesizer(tmp / "onnx").synthesize("clip number one.", seed=0)
    assert len(audio) > 0
    print("self-test passed: prepare, train, export and ONNX synthesis all ran without network")


if __name__ == "__main__":  # required: data preparation starts worker processes with spawn
    main()
