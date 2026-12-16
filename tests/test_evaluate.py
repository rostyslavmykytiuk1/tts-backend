import json
from pathlib import Path

import pytest
import soundfile as sf

from lighttts import evaluate
from lighttts.checkpoint import save_inference_checkpoint
from lighttts.config import load_config
from lighttts.models.acoustic import AcousticModel
from lighttts.text import load_symbols

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ljspeech"
WHISPER = ROOT / "models" / "faster-whisper-small"


def test_word_error_rate_ignores_case_and_punctuation():
    assert evaluate.word_error_rate("Hello, big world.", "hello big world") == 0.0
    assert evaluate.word_error_rate("one two three four", "one too three") == pytest.approx(0.5)


@pytest.mark.skipif(not (WHISPER.exists() and (DATA / "test.jsonl").exists()
                         and (ROOT / "models" / "vocos-mel-24khz").exists()),
                    reason="needs LJSpeech, Vocos and the small Whisper model")
def test_evaluate_runs_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = load_config()
    symbols = load_symbols(DATA / "symbols.json")
    stats = json.loads((DATA / "mel_stats.json").read_text())
    model = AcousticModel(len(symbols), cfg, stats["mel_mean"], stats["mel_std"])
    save_inference_checkpoint(tmp_path / "untrained.pt", model, cfg, symbols, step=0)
    rows = [json.loads(r) for r in (DATA / "test.jsonl").read_text().splitlines()[:2]]
    manifest = tmp_path / "two.jsonl"  # absolute audio paths, so the copy can live elsewhere
    manifest.write_text("".join(json.dumps({**r, "audio": str(DATA / r["audio"])}) + "\n"
                                for r in rows))
    (tmp_path / "s.txt").write_text("Hello there.\nGood morning.\n")
    evaluate.main(["--checkpoint", str(tmp_path / "untrained.pt"), "--manifest", str(manifest),
                   "--sentences", str(tmp_path / "s.txt"), "--whisper", str(WHISPER),
                   "--language", "en", "--out", str(tmp_path / "eval")])
    results = json.loads((tmp_path / "eval" / "results.json").read_text())
    assert results["manifest"]["summary"]["real"]["wer"] < 0.5  # real speech is understood
    assert len(results["sentences"][str(tmp_path / "s.txt")]["items"]) == 2
    assert sf.info(tmp_path / "eval" / "synth" / f"{rows[0]['id']}.wav").samplerate == 24000
