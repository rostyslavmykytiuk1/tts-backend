from pathlib import Path

import pytest
from omegaconf.errors import ConfigKeyError

from lighttts.config import Config, ConfigError, load_config, save_config

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs" / "base.yaml"
LJSPEECH = ROOT / "configs" / "ljspeech.yaml"


def test_defaults_match_base_yaml():
    assert load_config() == load_config(BASE)


def test_vocos_feature_settings():
    a = load_config(BASE).audio
    assert (a.sample_rate, a.n_fft, a.hop_length, a.n_mels) == (24000, 1024, 256, 100)


def test_experiment_file_overrides_base():
    cfg = load_config(BASE, LJSPEECH)
    assert cfg.train.run_name == "ljspeech_char"
    assert cfg.train.max_steps == 150_000
    assert cfg.train.batch_size == 32  # untouched base value


def test_dotlist_overrides_win():
    cfg = load_config(BASE, LJSPEECH, overrides=["train.batch_size=16", "model.flow.n_steps=10"])
    assert cfg.train.batch_size == 16
    assert cfg.model.flow.n_steps == 10


@pytest.mark.parametrize(
    "override",
    [
        "audio.win_length=2048",
        "audio.hop_length=0",
        "audio.f_max=20000",
        "text.unicode_form=XYZ",
        "vocoder.init=maybe",
        "train.precision=int4",
        "model.encoder.n_heads=5",
        "data.min_duration=20",
    ],
)
def test_invalid_settings_are_rejected(override):
    with pytest.raises(ConfigError):
        load_config(BASE, overrides=[override])


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigKeyError):
        load_config(BASE, overrides=["train.batchsize=16"])


def test_save_and_reload_round_trip(tmp_path):
    cfg = load_config(BASE, LJSPEECH, overrides=["train.seed=7"])
    save_config(cfg, tmp_path / "config.yaml")
    again = load_config(tmp_path / "config.yaml")
    assert isinstance(again, Config)
    assert again == cfg
