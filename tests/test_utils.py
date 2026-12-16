import numpy as np
import torch

from lighttts.config import load_config
from lighttts.utils import MetricWriter, prepare_run_dir, set_seed


def test_set_seed_makes_numpy_and_torch_repeatable():
    set_seed(3)
    a = (np.random.rand(4), torch.rand(4))
    set_seed(3)
    b = (np.random.rand(4), torch.rand(4))
    assert np.array_equal(a[0], b[0])
    assert torch.equal(a[1], b[1])


def test_run_dir_holds_config_and_metrics(tmp_path):
    cfg = load_config(overrides=[f"train.out_dir={tmp_path}", "train.run_name=smoke"])
    run_dir = prepare_run_dir(cfg)
    assert (run_dir / "config.yaml").exists()
    writer = MetricWriter(run_dir, log_every=1)
    writer.log(1, {"loss": 0.5})
    writer.close()
    assert any((run_dir / "tb").iterdir())
    assert "loss=0.5" in (run_dir / "train.log").read_text()


def test_closed_run_stops_writing_to_its_log(tmp_path):
    first = MetricWriter(tmp_path / "a", log_every=1)
    first.close()
    second = MetricWriter(tmp_path / "b", log_every=1)
    second.log(1, {"loss": 2.0})
    second.close()
    assert "loss=2" not in (tmp_path / "a" / "train.log").read_text()
    assert "loss=2" in (tmp_path / "b" / "train.log").read_text()
