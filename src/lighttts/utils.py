"""Small helpers shared by training, evaluation and export."""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path

import numpy as np

from lighttts.config import Config, save_config


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def single_thread_worker(_worker_id: int) -> None:
    """DataLoader worker_init_fn: one torch thread per worker, so workers don't fight
    the training process for cores."""
    import torch

    torch.set_num_threads(1)


def get_logger(name: str = "lighttts", log_file: str | Path | None = None) -> logging.Logger:
    """Console logger, plus a file handler when log_file is given."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(fmt)
        logger.addHandler(console)
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_file)
        handler.setFormatter(logger.handlers[0].formatter)
        logger.addHandler(handler)
    return logger


def prepare_run_dir(cfg: Config) -> Path:
    """Create runs/<run_name>/ and store the merged config there."""
    run_dir = Path(cfg.train.out_dir) / cfg.train.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    return run_dir


class MetricWriter:
    """TensorBoard scalars plus a console line every `log_every` steps."""

    def __init__(self, run_dir: str | Path, log_every: int = 100):
        from torch.utils.tensorboard import SummaryWriter

        self.writer = SummaryWriter(log_dir=str(Path(run_dir) / "tb"))
        self.log_every = log_every
        self.logger = get_logger(log_file=Path(run_dir) / "train.log")
        self._file_handler = self.logger.handlers[-1]  # the one just added for this run

    def log(self, step: int, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            self.writer.add_scalar(key, value, step)
        if step % self.log_every == 0:
            line = " ".join(f"{k}={v:.4g}" for k, v in metrics.items())
            self.logger.info("step %d %s", step, line)

    def close(self) -> None:
        self.writer.close()
        self.logger.removeHandler(self._file_handler)  # so a later run logs only to its own file
        self._file_handler.close()
