"""Run folders (predation/runs or $PREDATION_RUNS): seeding, setup, log.csv + TensorBoard during training."""
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

RUNS_DIR = Path(os.environ.get("PREDATION_RUNS") or Path(__file__).resolve().parents[1] / "runs")
EVAL_SEED_OFFSET = 10_000


def seed_everything(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)


def prepare_run_dir(name: str, seed: int, force: bool) -> Path:
    """runs/<name>/seed<seed>/; exits if it exists without force, drops old TensorBoard curves."""
    run_dir = RUNS_DIR / name / f"seed{seed}"
    if run_dir.exists() and not force:
        sys.exit(f"{run_dir} already exists; use --force to overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)
    for old in run_dir.glob("events.out.tfevents.*"):
        old.unlink()
    return run_dir


class TrainingLog:
    """One row per iteration into log.csv (flushed) and TensorBoard; tags: {row key: TensorBoard tag}."""

    def __init__(self, run_dir: Path, fields: list, tags: dict):
        self.tb = SummaryWriter(log_dir=str(run_dir), flush_secs=5) if SummaryWriter else None
        self.file = open(run_dir / "log.csv", "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        self.writer.writeheader()
        self.tags = tags

    def write(self, it: int, row: dict):
        self.writer.writerow(row)
        self.file.flush()
        if self.tb:
            for key, tag in self.tags.items():
                if key in row:
                    self.tb.add_scalar(tag, row[key], it)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()
        if self.tb:
            self.tb.close()
