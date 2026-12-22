"""Whole chain in a temporary folder: victim -> predator -> co-training -> payments, tiny runs."""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from predation.tests.helpers import run_tests

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = "predation/configs"
TINY = ["env.B=16", "train.iterations=2", "train.eval_episodes=40"]


def run(runs_dir: Path, module: str, *args):
    env = {**os.environ, "PREDATION_RUNS": str(runs_dir), "OMP_NUM_THREADS": "1"}
    done = subprocess.run([sys.executable, "-W", "ignore", "-m", f"predation.{module}", *map(str, args)], cwd=ROOT,
                          env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


def chain(runs_dir: Path):
    """The three training scripts on top of each other, then the payment split of the predator run."""
    run(runs_dir, "train_victim", f"{CONFIGS}/victim/victim_lagrangian_mdd.yaml", "--set", "name=victim", *TINY)
    run(runs_dir, "train_predator", f"{CONFIGS}/predator/uniform_clearing/predator_vs_lagrangian_mdd_mix_uc.yaml",
        "--set", "name=predator", "victim.run=victim", "victim.seeds=[0]", *TINY)
    run(runs_dir, "train_cotrain", f"{CONFIGS}/cotrain/cotrain_lagrangian_mdd.yaml",
        "--set", "name=cotrain", "cotrain.victim_run=victim", *TINY)
    run(runs_dir, "scripts.payment_decomposition", "predator", "--seeds", 0, "--episodes", 200)


def without_time(log: Path) -> list:
    with open(log, newline="") as f:
        return [{k: v for k, v in row.items() if k != "time_s"} for row in csv.DictReader(f)]


def test_chain_is_complete_and_repeatable():
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        first, second = Path(a), Path(b)
        chain(first)
        chain(second)
        for name in ("victim", "predator", "cotrain"):
            for file in ("config.yaml", "log.csv", "model.pt", "summary.json"):
                assert (first / name / "seed0" / file).exists(), (name, file)
            logs = [without_time(d / name / "seed0" / "log.csv") for d in (first, second)]
            assert logs[0] == logs[1] and len(logs[0]) == 2
            summaries = [(d / name / "seed0" / "summary.json").read_text() for d in (first, second)]
            assert summaries[0] == summaries[1]
        check_payments(json.loads((first / "predator" / "seed0" / "payments.json").read_text()))


def check_payments(payments: dict):
    """No unexplained rest; what the predator gets from the victim is what the victim pays."""
    for agents in payments.values():
        for parts in agents.values():
            assert abs(parts["residual"]) < 1e-6
    trained = payments["trained predator"]
    earned, paid = (trained[a][b] + trained[a]["shared price"]
                    for a, b in (("predator", "victim"), ("victim", "predator")))
    assert np.isclose(earned, -paid, atol=1e-6)


if __name__ == "__main__":
    run_tests(globals())
