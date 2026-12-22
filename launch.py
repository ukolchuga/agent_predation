"""Train one config for several seeds in parallel, then average over seeds."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import train_cotrain, train_predator, train_victim
from .utils.config import add_override_args, apply_overrides, collect_overrides, load_config
from .utils.run_io import RUNS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "predation/configs/victim/victim_unconstrained.yaml"
KINDS = {
    "victim": {"module": train_victim, "policies": ["trained victim", "always-max", "always-half"],
               "metrics": ["pnl_mean", "mean_frac", "ep_cost"]},
    "predator": {"module": train_predator,
                 "policies": ["no predator", "scripted", "trained predator", "trained predator (sampled)",
                              "trained predator vs statue", "trained predator vs dd-blind victim"],
                 "metrics": ["pred_pnl", "victim_pnl", "victim_mdd", "victim_stopped"]},
    "cotrain": {"module": train_cotrain, "policies": train_cotrain.MATCHUPS,
                "metrics": ["pred_pnl", "victim_pnl", "victim_cost", "victim_mdd"]},
}


def kind_of(cfg: dict) -> str:
    return "cotrain" if "cotrain" in cfg else "predator" if "victim" in cfg else "victim"


def parse_seeds(tokens: list[str]) -> list[int]:
    seeds = []
    for tok in tokens:
        lo, _, hi = tok.partition("-")
        seeds += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return sorted(set(seeds))


def resolve_config(path: str) -> Path:
    p = Path(path)
    if not p.exists() and (PROJECT_ROOT / p).exists():
        p = PROJECT_ROOT / p
    if not p.exists():
        sys.exit(f"config not found: {path}")
    return p.resolve()


def run_seed(seed: int, module: str, config: Path, overrides: list[str], force: bool, log_dir: Path):
    cmd = [sys.executable, "-m", module, str(config), "--seed", str(seed)]
    if overrides:
        cmd += ["--set", *overrides]
    if force:
        cmd.append("--force")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    t0 = time.time()
    with open(log_dir / f"seed{seed}.log", "w") as log:
        code = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    return seed, code, time.time() - t0


def summarize(run_root: Path, seeds: list[int], kind: str) -> dict:
    runs = [json.loads((run_root / f"seed{s}" / "summary.json").read_text()) for s in seeds]
    out = {"seeds": seeds}
    for policy in KINDS[kind]["policies"]:
        out[policy] = {}
        for metric in KINDS[kind]["metrics"]:
            values = np.array([r[policy][metric] for r in runs])
            out[policy][metric] = {"mean": float(values.mean()),
                                   "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0}
    return out


def main():
    parser = argparse.ArgumentParser(description="Train one config for several seeds in parallel.",
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("config", nargs="?", default=DEFAULT_CONFIG)
    parser.add_argument("--seeds", nargs="+", default=["0-4"])
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    add_override_args(parser)
    args = parser.parse_args()

    config = resolve_config(args.config)
    overrides = collect_overrides(args)
    cfg = apply_overrides(load_config(config), overrides)
    kind = kind_of(cfg)
    KINDS[kind]["module"].validate_config(cfg)
    seeds = parse_seeds(args.seeds)
    workers = args.workers or min(len(seeds), os.cpu_count() or 1)

    run_root = RUNS_DIR / cfg["name"]
    existing = [s for s in seeds if (run_root / f"seed{s}").exists()]
    if existing and not args.force:
        sys.exit(f"runs for seeds {existing} already exist in {run_root}; use --force or --name ...")
    log_dir = run_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    env, train = cfg.get("env", {}), cfg["train"]
    print(f"{cfg['name']} | seeds {seeds} | {workers} in parallel | "
          f"B={env.get('B', 'default')} T={env.get('T', 'default')} iterations={train['iterations']}")
    if overrides:
        print("overrides:", " ".join(overrides))
    print(f"logs: {log_dir}", flush=True)

    t0, failed = time.time(), []
    with ThreadPoolExecutor(workers) as pool:
        module = KINDS[kind]["module"].__name__
        jobs = [pool.submit(run_seed, s, module, config, overrides, args.force, log_dir) for s in seeds]
        for job in as_completed(jobs):
            seed, code, sec = job.result()
            status = "ok" if code == 0 else f"FAILED (exit {code}), see {log_dir / f'seed{seed}.log'}"
            print(f"  seed {seed} done in {sec:5.0f}s  {status}", flush=True)
            if code != 0:
                failed.append(seed)
    print(f"all done in {time.time() - t0:.0f}s")

    done = [s for s in seeds if s not in failed]
    if done:
        summary = summarize(run_root, done, kind)
        (run_root / "summary_over_seeds.json").write_text(json.dumps(summary, indent=2))
        print(f"\nEvaluation, mean ± std over {len(done)} seeds:")
        metrics = KINDS[kind]["metrics"]
        print(f"  {'':27}" + "".join(f"{m:>20}" for m in metrics))
        for policy in KINDS[kind]["policies"]:
            cells = []
            for metric in metrics:
                m = summary[policy][metric]
                digits = 0 if abs(m["mean"]) >= 10 else 3
                cells.append(f"{m['mean']:12.{digits}f} ± {m['std']:<5.{digits}f}")
            print(f"  {policy:27}" + "".join(f"{c:>20}" for c in cells))
        print(f"\nSaved to {run_root}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
