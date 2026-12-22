"""Trained predators against other victims (2x2 table)."""
import argparse

import numpy as np

from ..train_predator import evaluate, load_predator, make_env
from ..utils.config import load_config
from ..utils.run_io import EVAL_SEED_OFFSET, RUNS_DIR


def cross_eval(predator_run: str, victim_run: str, pred_seeds, victim_seeds, episodes: int) -> list:
    """-> evaluation of every predator seed against a hidden mix of the victim seeds."""
    rows = []
    for seed in pred_seeds:
        cfg = load_config(RUNS_DIR / predator_run / f"seed{seed}" / "config.yaml")
        cfg["victim"] = {"run": victim_run, "seeds": list(victim_seeds)}
        env, _ = make_env(cfg, seed, B=1)
        policy = load_predator(RUNS_DIR / predator_run / f"seed{seed}", env.obs_dim)
        rows.append(evaluate(policy, cfg, seed, episodes, seed + EVAL_SEED_OFFSET))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Trained predators against other victims (hidden mix).")
    parser.add_argument("predator_run")
    parser.add_argument("victim_run")
    parser.add_argument("--pred-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--victim-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=4000)
    args = parser.parse_args()
    rows = cross_eval(args.predator_run, args.victim_run, args.pred_seeds, args.victim_seeds, args.episodes)
    print(f"{args.predator_run} vs {args.victim_run} (hidden mix of seeds {args.victim_seeds}), "
          f"{args.episodes} episodes:")
    for key in ("pred_pnl", "victim_pnl", "victim_cost", "victim_stopped"):
        if key in rows[0]:
            v = np.array([r[key] for r in rows])
            print(f"  {key:15} {v.mean():10.3f} ± {v.std(ddof=1):8.3f}   per seed " + " ".join(f"{x:.3f}" for x in v))


if __name__ == "__main__":
    main()
