"""Trained predators against other victims (2x2 table)."""
import argparse

import numpy as np

from ..agents.ppo import PPO, PPOConfig
from ..train_predator import evaluate, make_env
from ..train_victim import EVAL_SEED_OFFSET, RUNS_DIR, load_config


def cross_eval(predator_run: str, victim_run: str, pred_seeds, victim_seeds, episodes: int) -> list:
    rows = []
    for seed in pred_seeds:
        cfg = load_config(RUNS_DIR / predator_run / f"seed{seed}" / "config.yaml")
        cfg["victim"] = {"run": victim_run, "seeds": list(victim_seeds)}
        env, _ = make_env(cfg, seed, B=1)
        agent = PPO(env.obs_dim, PPOConfig(**cfg["ppo"]))
        agent.load(RUNS_DIR / predator_run / f"seed{seed}" / "model.pt")
        policy = lambda o: agent.act(o, deterministic=True)[1].numpy()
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
    print(f"{args.predator_run} vs {args.victim_run} (hidden mix of seeds {args.victim_seeds}), {args.episodes} episodes:")
    for key in ("pred_pnl", "victim_pnl", "victim_cost", "victim_stopped"):
        if key in rows[0]:
            v = np.array([r[key] for r in rows])
            print(f"  {key:15} {v.mean():10.3f} ± {v.std(ddof=1):8.3f}   per seed " + " ".join(f"{x:.3f}" for x in v))


if __name__ == "__main__":
    main()
