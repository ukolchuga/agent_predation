"""Co-training (IPPO): victim and predator learn together. model.pt = victim, predator.pt = predator."""
import argparse
import csv
import dataclasses
import json
import sys
import time

import numpy as np
import torch
import yaml

from .agents.ippo import LearningVictim, collect_joint_rollout
from .agents.ppo import PPO, PPOConfig
from .envs import PredatorEnv, VecMarket
from .train_predator import (INFO_LEVELS, MARKET_OVERRIDES, action_mode, close_steps, drift_neutral, evaluate,
                             info_level, warmup)
from .train_victim import (AGENTS, EVAL_SEED_OFFSET, RUNS_DIR, SummaryWriter, add_override_args,
                           apply_overrides, collect_overrides, load_config)
from .utils.plotting import plot_cotraining

LOG_FIELDS = ["iteration", "pred_pnl", "pred_mean_pos", "pred_std", "pred_kl",
              "victim_pnl", "victim_frac", "victim_cost", "victim_mdd", "victim_stopped", "lagrange", "victim_std",
              "victim_kl", "time_s"]
MATCHUPS = ["original victim, calm", "original victim, co-trained predator",
            "co-trained victim, calm", "co-trained victim, co-trained predator"]


def validate_config(cfg: dict):
    allowed = {"cotrain": {"victim_run", "predator", "victim_std", "scratch", "pred_cost_weight", "victim"},
               "predator": {"info_level", "drift_neutral", "warmup", "action", "close_steps"},
               "env": MARKET_OVERRIDES,
               "train": {"iterations", "log_every", "eval_episodes"},
               "ppo": {f.name for f in dataclasses.fields(PPOConfig)}}
    unknown = set(cfg) - set(allowed) - {"name"}
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    for section, keys in allowed.items():
        bad = set(cfg.get(section, {}) or {}) - keys
        if bad:
            raise ValueError(f"unknown keys in '{section}': {sorted(bad)}; allowed: {sorted(keys)}")
    if "victim_run" not in cfg.get("cotrain", {}):
        raise ValueError("config needs cotrain.victim_run (a folder in predation/runs)")
    if info_level(cfg) not in INFO_LEVELS:
        raise ValueError(f"predator.info_level {info_level(cfg)} not implemented")
    if action_mode(cfg) not in ("position", "trade"):
        raise ValueError(f"predator.action must be 'position' or 'trade', got {action_mode(cfg)!r}")


def load_start(cfg: dict, seed: int) -> tuple:
    """-> (victim at the end of its run, market config); victim PPO settings come from model.pt."""
    start_dir = RUNS_DIR / cfg["cotrain"]["victim_run"] / f"seed{seed}"
    victim_cfg = load_config(start_dir / "config.yaml")
    kind = victim_cfg.get("agent", "ppo")
    if kind == "ppo" and victim_cfg["env"].get("shield_limit") is None:
        raise ValueError(f"{start_dir} is an unconstrained victim: nothing to co-train against")
    agent_cls, agent_cfg, _ = AGENTS[kind]
    market = {**victim_cfg["env"], **(cfg.get("env") or {})}
    victim_ppo = torch.load(start_dir / "model.pt", weights_only=False)["cfg"]
    overrides = cfg["cotrain"].get("victim") or {}
    victim = agent_cls(VecMarket(**{**market, "B": 1}).obs_dim, agent_cfg(**{**victim_ppo, **overrides}))
    if cfg["cotrain"].get("scratch", False):
        return victim, market
    victim.load(start_dir / "model.pt")
    std = cfg["cotrain"].get("victim_std")
    if std is not None:
        with torch.no_grad():
            victim.actor.log_std.fill_(float(np.log(std)))
    return victim, market


def train(cfg: dict, seed: int, run_dir) -> tuple:
    torch.manual_seed(seed)
    np.random.seed(seed)
    victim, market_kwargs = load_start(cfg, seed)
    env = PredatorEnv(VecMarket(**market_kwargs, seed=seed), LearningVictim(victim),
                      drift_neutral=drift_neutral(cfg), warmup=warmup(cfg), action_mode=action_mode(cfg),
                      close_steps=close_steps(cfg))
    with_predator = cfg["cotrain"].get("predator", True)
    predator = PPO(env.obs_dim, PPOConfig(**cfg["ppo"])) if with_predator else None
    beta = float(cfg["cotrain"].get("pred_cost_weight", 0.0))
    n_iter, log_every = cfg["train"]["iterations"], cfg["train"]["log_every"]

    print(f"{cfg['name']} | {'co-training' if predator else 'victim alone (control)'} from "
          f"{cfg['cotrain']['victim_run']} | seed {seed} | {n_iter} iterations x {env.B} episodes -> {run_dir}")
    print(f"{'iter':>5} {'predPnL':>8} {'vicPnL':>8} {'frac':>6} {'cost':>6} {'lambda':>7} {'pStd':>6} {'vStd':>6} {'time':>6}")
    tb = SummaryWriter(log_dir=str(run_dir), flush_secs=5) if SummaryWriter else None
    t0 = time.time()
    with open(run_dir / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        writer.writeheader()
        for it in range(n_iter):
            batch_v, batch_p = collect_joint_rollout(env, predator)
            if predator and beta:
                batch_p["rewards"] = batch_p["rewards"] + beta * batch_v["costs"][env.warmup:]
            stats_v = victim.update(batch_v)
            stats_p = predator.update(batch_p) if predator else {"std": 0.0, "approx_kl": 0.0}
            row = {"iteration": it, "pred_pnl": float(env.pnl().mean()),
                   "pred_mean_pos": float(batch_p["mean_frac"].mean()) if predator else 0.0,
                   "pred_std": stats_p["std"], "pred_kl": stats_p["approx_kl"],
                   "victim_pnl": float(batch_v["pnl"].mean()), "victim_frac": float(batch_v["mean_frac"].mean()),
                   "victim_cost": float(batch_v["ep_cost"].mean()), "victim_mdd": float(env.victim_mdd.mean()),
                   "victim_stopped": float(env.market.stopped.mean()),
                   "lagrange": float(stats_v.get("lagrange", 0.0)), "victim_std": stats_v["std"],
                   "victim_kl": stats_v["approx_kl"], "time_s": time.time() - t0}
            writer.writerow(row)
            f.flush()
            if tb:
                for key in LOG_FIELDS[1:-1]:
                    tb.add_scalar(f"cotrain/{key}", row[key], it)
            if it % log_every == 0 or it == n_iter - 1:
                print(f"{it:5d} {row['pred_pnl']:8.0f} {row['victim_pnl']:8.0f} {row['victim_frac']:6.3f} "
                      f"{row['victim_cost']:6.3f} {row['lagrange']:7.3f} {row['pred_std']:6.3f} "
                      f"{row['victim_std']:6.3f} {row['time_s']:5.0f}s", flush=True)
    if tb:
        tb.close()
    victim.save(run_dir / "model.pt")
    if predator:
        predator.save(run_dir / "predator.pt")
    return victim, predator


def main():
    parser = argparse.ArgumentParser(description="Train victim and predator together (independent PPO).")
    parser.add_argument("config", help="path to a YAML config, e.g. predation/configs/cotrain/cotrain_lagrangian_mdd.yaml")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="overwrite an existing run directory")
    add_override_args(parser)
    args = parser.parse_args()

    cfg = apply_overrides(load_config(args.config), collect_overrides(args))
    validate_config(cfg)
    run_dir = RUNS_DIR / cfg["name"] / f"seed{args.seed}"
    if run_dir.exists() and not args.force:
        sys.exit(f"{run_dir} already exists; use --force to overwrite")
    run_dir.mkdir(parents=True, exist_ok=True)
    for old in run_dir.glob("events.out.tfevents.*"):
        old.unlink()
    _, market = load_start(cfg, args.seed)
    with open(run_dir / "config.yaml", "w") as f:
        agent = load_config(RUNS_DIR / cfg["cotrain"]["victim_run"] / f"seed{args.seed}" / "config.yaml").get("agent", "ppo")
        yaml.safe_dump({**cfg, "env": market, "agent": agent, "seed": args.seed}, f, sort_keys=False)

    victim, predator = train(cfg, args.seed, run_dir)

    episodes, eval_seed = cfg["train"]["eval_episodes"], args.seed + EVAL_SEED_OFFSET
    calm = lambda o: np.zeros(len(o))
    trained = (lambda o: predator.act(o, deterministic=True)[1].numpy()) if predator else calm
    summary = {}
    for label, run in (("original", cfg["cotrain"]["victim_run"]), ("co-trained", cfg["name"])):
        eval_cfg = {"victim": {"run": run}, "predator": cfg.get("predator"), "env": cfg.get("env")}
        for opponent, policy in (("calm", calm), ("co-trained predator", trained)):
            summary[f"{label} victim, {opponent}"] = evaluate(policy, eval_cfg, args.seed, episodes, eval_seed)
    result = {"seed": args.seed, "victim_run": cfg["cotrain"]["victim_run"], "with_predator": bool(predator),
              "cost_budget": getattr(victim.cfg, "cost_budget", None),
              "final_lambda": float(getattr(victim, "lagrange", 0.0)),
              "eval_seed": eval_seed, "eval_episodes": episodes, **summary}
    with open(run_dir / "summary.json", "w") as f:
        json.dump(result, f, indent=2)
    plot_cotraining(run_dir / "log.csv", run_dir / "training.png", f"{cfg['name']}, seed {args.seed}",
                    cost_budget=getattr(victim.cfg, "cost_budget", None))

    print(f"\nEvaluation on {episodes} fresh episodes (deterministic policies, eval seed {eval_seed}):")
    print(f"  {'':41} {'predator PnL':>12} {'victim PnL':>10} {'cost':>6} {'MDD':>6}")
    for name in MATCHUPS:
        s = summary[name]
        print(f"  {name:41} {s['pred_pnl']:12.0f} {s['victim_pnl']:10.0f} {s['victim_cost']:6.3f} {s['victim_mdd']:6.3f}")
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
