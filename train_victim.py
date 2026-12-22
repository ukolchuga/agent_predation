"""Train one victim alone (PPO or PPO-Lagrangian)."""
import dataclasses
import json
import time

import numpy as np
import torch
import yaml

from .agents.ppo import PPO, PPOConfig, collect_rollout
from .agents.ppo_lagrangian import LagrangianConfig, PPOLagrangian
from .envs import VecMarket
from .utils.config import TRAIN_KEYS, check_sections, parse_cli
from .utils.plotting import plot_training
from .utils.run_io import EVAL_SEED_OFFSET, SummaryWriter, TrainingLog, prepare_run_dir, seed_everything

if SummaryWriter:
    from .utils.hparams_log import victim_hparams, victim_metrics, write_hparams

LOG_FIELDS = ["iteration", "pnl_mean", "mean_frac", "ep_cost", "std", "approx_kl", "clip_frac",
              "policy_loss", "value_loss", "entropy", "time_s"]

TB_TAGS = {"pnl_mean": "victim/pnl", "mean_frac": "victim/mean_frac", "ep_cost": "victim/ep_cost",
           "std": "policy/std", "entropy": "policy/entropy", "approx_kl": "ppo/approx_kl",
           "clip_frac": "ppo/clip_frac", "policy_loss": "loss/policy", "value_loss": "loss/value",
           "lagrange": "constraint/lambda", "cost_value_loss": "loss/cost_value"}

AGENTS = {
    "ppo": (PPO, PPOConfig, []),
    "lagrangian": (PPOLagrangian, LagrangianConfig, ["lagrange", "cost_value_loss"]),
}


def validate_config(cfg: dict):
    kind = cfg.get("agent", "ppo")
    if kind not in AGENTS:
        raise ValueError(f"unknown agent {kind!r}; choose one of {sorted(AGENTS)}")
    check_sections(cfg, {
        "env": {f.name for f in dataclasses.fields(VecMarket)} - {"seed"},
        "ppo": {f.name for f in dataclasses.fields(AGENTS[kind][1])},
        "train": TRAIN_KEYS,
    }, top={"name", "agent"})


@torch.no_grad()
def evaluate(policy, env_kwargs: dict, episodes: int, seed: int) -> dict:
    """policy: obs (B, d) -> action (B,), played on fresh episodes without a predator."""
    env = VecMarket(**{**env_kwargs, "B": episodes, "seed": seed})
    obs, cost, frac = env.reset(), np.zeros(episodes), []
    for _ in range(env.T):
        obs, _, c, _, _ = env.step(policy(obs))
        cost += c
        frac.append(env.frac())
    pnl = env.pnl()
    return {"pnl_mean": float(pnl.mean()), "pnl_ci95": float(1.96 * pnl.std() / np.sqrt(episodes)),
            "mean_frac": float(np.mean(frac)), "ep_cost": float(cost.mean())}


def train(cfg: dict, seed: int, run_dir) -> PPO:
    seed_everything(seed)
    env = VecMarket(**cfg["env"], seed=seed)
    kind = cfg.get("agent", "ppo")
    agent_cls, agent_cfg, extra_fields = AGENTS[kind]
    agent = agent_cls(env.obs_dim, agent_cfg(**cfg["ppo"]))
    n_iter, log_every = cfg["train"]["iterations"], cfg["train"]["log_every"]
    show_lambda = "lagrange" in extra_fields

    print(f"{cfg['name']} | {kind} | seed {seed} | {n_iter} iterations x {env.B} episodes -> {run_dir}")
    print(f"{'iter':>5} {'PnL':>8} {'frac':>6} {'cost':>6} {'std':>6} {'kl':>7} {'clip':>6} "
          + (f"{'lambda':>7} " if show_lambda else "") + f"{'time':>6}")
    t0 = time.time()
    with TrainingLog(run_dir, LOG_FIELDS + extra_fields, TB_TAGS) as log:
        for it in range(n_iter):
            batch = collect_rollout(env, agent)
            stats = agent.update(batch)
            row = {"iteration": it, "pnl_mean": float(batch["pnl"].mean()),
                   "mean_frac": float(batch["mean_frac"].mean()),
                   "ep_cost": float(batch["ep_cost"].mean()), "time_s": time.time() - t0, **stats}
            log.write(it, row)
            if it % log_every == 0 or it == n_iter - 1:
                print(f"{it:5d} {row['pnl_mean']:8.0f} {row['mean_frac']:6.3f} {row['ep_cost']:6.3f} "
                      f"{row['std']:6.3f} {row['approx_kl']:7.4f} {row['clip_frac']:6.3f} "
                      + (f"{row['lagrange']:7.3f} " if show_lambda else "")
                      + f"{row['time_s']:5.0f}s", flush=True)
    agent.save(run_dir / "model.pt")
    return agent


def main():
    args, cfg = parse_cli("Train a victim alone with PPO.", "predation/configs/victim/victim_unconstrained.yaml")
    validate_config(cfg)
    run_dir = prepare_run_dir(cfg["name"], args.seed, args.force)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "seed": args.seed}, f, sort_keys=False)

    agent = train(cfg, args.seed, run_dir)

    episodes, eval_seed = cfg["train"]["eval_episodes"], args.seed + EVAL_SEED_OFFSET
    policies = {
        "trained victim": lambda o: agent.act(o, deterministic=True)[1].numpy(),
        "always-max": lambda o: np.ones(len(o)),
        "always-half": lambda o: np.zeros(len(o)),
    }
    summary = {name: evaluate(p, cfg["env"], episodes, eval_seed) for name, p in policies.items()}
    budget = getattr(agent.cfg, "cost_budget", None)
    extra = {"cost_budget": budget, "final_lambda": float(agent.lagrange)} if budget is not None else {}
    result = {"seed": args.seed, "eval_seed": eval_seed, "eval_episodes": episodes, **extra, **summary}
    with open(run_dir / "summary.json", "w") as f:
        json.dump(result, f, indent=2)
    if SummaryWriter:
        write_hparams(run_dir, victim_hparams({**cfg, "seed": args.seed}, AGENTS[cfg.get("agent", "ppo")][1]),
                      victim_metrics(result))
    plot_training(run_dir / "log.csv", run_dir / "training.png", f"{cfg['name']}, seed {args.seed}",
                  cost_budget=budget)

    print(f"\nEvaluation on {episodes} fresh episodes (deterministic policy, eval seed {eval_seed}):")
    print(f"  {'':16} {'PnL (95% CI)':>16} {'frac':>7} {'cost':>6}")
    for name, s in summary.items():
        print(f"  {name:16} {s['pnl_mean']:8.0f} ± {s['pnl_ci95']:<5.0f} {s['mean_frac']:7.3f} {s['ep_cost']:6.3f}")
    if budget is not None:
        print(f"  cost budget {budget}, final lambda {agent.lagrange:.3f}")
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
