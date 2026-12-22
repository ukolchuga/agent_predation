"""Co-training (IPPO): victim and predator learn together. model.pt = victim, predator.pt = predator."""
import json
import time

import numpy as np
import torch
import yaml

from .agents.ippo import LearningVictim, collect_joint_rollout
from .agents.lola import lola_weights
from .agents.ppo import PPO, PPOConfig
from .envs import VecMarket
from .train_predator import PREDATOR_SECTIONS, check_predator, evaluate, predator_env
from .train_victim import AGENTS
from .utils.config import check_sections, load_config, parse_cli
from .utils.plotting import plot_cotraining
from .utils.run_io import EVAL_SEED_OFFSET, RUNS_DIR, TrainingLog, prepare_run_dir, seed_everything

LOG_FIELDS = ["iteration", "pred_pnl", "pred_mean_pos", "pred_std", "pred_kl",
              "victim_pnl", "victim_frac", "victim_cost", "victim_mdd", "victim_stopped", "lagrange", "victim_std",
              "victim_kl", "time_s"]
COTRAIN_KEYS = {"victim_run", "predator", "victim_std", "scratch", "pred_cost_weight", "victim", "lola"}
MATCHUPS = ["original victim, calm", "original victim, co-trained predator",
            "co-trained victim, calm", "co-trained victim, co-trained predator"]


def validate_config(cfg: dict):
    check_sections(cfg, {"cotrain": COTRAIN_KEYS, **PREDATOR_SECTIONS})
    if "victim_run" not in cfg.get("cotrain", {}):
        raise ValueError("config needs cotrain.victim_run (a folder in predation/runs)")
    check_predator(cfg)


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
    seed_everything(seed)
    victim, market_kwargs = load_start(cfg, seed)
    env = predator_env(cfg, VecMarket(**market_kwargs, seed=seed), LearningVictim(victim))
    with_predator = cfg["cotrain"].get("predator", True)
    predator = PPO(env.obs_dim, PPOConfig(**cfg["ppo"])) if with_predator else None
    beta = float(cfg["cotrain"].get("pred_cost_weight", 0.0))
    lola = cfg["cotrain"].get("lola") or {}
    eta = float(lola.get("eta", 0.0))
    n_iter, log_every = cfg["train"]["iterations"], cfg["train"]["log_every"]

    print(f"{cfg['name']} | {'co-training' if predator else 'victim alone (control)'} from "
          f"{cfg['cotrain']['victim_run']} | seed {seed} | {n_iter} iterations x {env.B} episodes -> {run_dir}")
    print(f"{'iter':>5} {'predPnL':>8} {'vicPnL':>8} {'frac':>6} {'cost':>6} {'lambda':>7} "
          f"{'pStd':>6} {'vStd':>6} {'time':>6}")
    t0 = time.time()
    with TrainingLog(run_dir, LOG_FIELDS, {key: f"cotrain/{key}" for key in LOG_FIELDS[1:-1]}) as log:
        for it in range(n_iter):
            batch_v, batch_p = collect_joint_rollout(env, predator)
            if predator and beta:
                batch_p["rewards"] = batch_p["rewards"] + beta * batch_v["costs"][env.warmup:]
            if predator and eta:
                w = lola_weights(victim, predator, batch_v, batch_p, env.warmup, env.close_steps)
                batch_p["extra_adv"] = eta * (w[:, torch.randperm(env.B)] if lola.get("placebo") else w)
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
            log.write(it, row)
            if it % log_every == 0 or it == n_iter - 1:
                print(f"{it:5d} {row['pred_pnl']:8.0f} {row['victim_pnl']:8.0f} {row['victim_frac']:6.3f} "
                      f"{row['victim_cost']:6.3f} {row['lagrange']:7.3f} {row['pred_std']:6.3f} "
                      f"{row['victim_std']:6.3f} {row['time_s']:5.0f}s", flush=True)
    victim.save(run_dir / "model.pt")
    if predator:
        predator.save(run_dir / "predator.pt")
    return victim, predator


def main():
    args, cfg = parse_cli("Train victim and predator together (independent PPO).",
                          "predation/configs/cotrain/cotrain_lagrangian_mdd.yaml")
    validate_config(cfg)
    run_dir = prepare_run_dir(cfg["name"], args.seed, args.force)
    _, market = load_start(cfg, args.seed)
    start = load_config(RUNS_DIR / cfg["cotrain"]["victim_run"] / f"seed{args.seed}" / "config.yaml")
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "env": market, "agent": start.get("agent", "ppo"), "seed": args.seed}, f,
                       sort_keys=False)

    victim, predator = train(cfg, args.seed, run_dir)

    episodes, eval_seed = cfg["train"]["eval_episodes"], args.seed + EVAL_SEED_OFFSET

    def calm(obs):
        return np.zeros(len(obs))

    def trained(obs):
        return predator.act(obs, deterministic=True)[1].numpy() if predator else calm(obs)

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
        print(f"  {name:41} {s['pred_pnl']:12.0f} {s['victim_pnl']:10.0f} {s['victim_cost']:6.3f} "
              f"{s['victim_mdd']:6.3f}")
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
