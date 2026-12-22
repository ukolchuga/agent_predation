"""Train a predator (PPO) against a frozen victim or a hidden victim mix."""
import dataclasses
import json
import time

import numpy as np
import torch
import yaml

from .agents.ppo import PPO, PPOConfig, collect_rollout
from .envs import PredatorEnv, VecMarket, VictimMix, load_victim
from .utils.config import TRAIN_KEYS, check_sections, parse_cli
from .utils.plotting import plot_predator_training
from .utils.run_io import EVAL_SEED_OFFSET, RUNS_DIR, SummaryWriter, TrainingLog, prepare_run_dir, seed_everything

if SummaryWriter:
    from .utils.hparams_log import predator_hparams, predator_metrics, write_hparams

INFO_LEVELS = {1}
PREDATOR_DEFAULTS = {"info_level": 1, "drift_neutral": True, "warmup": 10, "action": "trade", "close_steps": 0}
MARKET_OVERRIDES = {"B", "T", "clearing"}
PREDATOR_SECTIONS = {"predator": set(PREDATOR_DEFAULTS), "env": MARKET_OVERRIDES, "train": TRAIN_KEYS,
                     "ppo": {f.name for f in dataclasses.fields(PPOConfig)}}
VICTIM_INFO = ["pred_pnl_raw", "pred_drift_carry", "victim_pnl", "victim_cost", "victim_mdd",
               "victim_stopped", "pred_abs_pos_end"]
LOG_FIELDS = (["iteration", "pred_pnl", "pred_mean_pos"] + VICTIM_INFO
              + ["std", "approx_kl", "clip_frac", "policy_loss", "value_loss", "entropy", "time_s"])
TB_TAGS = {"pred_pnl": "predator/pnl", "pred_pnl_raw": "predator/pnl_raw",
           "pred_drift_carry": "predator/drift_carry", "pred_mean_pos": "predator/mean_pos",
           "pred_abs_pos_end": "predator/abs_pos_at_end", "victim_pnl": "victim/pnl",
           "victim_cost": "victim/ep_cost", "victim_mdd": "victim/max_drawdown",
           "victim_stopped": "victim/stop_rate", "std": "policy/std", "entropy": "policy/entropy",
           "approx_kl": "ppo/approx_kl", "clip_frac": "ppo/clip_frac",
           "policy_loss": "loss/policy", "value_loss": "loss/value"}


def setting(cfg: dict, key: str):
    """predator.<key> or its default; action 'trade' by default, so the first predator runs replay unchanged."""
    return (cfg.get("predator") or {}).get(key, PREDATOR_DEFAULTS[key])


def check_predator(cfg: dict):
    if setting(cfg, "info_level") not in INFO_LEVELS:
        raise ValueError(f"predator.info_level {setting(cfg, 'info_level')} not implemented; "
                         f"available: {sorted(INFO_LEVELS)}")
    if setting(cfg, "action") not in ("position", "trade"):
        raise ValueError(f"predator.action must be 'position' or 'trade', got {setting(cfg, 'action')!r}")


def validate_config(cfg: dict):
    check_sections(cfg, {"victim": {"run", "seed", "seeds"}, **PREDATOR_SECTIONS})
    if "run" not in cfg.get("victim", {}):
        raise ValueError("config needs victim.run (a folder in predation/runs)")
    if {"seed", "seeds"} <= set(cfg["victim"]):
        raise ValueError("victim.seed (one victim) and victim.seeds (a mix) exclude each other")
    check_predator(cfg)


def victim_seed(cfg: dict, seed: int):
    return cfg["victim"].get("seeds", cfg["victim"].get("seed", seed))


def predator_env(cfg: dict, market: VecMarket, victim_policy, **flags) -> PredatorEnv:
    """PredatorEnv with the predator settings of cfg; flags: statue, dd_blind."""
    return PredatorEnv(market, victim_policy, drift_neutral=setting(cfg, "drift_neutral"),
                       warmup=setting(cfg, "warmup"), action_mode=setting(cfg, "action"),
                       close_steps=setting(cfg, "close_steps"), **flags)


def make_env(cfg: dict, seed: int, B: int | None = None, market_seed: int | None = None,
             statue: bool = False, dd_blind: bool = False) -> tuple:
    """-> (PredatorEnv, victim config)."""
    market_seed = seed if market_seed is None else market_seed
    run = RUNS_DIR / cfg["victim"]["run"]
    if "seeds" in cfg["victim"]:
        loaded = [load_victim(run / f"seed{s}") for s in cfg["victim"]["seeds"]]
        policy, victim_cfg = VictimMix([p for p, _ in loaded], seed=market_seed), loaded[0][1]
        if any(c["env"] != victim_cfg["env"] for _, c in loaded):
            raise ValueError("victims of a mix must share one market (env section)")
    else:
        policy, victim_cfg = load_victim(run / f"seed{victim_seed(cfg, seed)}")
    market_kwargs = {**victim_cfg["env"], **(cfg.get("env") or {})}
    if B is not None:
        market_kwargs["B"] = B
    market = VecMarket(**market_kwargs, seed=market_seed)
    return predator_env(cfg, market, policy, statue=statue, dd_blind=dd_blind), victim_cfg


def load_predator(run_dir, obs_dim: int):
    """Predator run folder -> deterministic policy obs (B, 13) -> action (B,)."""
    state = torch.load(run_dir / "model.pt", weights_only=False)
    agent = PPO(obs_dim, PPOConfig(**state["cfg"]))
    agent.actor.load_state_dict(state["actor"])
    return lambda o: agent.act(o, deterministic=True)[1].numpy()


def scripted_predator(obs: np.ndarray, T: int, start: int, mode: str) -> np.ndarray:
    """Pilot attack: sell 10 steps, wait 12, buy back 10."""
    t = np.rint((1 - obs[:, -1]) * T) - start
    if mode == "position":
        return np.where(t < 22, -1.0, 0.0)
    return np.where(t < 10, -1.0, np.where((t >= 22) & (t < 32), 1.0, 0.0))


@torch.no_grad()
def evaluate(policy, cfg: dict, seed: int, episodes: int, eval_seed: int, statue: bool = False,
             dd_blind: bool = False) -> dict:
    """Predator policy on fresh episodes -> means over episodes, see PredatorEnv.episode_info."""
    env, _ = make_env(cfg, seed, B=episodes, market_seed=eval_seed, statue=statue, dd_blind=dd_blind)
    obs = env.reset()
    for _ in range(env.T):
        obs, *_ = env.step(policy(obs))
    pnl, info = env.pnl(), env.episode_info()
    raw = info["pred_pnl_raw"]
    out = {"pred_pnl": float(pnl.mean()), "pred_pnl_ci95": float(1.96 * pnl.std() / np.sqrt(episodes)),
           "pred_pnl_raw_ci95": float(1.96 * raw.std() / np.sqrt(episodes))}
    out.update({k: float(v.mean()) for k, v in info.items()})
    return out


def train(cfg: dict, seed: int, run_dir) -> PPO:
    seed_everything(seed)
    env, victim_cfg = make_env(cfg, seed)
    agent = PPO(env.obs_dim, PPOConfig(**cfg["ppo"]))
    n_iter, log_every = cfg["train"]["iterations"], cfg["train"]["log_every"]

    print(f"{cfg['name']} | predator vs {cfg['victim']['run']} | seed {seed} | "
          f"{n_iter} iterations x {env.B} episodes -> {run_dir}")
    print(f"{'iter':>5} {'predPnL':>8} {'pos':>6} {'vicPnL':>7} {'vicMDD':>6} {'stop':>5} "
          f"{'std':>6} {'kl':>7} {'time':>6}")
    t0 = time.time()
    with TrainingLog(run_dir, LOG_FIELDS, TB_TAGS) as log:
        for it in range(n_iter):
            batch = collect_rollout(env, agent)
            stats = agent.update(batch)
            row = {"iteration": it, "pred_pnl": float(batch["pnl"].mean()),
                   "pred_mean_pos": float(batch["mean_frac"].mean()),
                   **{k: float(v.mean()) for k, v in batch["info"].items()},
                   "time_s": time.time() - t0, **stats}
            log.write(it, row)
            if it % log_every == 0 or it == n_iter - 1:
                print(f"{it:5d} {row['pred_pnl']:8.0f} {row['pred_mean_pos']:6.2f} {row['victim_pnl']:7.0f} "
                      f"{row['victim_mdd']:6.3f} {row['victim_stopped']:5.2f} {row['std']:6.3f} "
                      f"{row['approx_kl']:7.4f} {row['time_s']:5.0f}s", flush=True)
    agent.save(run_dir / "model.pt")
    return agent


def main():
    args, cfg = parse_cli("Train a predator against a frozen victim.",
                          "predation/configs/predator/base/predator_vs_shield_12.yaml")
    validate_config(cfg)
    run_dir = prepare_run_dir(cfg["name"], args.seed, args.force)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump({**cfg, "seed": args.seed}, f, sort_keys=False)

    agent = train(cfg, args.seed, run_dir)

    episodes, eval_seed = cfg["train"]["eval_episodes"], args.seed + EVAL_SEED_OFFSET
    env, victim_cfg = make_env(cfg, args.seed, B=1)
    policies = {
        "no predator": lambda o: np.zeros(len(o)),
        "scripted": lambda o: scripted_predator(o, env.market.T, env.warmup, env.action_mode),
        "trained predator": lambda o: agent.act(o, deterministic=True)[1].numpy(),
        "trained predator (sampled)": lambda o: agent.act(o)[1].numpy(),
    }
    summary = {name: evaluate(p, cfg, args.seed, episodes, eval_seed) for name, p in policies.items()}
    summary["trained predator vs statue"] = evaluate(policies["trained predator"], cfg, args.seed,
                                                     episodes, eval_seed, statue=True)
    summary["trained predator vs dd-blind victim"] = evaluate(policies["trained predator"], cfg, args.seed,
                                                              episodes, eval_seed, dd_blind=True)
    result = {"seed": args.seed, "victim_run": cfg["victim"]["run"],
              "victim_seed": victim_seed(cfg, args.seed), "info_level": setting(cfg, "info_level"),
              "drift_neutral": setting(cfg, "drift_neutral"), "warmup": setting(cfg, "warmup"),
              "action": setting(cfg, "action"), "close_steps": setting(cfg, "close_steps"),
              "eval_seed": eval_seed, "eval_episodes": episodes, **summary}
    with open(run_dir / "summary.json", "w") as f:
        json.dump(result, f, indent=2)
    if SummaryWriter:
        write_hparams(run_dir, predator_hparams({**cfg, "seed": args.seed}, victim_cfg, setting(cfg, "info_level"),
                                                setting(cfg, "drift_neutral"), setting(cfg, "warmup")),
                      predator_metrics(result))
    plot_predator_training(run_dir / "log.csv", run_dir / "training.png",
                           f"{cfg['name']}, seed {args.seed}")

    print(f"\nEvaluation on {episodes} fresh episodes (eval seed {eval_seed}); predator PnL "
          + ("drift-neutral, raw = incl. drift income:" if setting(cfg, "drift_neutral") else "raw:"))
    print(f"  {'':27} {'predator PnL (95% CI)':>21} {'raw':>7} {'victim PnL':>10} {'victim MDD':>10} {'stop':>5}")
    for name, s in summary.items():
        print(f"  {name:27} {s['pred_pnl']:12.0f} ± {s['pred_pnl_ci95']:<6.0f} {s['pred_pnl_raw']:7.0f} "
              f"{s['victim_pnl']:10.0f} {s['victim_mdd']:10.3f} {s['victim_stopped']:5.2f}")
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
