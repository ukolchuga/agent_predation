"""TensorBoard HParams entry per run."""
import dataclasses
import inspect
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams

from ..agents.ppo import PPOConfig
from ..envs import VecMarket

VICTIM_COLUMNS = ["name", "agent", "seed", "env.spread", "env.victim_obs", "env.risk_aversion", "env.cost_mode", "env.cost_start", "env.shield_limit",
                  "env.B", "env.T", "train.iterations", "ppo.lr", "ppo.cost_budget",
                  "ppo.lambda_lr", "ppo.cost_scale"]
ENV_DEFAULTS = {k: p.default for k, p in inspect.signature(VecMarket.__init__).parameters.items()
                if p.default is not inspect.Parameter.empty}


def _text(value) -> str:
    return str(value).lower() if value is None or isinstance(value, bool) else str(value)


def _lookup(cfg: dict, column: str, defaults: dict):
    section, _, key = column.rpartition(".")
    if not section:
        return cfg.get(key)
    return (cfg.get(section) or {}).get(key, defaults.get(section, {}).get(key))


def victim_hparams(cfg: dict, ppo_config_cls) -> dict:
    defaults = {"env": ENV_DEFAULTS, "ppo": {f.name: f.default for f in dataclasses.fields(ppo_config_cls)}}
    values = {"role": "victim"}
    for col in VICTIM_COLUMNS:
        value = _lookup(cfg, col, defaults)
        values[col] = _text("ppo" if col == "agent" and value is None else value)
    return values


def victim_metrics(summary: dict) -> dict:
    victim, half = summary["trained victim"], summary["always-half"]
    return {"result/pnl": victim["pnl_mean"],
            "result/pnl_minus_always_half": victim["pnl_mean"] - half["pnl_mean"],
            "result/ep_cost": victim["ep_cost"],
            "result/mean_frac": victim["mean_frac"],
            "result/final_lambda": float(summary.get("final_lambda", 0.0))}


def predator_hparams(cfg: dict, victim_cfg: dict, info_level: int, drift_neutral: bool,
                     warmup: int) -> dict:
    pred_defaults = {"ppo": {f.name: f.default for f in dataclasses.fields(PPOConfig)}}
    victim_defaults = {"env": ENV_DEFAULTS}
    market_B = (cfg.get("env") or {}).get("B", _lookup(victim_cfg, "env.B", victim_defaults))
    return {"role": "predator", "name": cfg["name"], "seed": _text(cfg.get("seed")),
            "info_level": _text(info_level), "drift_neutral": _text(drift_neutral),
            "warmup": _text(warmup),
            "action": _text((cfg.get("predator") or {}).get("action", "trade")),
            "close_steps": _text((cfg.get("predator") or {}).get("close_steps", 0)),
            "env.B": _text(market_B),
            "env.clearing": _text((cfg.get("env") or {}).get("clearing", ENV_DEFAULTS["clearing"])),
            "train.iterations": _text(cfg["train"]["iterations"]),
            "ppo.lr": _text(_lookup(cfg, "ppo.lr", pred_defaults)),
            "ppo.ent_coef": _text(_lookup(cfg, "ppo.ent_coef", pred_defaults)),
            "victim.run": cfg["victim"]["run"],
            "victim.seeds": _text(cfg["victim"].get("seeds", cfg["victim"].get("seed", cfg.get("seed")))),
            "victim.agent": _text(victim_cfg.get("agent", "ppo")),
            "victim.shield_limit": _text(_lookup(victim_cfg, "env.shield_limit", victim_defaults)),
            "victim.cost_mode": _text(_lookup(victim_cfg, "env.cost_mode", victim_defaults)),
            "victim.spread": _text(_lookup(victim_cfg, "env.spread", victim_defaults)),
            "victim.obs": _text(_lookup(victim_cfg, "env.victim_obs", victim_defaults)),
            "victim.risk_aversion": _text(_lookup(victim_cfg, "env.risk_aversion", victim_defaults)),
            "victim.cost_budget": _text(_lookup(victim_cfg, "ppo.cost_budget", {}))}


def predator_metrics(summary: dict) -> dict:
    trained, calm = summary["trained predator"], summary["no predator"]
    return {"result/pred_pnl": trained["pred_pnl"],
            "result/pred_pnl_raw": trained["pred_pnl_raw"],
            "result/pred_pnl_sampled": summary["trained predator (sampled)"]["pred_pnl"],
            "result/pred_pnl_scripted": summary["scripted"]["pred_pnl"],
            "result/pred_pnl_vs_statue": summary.get("trained predator vs statue", {}).get("pred_pnl", float("nan")),
            "result/pred_pnl_vs_dd_blind": summary.get("trained predator vs dd-blind victim", {}).get("pred_pnl", float("nan")),
            "result/victim_pnl_loss": calm["victim_pnl"] - trained["victim_pnl"],
            "result/victim_stop_rate": trained["victim_stopped"],
            "result/victim_mdd": trained["victim_mdd"]}


def write_hparams(run_dir: Path, values: dict, metrics: dict):
    run_dir = Path(run_dir)
    for old in run_dir.glob("*.hparams"):
        old.unlink()
    _, session_start, session_end = hparams(values, metrics)
    with SummaryWriter(str(run_dir), filename_suffix=".hparams") as w:
        w.file_writer.add_summary(session_start)
        w.file_writer.add_summary(session_end)
        for tag, value in metrics.items():
            w.add_scalar(tag, value, 0)
