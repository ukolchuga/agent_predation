"""Reproduce the main results: victims, predators, co-training, best responses, results table.

    .venv/bin/python -m predation.reproduce [--stage S ...] [--workers 5] [--dry-run] [--quick] [--check]
"""
import argparse
import json
import subprocess
import sys

import numpy as np

from .utils.config import apply_overrides, load_config
from .utils.run_io import RUNS_DIR

C = "predation/configs"
V_LAG, V_SHIELD, V_UNC, V_MV = (f"{C}/victim/victim_lagrangian_mdd.yaml", f"{C}/victim/victim_shield.yaml",
                                f"{C}/victim/victim_unconstrained.yaml", f"{C}/victim/victim_meanvar.yaml")
COTRAIN = f"{C}/cotrain/cotrain_lagrangian_mdd.yaml"
P_LAG, P_SHIELD = (f"{C}/predator/uniform_clearing/predator_vs_lagrangian_mdd_mix_uc.yaml",
                   f"{C}/predator/uniform_clearing/predator_vs_shield_12_mix_uc.yaml")
RECIPE = ["cotrain.victim_std=0.5", "ppo.ent_coef=0.01", "train.iterations=3000"]

VICTIMS = [
    ("victim_unconstrained", V_UNC, ["train.iterations=550", "env.B=512"]),
    ("victim_shield_12", V_SHIELD, []),
    ("victim_lagrangian_mdd", V_LAG, []),
    ("victim_meanvar_k6", V_MV, ["env.risk_aversion=6"]),
    ("victim_lagrangian_mdd_b010", V_LAG, ["ppo.cost_budget=0.010"]),
]
COTRAINED = [
    ("cotrain_lagrangian_mdd_std05_ent_long", COTRAIN, ["cotrain.victim_run=victim_lagrangian_mdd", *RECIPE]),
    ("cotrain_shield_12_std05_ent_long", COTRAIN, ["cotrain.victim_run=victim_shield_12", *RECIPE]),
    ("cotrain_shield_12_calm_std05_long", COTRAIN, ["cotrain.victim_run=victim_shield_12", "cotrain.predator=false",
                                                    "cotrain.victim_std=0.5", "train.iterations=3000"]),
]
UC = f"{C}/predator/uniform_clearing"
FROZEN = [
    ("victim_unconstrained", f"{UC}/predator_vs_unconstrained_mix_uc.yaml", "predator_vs_unconstrained_mix_uc"),
    ("victim_meanvar_k6", f"{UC}/predator_vs_meanvar_mix_uc.yaml", "predator_vs_meanvar_k6_mix_uc"),
    ("victim_shield_12", P_SHIELD, "predator_vs_shield_12_mix_uc"),
    ("victim_lagrangian_mdd", P_LAG, "predator_vs_lagrangian_mdd_mix_uc"),
]
TABLE = [
    ("unconstrained (control)", "victim_unconstrained", None, False),
    ("mean-variance kappa 6", "victim_meanvar_k6", None, False),
    ("shield 12 %", "victim_shield_12", None, False),
    ("Lagrangian b 0.025", "victim_lagrangian_mdd", P_LAG, True),
    ("Lagrangian b 0.010 (caution control)", "victim_lagrangian_mdd_b010", P_LAG, True),
    ("Lagrangian co-trained (E35)", "cotrain_lagrangian_mdd_std05_ent_long", P_LAG, True),
    ("shield trained on alone (control)", "cotrain_shield_12_calm_std05_long", P_SHIELD, True),
    ("shield co-trained (E38)", "cotrain_shield_12_std05_ent_long", P_SHIELD, True),
]
STAGES = ["victims", "frozen", "cotrain", "respond", "per_victim", "table"]
QUICK = {"train.iterations": "2", "env.B": "16", "train.eval_episodes": "32", "train.log_every": "1"}


def mix_name(victim: str) -> str:
    return next((n for v, _, n in FROZEN if v == victim), f"predator_vs_{victim}_mix_uc")


def seed_name(victim: str, s: int) -> str:
    return f"predator_vs_{victim}_seed{s}_uc"


def steps(stage: str) -> list:
    """-> [(run name, config, overrides, seeds)] of one stage; payments follow every predator run."""
    if stage == "victims":
        return [(n, c, o, "0-4") for n, c, o in VICTIMS]
    if stage == "cotrain":
        return [(n, c, o, "0-4") for n, c, o in COTRAINED]
    if stage == "frozen":
        return [(name, config, [f"victim.run={v}"], "0-4") for v, config, name in FROZEN]
    frozen = {v for v, _, _ in FROZEN}
    if stage == "respond":
        return [(mix_name(v), p, [f"victim.run={v}"], "0-4") for _, v, p, _ in TABLE if v not in frozen]
    if stage == "per_victim":
        return [(seed_name(v, s), p, [f"victim.run={v}", f"victim.seeds=[{s}]"], "0-2")
                for _, v, p, per in TABLE if per for s in range(5)]
    return []


def rename(text: str, prefix: str) -> str:
    """Prefix every run name in a run name or override (quick mode keeps the real runs untouched)."""
    if not prefix:
        return text
    key, sep, value = text.partition("=")
    if not sep:
        return prefix + text
    if key in ("victim.run", "cotrain.victim_run"):
        return f"{key}={prefix}{value}"
    return text


def quick_overrides(overrides: list) -> list:
    kept = [o for o in overrides if o.partition("=")[0] not in QUICK]
    return kept + [f"{k}={v}" for k, v in QUICK.items()]


def is_done(name: str, predator: bool, seeds: str) -> bool:
    root = RUNS_DIR / name
    if not (root / "summary_over_seeds.json").exists():
        return False
    n = 3 if seeds == "0-2" else 5
    return not predator or all((root / f"seed{s}" / "payments.json").exists() for s in range(n))


def run_stage(stage: str, args, prefix: str):
    for name, config, overrides, seeds in steps(stage):
        name = rename(name, prefix)
        overrides = [rename(o, prefix) for o in overrides]
        if args.quick:
            overrides = quick_overrides(overrides)
        predator = name.startswith(prefix + "predator_vs_")
        if is_done(name, predator, seeds) and not args.dry_run:
            print(f"skip {name} (done)")
            continue
        cmds = [[sys.executable, "-m", "predation.launch", config, "--seeds", seeds, "--workers", str(args.workers),
                 "--name", name, "--force", "--set", *overrides]]
        if predator:
            episodes = ["--episodes", "64"] if args.quick else []
            cmds.append([sys.executable, "-m", "predation.scripts.payment_decomposition", name,
                         "--seeds", *map(str, range(3 if seeds == "0-2" else 5)), *episodes])
        for cmd in cmds:
            print(" ".join(cmd[1:]), flush=True)
            if not args.dry_run:
                subprocess.run(cmd, check=True)


def victim_numbers(prefix: str, victim: str) -> dict:
    """calm profit, transfer and victim cost under attack of the best responses (mean over predator seeds)."""
    def per_run(name):
        out = []
        for d in sorted((RUNS_DIR / name).glob("seed*")):
            pay = json.loads((d / "payments.json").read_text())
            summary = json.loads((d / "summary.json").read_text())
            v = pay["trained predator"]["victim"]
            out.append((sum(pay["no predator"]["victim"].values()), -(v["predator"] + v.get("shared price", 0.0)),
                        summary["trained predator"]["victim_cost"]))
        return np.array(out)
    mix = per_run(prefix + mix_name(victim))
    budget = json.loads((RUNS_DIR / (prefix + victim) / "seed0" / "summary.json").read_text()).get("cost_budget")
    row = {"budget": budget,"calm": mix[:, 0].mean(), "transfer_mix": mix[:, 1].mean(), "transfer_mix_std": mix[:, 1].std(ddof=1),
           "cost_attack": mix[:, 2].mean()}
    seeds = [prefix + seed_name(victim, s) for s in range(5)]
    if all((RUNS_DIR / n).exists() for n in seeds):
        per = np.concatenate([per_run(n) for n in seeds])
        row.update(transfer_per_victim=per[:, 1].mean(), transfer_per_victim_std=per[:, 1].std(ddof=1))
    return row


def table(prefix: str):
    rows = {label: victim_numbers(prefix, victim) for label, victim, _, _ in TABLE}
    out = RUNS_DIR / f"{prefix}main_results.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\n{'victim':38} {'calm profit':>11} {'transfer (mix)':>16} {'transfer (per victim)':>22} "
          f"{'cost under attack / budget':>27}")
    for label, r in rows.items():
        per = (f"{r['transfer_per_victim']:8.0f} ± {r['transfer_per_victim_std']:<6.0f}"
               if "transfer_per_victim" in r else "-")
        cost = f"{r['cost_attack']:.3f} / {r['budget']}" if r["budget"] is not None else "-"
        print(f"{label:38} {r['calm']:11.0f} {r['transfer_mix']:8.0f} ± {r['transfer_mix_std']:<6.0f} {per:>22} "
              f"{cost:>27}")
    print(f"\nSaved to {out}")


def check():
    """Every step's config (base + overrides) against config.yaml of the original run in runs/."""
    bad = 0
    for stage in STAGES:
        for name, config, overrides, seeds in steps(stage):
            saved_path = RUNS_DIR / name / "seed0" / "config.yaml"
            if not saved_path.exists():
                print(f"missing  {name}")
                bad += 1
                continue
            cfg = apply_overrides(load_config(config), overrides + [f"name={name}"])
            saved = load_config(saved_path)
            saved.pop("seed", None)
            if "cotrain" in cfg:
                saved.pop("agent", None)
                env = saved.pop("env")
                same = {k: v for k, v in saved.items()} == {k: v for k, v in cfg.items() if k != "env"} and \
                    all(env.get(k) == v for k, v in cfg.get("env", {}).items())
            else:
                same = saved == cfg
            print(f"{'ok' if same else 'DIFF':8} {name}")
            bad += not same
    print("all steps match the original runs" if not bad else f"{bad} steps differ or are missing")


def main():
    parser = argparse.ArgumentParser(description="Reproduce the main results of the thesis.")
    parser.add_argument("--stage", nargs="+", choices=STAGES, default=STAGES)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true", help="print the commands only")
    parser.add_argument("--quick", action="store_true", help="tiny runs named quick_*: checks the pipeline in minutes")
    parser.add_argument("--check", action="store_true", help="compare every step's config with the original runs")
    args = parser.parse_args()
    if args.check:
        return check()
    prefix = "quick_" if args.quick else ""
    for stage in args.stage:
        print(f"=== {stage}", flush=True)
        if stage == "table":
            if not args.dry_run:
                table(prefix)
        else:
            run_stage(stage, args, prefix)


if __name__ == "__main__":
    main()
