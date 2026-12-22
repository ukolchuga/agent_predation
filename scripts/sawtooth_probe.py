"""Income of fixed predator paths (sawtooth, hold) from the victim's reaction (E23)."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..envs import VecMarket, load_victim
from ..utils.run_io import RUNS_DIR
from ..utils.stats import spearman, transfer_of

WARMUP, CLOSE = 10, 10
PERIODS = [4, 8, 12, 20, 40]
PAIRS = {
    "victim_shield_08": "predator_vs_shield_08_mix_uc", "victim_shield_10": "predator_vs_shield_10_mix_uc",
    "victim_shield_12": "predator_vs_shield_12_mix_uc", "victim_shield_15": "predator_vs_shield_15_mix_uc",
    "victim_shield_20": "predator_vs_shield_20_mix_uc",
    "victim_lagrangian_mdd_b015": "predator_vs_lagrangian_mdd_b015_mix_uc",
    "victim_lagrangian_mdd": "predator_vs_lagrangian_mdd_mix_uc",
    "victim_lagrangian_mdd_b05": "predator_vs_lagrangian_mdd_b05_mix_uc",
    "victim_lagrangian_mdd_b1": "predator_vs_lagrangian_mdd_b1_mix_uc",
    "victim_lagrangian": "predator_vs_lagrangian_mix_uc",
    "victim_meanvar_k45": "predator_vs_meanvar_k45_mix_uc", "victim_meanvar_k6": "predator_vs_meanvar_k6_mix_uc",
    "victim_meanvar_k9": "predator_vs_meanvar_k9_mix_uc", "victim_unconstrained": "predator_vs_unconstrained_mix_uc",
}


def path_trades(kind: int | str, T: int, rate: float, cap: float) -> np.ndarray:
    """Predator trades (T,) for a path: period (int), 'hold -' or 'hold +'."""
    target = np.zeros(T)
    for t in range(WARMUP, T - CLOSE):
        if kind in ("hold -", "hold +"):
            target[t] = cap if kind == "hold +" else -cap
        else:
            h = min(rate * kind / 4, cap)
            phase = ((t - WARMUP) % kind) / kind
            target[t] = h * (4 * phase if phase < 0.25 else 2 - 4 * phase if phase < 0.75 else 4 * phase - 4)
    x, q = 0.0, np.zeros(T)
    for t in range(T):
        q[t] = np.clip(target[t] - x, -rate, rate)
        x += q[t]
    return q


def victim_flow(policy, env_cfg: dict, episodes: int, seed: int, q_p: np.ndarray) -> np.ndarray:
    """Victim trades (T, B) when the predator trades q_p (T,)."""
    m = VecMarket(**{**env_cfg, "B": episodes, "clearing": "uniform"}, seed=seed)
    obs = m.reset()
    flows = []
    for t in range(m.T):
        obs, *_ = m.step(policy(obs), np.full(episodes, q_p[t] / m.pred_trade))
        flows.append(m.last_flows["victim"].copy())
    return np.array(flows)


def probe(run: str, seeds, episodes: int) -> dict:
    """-> {path: {"induced": income from the reaction, "passive": from the undisturbed flow}}, one value per seed."""
    out = {}
    for seed in seeds:
        policy, cfg = load_victim(RUNS_DIR / run / f"seed{seed}")
        m = VecMarket(**{**cfg["env"], "B": 1})
        base = victim_flow(policy, cfg["env"], episodes, seed + 30_000, np.zeros(m.T))
        for kind in PERIODS + ["hold -", "hold +"]:
            q_p = path_trades(kind, m.T, m.pred_trade, m.pred_cap)
            x = np.cumsum(q_p)
            xbar = (x - q_p / 2)[:, None]
            flow = victim_flow(policy, cfg["env"], episodes, seed + 30_000, q_p)
            r = out.setdefault(kind if isinstance(kind, str) else f"saw {kind}", {"induced": [], "passive": []})
            r["induced"].append(float((m.gamma * xbar * (flow - base)).sum(axis=0).mean()))
            r["passive"].append(float((m.gamma * xbar * base).sum(axis=0).mean()))
    return out


def probe_only(args, probes: list):
    """Total income of every path, for victims without a trained predator."""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    for run in args.runs:
        res = result[run] = probe(run, args.seeds, args.episodes)
        total = {p: np.array(res[p]["induced"]) + np.array(res[p]["passive"]) for p in probes}
        print(run)
        for p in probes:
            print(f"  {p:7} {total[p].mean():8.0f} | seeds " + " ".join(f"{v:7.0f}" for v in total[p]))
        best = [max(probes, key=lambda p: total[p][i]) for i in range(len(args.seeds))]
        print(f"  best path of the mix: {max(probes, key=lambda p: total[p].mean())}; per seed: "
              + ", ".join(f"{p} {total[p][i]:.0f}" for i, p in enumerate(best)), flush=True)
    with open(out, "w") as f:
        json.dump({"args": vars(args), "runs": result}, f, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", default=list(PAIRS), help="victim runs (must be in PAIRS)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--no-transfer", action="store_true",
                        help="victims without trained predators yet (any run): print total income, no correlation")
    parser.add_argument("--out", required=True, help="json path")
    args = parser.parse_args()

    probes = [f"saw {p}" for p in PERIODS] + ["hold -", "hold +"]
    if args.no_transfer:
        probe_only(args, probes)
        return
    print(f"induced money of a scripted predator (mean over {len(args.seeds)} seeds x {args.episodes} episodes); "
          f"amplitudes: " + ", ".join(f"saw {p}: ±{min(350 * p / 4, 3500):.0f}" for p in PERIODS))
    print(f"  {'victim':28} {'transfer':>8} | " + " ".join(f"{p:>8}" for p in probes))
    rows = []
    for run in args.runs:
        res = probe(run, args.seeds, args.episodes)
        row = {"run": run, "transfer": float(transfer_of(PAIRS[run]).mean()),
               **{p: {"induced": float(np.mean(res[p]["induced"])), "induced_seeds": res[p]["induced"],
                      "passive": float(np.mean(res[p]["passive"]))} for p in probes}}
        rows.append(row)
        print(f"  {run:28} {row['transfer']:8.0f} | " + " ".join(f"{row[p]['induced']:8.0f}" for p in probes),
              flush=True)

    transfers = [r["transfer"] for r in rows]
    correlation = {p: spearman([r[p]["induced"] for r in rows], transfers) for p in probes}
    correlation["best path"] = spearman([max(r[p]["induced"] for p in probes) for r in rows], transfers)
    print("Spearman with transfer: " + ", ".join(f"{k} {v:.2f}" for k, v in correlation.items()))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"args": vars(args), "rows": rows, "spearman": correlation}, f, indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
