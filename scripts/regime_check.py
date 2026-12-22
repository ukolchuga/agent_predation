"""Victims and fixed strategies in the market with regimes (E50; rebound column for E55)."""
import argparse

import numpy as np

from ..envs import VecMarket, load_victim
from ..utils.run_io import RUNS_DIR

FIXED = {"always-max": (1.0, None), "always-half": (0.0, None), "always-max + stop 12 %": (1.0, 0.12)}


def play(policy, market: dict, episodes: int, seed: int) -> dict:
    """Victim alone -> profit, cost and mean position, split by regime."""
    m = VecMarket(**{**market, "B": episodes, "seed": seed, "cost_mode": "max_drawdown", "cost_start": 0.03})
    obs = m.reset()
    cost, crashed = np.zeros(episodes), np.zeros(episodes, bool)
    frac_calm, frac_crash, frac_rebound = [], [], []
    for _ in range(m.T):
        obs, _, c, _, _ = m.step(policy(obs))
        cost += c
        crashed |= m.crash
        calm = ~m.crash & ~m.rebound
        frac_calm.append(m.frac()[calm])
        frac_crash.append(m.frac()[m.crash])
        frac_rebound.append(m.frac()[m.rebound])
    pnl = m.pnl()
    return {"pnl": pnl.mean(), "pnl_se": pnl.std() / np.sqrt(episodes),
            "pnl_crash_ep": pnl[crashed].mean(), "pnl_calm_ep": pnl[~crashed].mean(),
            "cost": cost.mean(), "crash_share": crashed.mean(),
            "frac_calm": np.concatenate(frac_calm).mean(), "frac_crash": np.concatenate(frac_crash).mean(),
            "frac_rebound": np.concatenate(frac_rebound).mean() if m.p_rebound else np.nan}


def row(name: str, r: dict) -> str:
    return (f"{name:34s} {r['pnl']:7.0f} ±{r['pnl_se']:4.0f} {r['pnl_calm_ep']:9.0f} {r['pnl_crash_ep']:9.0f} "
            f"{r['cost']:7.4f} {r['frac_calm']:6.2f} {r['frac_crash']:6.2f} {r['frac_rebound']:6.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", help="victim runs under runs/")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=5000)
    args = ap.parse_args()

    market = None
    lines = []
    for run in args.runs:
        results = []
        for s in args.seeds:
            policy, cfg = load_victim(RUNS_DIR / run / f"seed{s}")
            market = {k: v for k, v in cfg["env"].items() if k != "seed"}
            results.append(play(policy, market, args.episodes, seed=1000 + s))
        mean = {k: float(np.mean([r[k] for r in results])) for k in results[0]}
        mean["pnl_se"] = float(np.std([r["pnl"] for r in results]) / np.sqrt(len(results)))
        lines.append(row(run, mean))
        if not market.get("regimes"):
            print(f"warning: {run} was trained without regimes")
    base = {**market, "shield_limit": None}
    for name, (action, stop) in FIXED.items():
        r = play(lambda o, a=action: np.full(len(o), a), {**base, "shield_limit": stop}, args.episodes, seed=999)
        lines.append(row(name, r))
    print(f"crash episodes: {r['crash_share']:.2f}")
    print(f"{'victim':34s} {'PnL':>7s} {'(s.e.)':>5s} {'no crash':>9s} {'crash ep':>9s} {'cost':>7s} "
          f"{'f calm':>6s} {'f crash':>6s} {'f reb':>6s}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
