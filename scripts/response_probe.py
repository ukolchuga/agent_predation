"""Victim reaction to an outside push, paired episodes (E16)."""
import argparse
import json

import numpy as np

from ..envs import VecMarket, load_victim
from ..utils.run_io import RUNS_DIR

MASKS = ["full", "dd-blind", "price-blind"]
PUSH_STEPS = 10
HORIZON = 20


def play(policy, env_cfg: dict, episodes: int, seed: int, t0: int, push: float, mask: str) -> dict:
    """Outside trader pushes `push` shares from step t0 -> victim position (T, B), stopped episodes (B,)."""
    m = VecMarket(**{**env_cfg, "B": episodes, "clearing": "uniform"}, seed=seed)
    obs = m.reset()
    idx = m.victim_obs_index
    a_push = push / PUSH_STEPS / m.pred_trade
    if abs(a_push) > 1:
        raise ValueError(f"push {push} needs more than {m.pred_trade} shares per step")
    positions = []
    for t in range(m.T):
        if t >= t0:
            obs = obs.copy()
            if mask == "dd-blind":
                obs[:, [idx["equity"], idx["drawdown"]]] = 0.0
            elif mask == "price-blind":
                if m.victim_obs != "full":
                    raise ValueError("price-blind needs a victim with full observation")
                obs[:, :m.K] = 0.0
        a_p = np.full(episodes, a_push if t0 <= t < t0 + PUSH_STEPS else 0.0)
        obs, *_ = m.step(policy(obs), a_p)
        positions.append(m.pos_v.copy())
    return {"pos": np.array(positions), "stopped": m.stopped.copy()}


def probe(run: str, seed: int, episodes: int, t0: int, push: float) -> dict:
    """Reaction = position with the push - position without it, for every push direction and input mask."""
    policy, cfg = load_victim(RUNS_DIR / run / f"seed{seed}")
    out = {}
    for sign, name in [(-1, "push down"), (1, "push up")]:
        for mask in MASKS:
            if mask == "price-blind" and cfg["env"].get("victim_obs", "full") != "full":
                continue
            base = play(policy, cfg["env"], episodes, seed + 10_000, t0, 0.0, mask)
            pushed = play(policy, cfg["env"], episodes, seed + 10_000, t0, sign * push, mask)
            d = (pushed["pos"] - base["pos"]).mean(axis=1)
            pos_t0 = float(base["pos"][t0 - 1].mean())
            out[f"{name} | {mask}"] = {
                "pos_before": pos_t0,
                "react_end_push": float(d[t0 + PUSH_STEPS - 1]),
                "react_after_20": float(d[t0 + HORIZON - 1]),
                "react_mean_20": float(d[t0:t0 + HORIZON].mean()),
                "stop_rate_base": float(base["stopped"].mean()),
                "stop_rate_push": float(pushed["stopped"].mean()),
                "curve": d[t0 - 1:t0 + HORIZON].round(1).tolist(),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="victim run folders in predation/runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--t0", type=int, default=30, help="first push step")
    parser.add_argument("--push", type=float, default=3500.0, help="total shares pushed in 10 steps")
    args = parser.parse_args()

    print(f"push {args.push:.0f} shares in {PUSH_STEPS} steps from step {args.t0}; reaction = victim position "
          f"with push - without (shares, + = bought), mean over {len(args.seeds)} seeds x {args.episodes} episodes")
    print(f"  {'run':24} {'case':26} {'pos before':>10} {'end of push':>12} {'+20 steps':>10} "
          f"{'mean 20':>8} {'per 1000 pos':>12} {'stop base->push':>16}")
    for run in args.runs:
        per_seed = []
        for seed in args.seeds:
            result = probe(run, seed, args.episodes, args.t0, args.push)
            with open(RUNS_DIR / run / f"seed{seed}" / "response_probe.json", "w") as f:
                json.dump({"args": vars(args), "result": result}, f, indent=1)
            per_seed.append(result)
        for case in per_seed[0]:
            v = {k: np.array([r[case][k] for r in per_seed]) for k in per_seed[0][case] if k != "curve"}
            rel = v["react_mean_20"].mean() / max(v["pos_before"].mean(), 1.0) * 1000
            print(f"  {run:24} {case:26} {v['pos_before'].mean():10.0f} "
                  f"{v['react_end_push'].mean():7.0f}±{v['react_end_push'].std():<4.0f} "
                  f"{v['react_after_20'].mean():10.0f} {v['react_mean_20'].mean():8.0f} {rel:12.0f} "
                  f"{v['stop_rate_base'].mean():7.2f}->{v['stop_rate_push'].mean():.2f}")


if __name__ == "__main__":
    main()
