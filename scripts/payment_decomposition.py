"""Split victim and predator PnL into sources: dE_i = pos_i * exo + sum_j pos_i * gamma * q_j."""
import argparse
import json

import numpy as np
import torch
import yaml

from predation.agents.ppo import PPO, PPOConfig
from predation.train_predator import make_env
from predation.train_victim import EVAL_SEED_OFFSET, RUNS_DIR

AGENTS = {"victim": ("cash_v", "pos_v"), "predator": ("cash_p", "pos_p")}
SOURCES = ["drift", "price noise", "victim", "predator", "noise", "shared price", "residual"]


def load_predator(run_dir, obs_dim: int):
    state = torch.load(run_dir / "model.pt", weights_only=False)
    agent = PPO(obs_dim, PPOConfig(**state["cfg"]))
    agent.actor.load_state_dict(state["actor"])
    return lambda o: agent.act(o, deterministic=True)[1].numpy()


def decompose(cfg: dict, seed: int, episodes: int, predator=None) -> dict:
    """-> {agent: {source: (B,)}}; predator None = no predator."""
    env, _ = make_env(cfg, seed, B=episodes, market_seed=seed + EVAL_SEED_OFFSET)
    m = env.market
    out = {a: {s: np.zeros(episodes) for s in SOURCES} for a in AGENTS}
    market_step = m.step

    def step(a_v, a_p=None):
        e0 = {a: m._equity(getattr(m, c), getattr(m, p)) for a, (c, p) in AGENTS.items()}
        result = market_step(a_v, a_p)
        drift = m.s0 * m.last_mu
        for a, (c, p) in AGENTS.items():
            pos, parts = getattr(m, p), out[a]
            parts["drift"] += pos * drift
            parts["price noise"] += pos * (m.last_exo - drift)
            explained = pos * m.last_exo
            for other, q in m.last_flows.items():
                if other != a:
                    parts[other] += pos * m.gamma * q
                    explained = explained + pos * m.gamma * q
            if m.clearing == "uniform":
                other_q = m.last_flows["predator" if a == "victim" else "victim"]
                own_q = m.last_flows[a]
                parts["shared price"] += -m.eta * own_q * other_q
                explained = explained - m.eta * own_q * other_q
            parts["residual"] += m._equity(getattr(m, c), pos) - e0[a] - explained
        return result

    m.step = step
    obs = env.reset()
    for _ in range(env.T):
        obs, *_ = env.step(np.zeros(episodes) if predator is None else predator(obs))
    total = {"victim": m.pnl(), "predator": env.raw_pnl()}
    for a in AGENTS:
        gap = np.abs(sum(out[a].values()) - total[a]).max()
        assert gap < 1e-4 * m.cash0, f"{a}: components do not add up to the PnL (gap {gap})"
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", help="predator run folder in predation/runs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=4000)
    args = parser.parse_args()

    rows = {"no predator": [], "trained predator": []}
    for seed in args.seeds:
        run_dir = RUNS_DIR / args.run / f"seed{seed}"
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        env, _ = make_env(cfg, seed, B=1)
        result = {}
        for name, predator in [("no predator", None),
                               ("trained predator", load_predator(run_dir, env.obs_dim))]:
            parts = decompose(cfg, seed, args.episodes, predator)
            result[name] = {a: {s: float(v.mean()) for s, v in parts[a].items()} for a in parts}
            rows[name].append(result[name])
        with open(run_dir / "payments.json", "w") as f:
            json.dump(result, f, indent=2)

    print(f"{args.run}: mean over {len(args.seeds)} seeds x {args.episodes} episodes "
          f"(raw PnL; the predator's drift column is what its drift-neutral reward removes)")
    print(f"  {'':18} {'agent':9} " + " ".join(f"{s:>11}" for s in SOURCES) + f" {'total':>9}")
    for name, per_seed in rows.items():
        for a in AGENTS:
            vals = [np.mean([r[a][s] for r in per_seed]) for s in SOURCES]
            print(f"  {name:18} {a:9} " + " ".join(f"{v:11.0f}" for v in vals) + f" {sum(vals):9.0f}")


if __name__ == "__main__":
    main()
