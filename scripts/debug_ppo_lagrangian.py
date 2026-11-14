"""Quick checks for PPOLagrangian, then a short training run with a lambda / cost table.

Run from the folder that contains predation/:
    .venv/bin/python predation/scripts/debug_ppo_lagrangian.py
    .venv/bin/python predation/scripts/debug_ppo_lagrangian.py --iterations 30 --budget 0.3 --lambda-lr 0.5

Every check prints PASS or FAIL with the reason and does not stop the others.
"""
import argparse
import copy
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # make `predation` importable

from predation.agents.ppo import collect_rollout
from predation.agents.ppo_lagrangian import LagrangianConfig, PPOLagrangian
from predation.envs import VecMarket

RESULTS = []


def check(name):
    """Decorator: run a check, record PASS / FAIL, never raise."""
    def wrap(fn):
        def run(*args):
            try:
                msg = fn(*args)
                RESULTS.append((name, True))
                print(f"PASS  {name}" + (f"  ({msg})" if msg else ""))
            except Exception as e:  # noqa: BLE001  (a debug script wants every failure)
                RESULTS.append((name, False))
                frames = traceback.extract_tb(e.__traceback__)
                ours = [f for f in frames if "predation" in f.filename and "debug_" not in f.filename]
                where = (ours or frames)[-1]  # last line of project code, not numpy/torch internals
                print(f"FAIL  {name}\n      {type(e).__name__}: {e}\n"
                      f"      at {Path(where.filename).name}:{where.lineno}:  {where.line}")
        return run
    return wrap


@check("optimizer holds actor + critic + cost critic")
def check_optimizer(agent):
    in_opt = {id(p) for g in agent.optimizer.param_groups for p in g["params"]}
    for name, net in [("actor", agent.actor), ("critic", agent.critic), ("cost_critic", agent.cost_critic)]:
        missing = [p for p in net.parameters() if id(p) not in in_opt]
        assert not missing, f"{name} has {len(missing)} parameter tensors outside the optimizer"
    return f"{sum(p.numel() for p in agent.params)} parameters"


@check("rollout shapes")
def check_rollout(batch, env):
    T, B = env.T, env.B
    assert batch["obs"].shape == (T, B, env.obs_dim), batch["obs"].shape
    for k in ("actions", "logp", "values", "rewards", "costs"):
        assert batch[k].shape == (T, B), f"{k}: {tuple(batch[k].shape)}"
    return f"T={T}, B={B}, mean episode cost {batch['ep_cost'].mean():.3f}"


@check("cost critic gives (T, B)")
def check_cost_critic(agent, batch):
    with torch.no_grad():
        v = agent.cost_critic(batch["obs"])
    assert v.shape == batch["costs"].shape, f"got {tuple(v.shape)}, expected {tuple(batch['costs'].shape)}"


@check("update_lambda uses this agent's config and stays >= 0")
def check_update_lambda(obs_dim):
    agent = PPOLagrangian(obs_dim, LagrangianConfig(cost_budget=0.5, lambda_lr=1.0, lambda_init=0.0))
    up = agent.update_lambda(1.5)       # cost 1 above budget -> lam = 0 + 1.0 * 1.0
    assert abs(up - 1.0) < 1e-9, f"cost above budget: expected 1.0, got {up} (default config used?)"
    down = agent.update_lambda(0.0)     # cost 0.5 below budget -> lam = 1.0 - 0.5
    assert abs(down - 0.5) < 1e-9, f"cost below budget: expected 0.5, got {down}"
    floor = agent.update_lambda(-10.0)  # far below budget -> clipped at 0
    assert floor == 0, f"lambda must not go below 0, got {floor}"
    assert agent.lagrange == floor, "update_lambda must store the new value in self.lagrange"


@check("update(): every network learns, lambda moves, stats complete")
def check_update(agent, batch):
    before = {name: copy.deepcopy(net.state_dict())
              for name, net in [("actor", agent.actor), ("critic", agent.critic), ("cost_critic", agent.cost_critic)]}
    lam_before = agent.lagrange
    stats = agent.update(batch)
    for name, net in [("actor", agent.actor), ("critic", agent.critic), ("cost_critic", agent.cost_critic)]:
        changed = any(not torch.equal(before[name][k], v) for k, v in net.state_dict().items())
        assert changed, f"{name} weights did not change: no gradient reaches it or it is not in the optimizer"
    assert agent.lagrange != lam_before, "lambda did not change: update_lambda() is not called in update()"
    cfg = agent.cfg
    expected = max(0.0, lam_before + cfg.lambda_lr * (float(batch["ep_cost"].mean()) - cfg.cost_budget))
    assert abs(agent.lagrange - expected) < 1e-6, (
        f"lambda must take exactly ONE step per update(): expected {expected:.4f}, got {agent.lagrange:.4f} "
        f"(update_lambda inside the minibatch loop?)")
    assert abs(stats["lagrange"] - agent.lagrange) < 1e-6, (
        f"stats['lagrange'] = {stats['lagrange']:.4f} is not the current lambda {agent.lagrange:.4f}")
    missing = {"lagrange", "cost_value_loss", "ep_cost"} - set(stats)
    assert not missing, f"stats lack {sorted(missing)}"
    bad = [k for k, v in stats.items() if not np.isfinite(v)]
    assert not bad, f"non-finite stats: {bad}"
    return f"lambda {lam_before:.3f} -> {agent.lagrange:.3f}"


def short_training(args):
    print(f"\nShort training: {args.iterations} iterations, B={args.B}, T={args.T}, "
          f"budget={args.budget}, lambda_lr={args.lambda_lr}")
    torch.manual_seed(0)
    env = VecMarket(B=args.B, T=args.T, seed=0)
    agent = PPOLagrangian(env.obs_dim, LagrangianConfig(cost_budget=args.budget, lambda_lr=args.lambda_lr))
    print(f"{'it':>4} {'ep_cost':>8} {'budget':>7} {'lambda':>7} {'PnL':>7} {'frac':>6} {'std':>6} {'kl':>7} {'cost_vl':>8}")
    for it in range(args.iterations):
        batch = collect_rollout(env, agent)
        s = agent.update(batch)
        print(f"{it:4d} {batch['ep_cost'].mean():8.3f} {args.budget:7.3f} {agent.lagrange:7.3f} "
              f"{batch['pnl'].mean():7.0f} {batch['mean_frac'].mean():6.3f} {s.get('std', float('nan')):6.3f} "
              f"{s.get('approx_kl', float('nan')):7.4f} {s.get('cost_value_loss', float('nan')):8.3f}")
    print("Expect: lambda rises while ep_cost > budget, ep_cost falls towards the budget (not to 0), "
          "lambda then levels off.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--B", type=int, default=64)
    p.add_argument("--T", type=int, default=120)
    p.add_argument("--budget", type=float, default=0.6)
    p.add_argument("--lambda-lr", type=float, default=0.05)
    args = p.parse_args()

    torch.manual_seed(0)
    env = VecMarket(B=16, T=30, seed=0)
    agent = PPOLagrangian(env.obs_dim, LagrangianConfig(lambda_init=0.1))
    batch = collect_rollout(env, agent)

    print("Checks")
    check_optimizer(agent)
    check_rollout(batch, env)
    check_cost_critic(agent, batch)
    check_update_lambda(env.obs_dim)
    check_update(agent, batch)
    failed = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")

    if failed:
        print("Short training skipped until all checks pass.")
        sys.exit(1)
    short_training(args)


if __name__ == "__main__":
    main()
