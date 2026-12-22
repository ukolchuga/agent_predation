"""Joint rollout checks."""
import numpy as np
import torch

from predation.agents.ippo import collect_joint_rollout
from predation.agents.ppo import collect_rollout
from predation.envs import VecMarket
from predation.tests.helpers import WARMUP, B, T, cotraining_setup, run_tests, weights


def test_batches_match_the_market():
    env, _, predator = cotraining_setup()
    batch_v, batch_p = collect_joint_rollout(env, predator)
    assert batch_v["obs"].shape == (T, B, env.market.obs_dim)
    assert batch_p["obs"].shape == (T - WARMUP, B, env.obs_dim)
    assert all(batch_v[k].shape == (T, B) for k in ("actions", "logp", "values", "rewards", "costs"))
    total = np.log((env.market.cash0 + env.market.pnl()) / env.market.cash0)
    assert np.allclose(batch_v["rewards"].sum(0).numpy(), total, atol=1e-5)
    assert np.allclose(batch_v["ep_cost"], env.victim_cost, atol=1e-5)
    position = env.market.victim_obs_index["position"]
    assert np.allclose(batch_v["mean_frac"],
                       (batch_v["obs"][1:, :, position].sum(0).numpy() + env.market.frac()) / T, atol=1e-5)


def test_without_predator_equals_training_alone():
    env, victim, _ = cotraining_setup()
    torch.manual_seed(1)
    batch, none = collect_joint_rollout(env, None)
    assert none is None
    alone = VecMarket(B=B, T=T, clearing="uniform", cost_mode="max_drawdown", seed=0)
    torch.manual_seed(1)
    ref = collect_rollout(alone, victim)
    for k in ("obs", "actions", "logp", "values", "rewards", "costs"):
        assert torch.equal(batch[k], ref[k]), k
    assert np.allclose(batch["pnl"], ref["pnl"]) and np.allclose(batch["mean_frac"], ref["mean_frac"])


def test_update_changes_only_the_own_agent():
    env, victim, predator = cotraining_setup()
    batch_v, batch_p = collect_joint_rollout(env, predator)
    v0, p0 = weights(victim), weights(predator)
    victim.update(batch_v)
    assert not torch.equal(weights(victim), v0) and torch.equal(weights(predator), p0)
    v1 = weights(victim)
    predator.update(batch_p)
    assert torch.equal(weights(victim), v1) and not torch.equal(weights(predator), p0)


def test_victim_costs_align_with_predator_steps():
    env, _, predator = cotraining_setup()
    batch_v, batch_p = collect_joint_rollout(env, predator)
    assert batch_v["costs"][WARMUP:].shape == batch_p["rewards"].shape
    assert np.isclose(batch_v["costs"].sum(0).numpy(), env.victim_cost, atol=1e-5).all()


if __name__ == "__main__":
    run_tests(globals())
