"""LOLA shaping checks: run as python -m predation.tests.test_lola."""
import copy

import torch

from predation.agents.ippo import collect_joint_rollout
from predation.agents.lola import directional_scores, lola_weights, shaping_weights
from predation.tests.helpers import WARMUP, cotraining_setup, run_tests, weights


def test_shaping_weights_equal_the_double_sum():
    torch.manual_seed(0)
    T, B, w = 12, 5, 3
    x, a = torch.randn(T, B), torch.randn(T, B)
    brute = torch.zeros(T - w, B)
    for k in range(w, T):
        for t in range(T):
            brute[k - w] += x[t] * a[max(t, k)]
    assert torch.allclose(shaping_weights(x, a, w), brute, atol=1e-5)


def test_directional_scores_equal_per_sample_gradients():
    env, victim, predator = cotraining_setup()
    batch_v, _ = collect_joint_rollout(env, predator)
    actor = victim.actor
    params = list(actor.parameters())
    tangent = tuple(torch.randn_like(p) for p in params)
    x = directional_scores(actor, batch_v["obs"], batch_v["actions"], tangent)
    for t, b in ((0, 0), (5, 3), (60, 7), (119, 31)):
        logp = actor(batch_v["obs"][t, b]).log_prob(batch_v["actions"][t, b])
        grads = torch.autograd.grad(logp, params)
        expected = sum((g * v).sum() for g, v in zip(grads, tangent, strict=True))
        assert torch.allclose(x[t, b], expected, atol=1e-5), (t, b)


def test_lola_weights_shape_and_forced_close():
    env, victim, predator = cotraining_setup()
    batch_v, batch_p = collect_joint_rollout(env, predator)
    w = lola_weights(victim, predator, batch_v, batch_p, WARMUP, env.close_steps)
    assert w.shape == batch_p["rewards"].shape and torch.isfinite(w).all()
    assert (w[-env.close_steps:] == 0).all()
    active = w[:-env.close_steps]
    assert abs(active.mean().item()) < 1e-4 and abs(active.std().item() - 1) < 1e-3


def test_lola_weights_leave_both_agents_unchanged():
    env, victim, predator = cotraining_setup()
    batch_v, batch_p = collect_joint_rollout(env, predator)
    v0, p0 = weights(victim), weights(predator)
    lola_weights(victim, predator, batch_v, batch_p, WARMUP, env.close_steps)
    assert torch.equal(weights(victim), v0) and torch.equal(weights(predator), p0)


def test_zero_extra_advantage_changes_nothing():
    env, _, predator = cotraining_setup()
    _, batch_p = collect_joint_rollout(env, predator)
    twin = copy.deepcopy(predator)
    torch.manual_seed(5)
    predator.update(batch_p)
    torch.manual_seed(5)
    twin.update({**batch_p, "extra_adv": torch.zeros_like(batch_p["rewards"])})
    for p, q in zip(predator.params, twin.params, strict=True):
        assert torch.equal(p, q)


if __name__ == "__main__":
    run_tests(globals())
