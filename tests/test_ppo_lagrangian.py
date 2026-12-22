"""PPO-Lagrangian: multiplier update, combined advantage, all networks learn, the constraint binds."""
import copy

import numpy as np
import torch

from predation.agents.ppo import collect_rollout
from predation.agents.ppo_lagrangian import LagrangianConfig, PPOLagrangian
from predation.envs import VecMarket
from predation.tests.helpers import run_tests


def setup(**cfg) -> tuple:
    torch.manual_seed(0)
    env = VecMarket(B=16, T=30, seed=0)
    agent = PPOLagrangian(env.obs_dim, LagrangianConfig(**cfg))
    return env, agent, collect_rollout(env, agent)


def test_lambda_follows_the_cost_and_stays_non_negative():
    agent = PPOLagrangian(4, LagrangianConfig(cost_budget=0.5, lambda_lr=1.0))
    assert np.isclose(agent.update_lambda(1.5), 1.0)
    assert np.isclose(agent.update_lambda(0.0), 0.5)
    assert agent.update_lambda(-10.0) == 0.0 == agent.lagrange


def test_pid_with_zero_gains_is_the_plain_update():
    agent = PPOLagrangian(4, LagrangianConfig(cost_budget=0.025, lambda_lr=2.0))
    lam = 0.0
    for cost in np.random.default_rng(0).uniform(0, 0.08, 200):
        lam = max(0.0, lam + 2.0 * (cost - 0.025))
        assert np.isclose(agent.update_lambda(cost), lam)
    pid = PPOLagrangian(4, LagrangianConfig(cost_budget=0.025, lambda_lr=0.5, pid_kp=100.0, pid_kd=50.0))
    pid.update_lambda(0.05)
    assert np.isclose(pid.lagrange, 0.5 * 0.025 + 100 * 0.025)
    pid.update_lambda(0.07)
    assert np.isclose(pid.lagrange, 0.5 * 0.07 + 100 * 0.045 + 50 * 0.02)


def test_advantage_is_reward_minus_lambda_times_cost():
    _, agent, batch = setup(lambda_init=0.7, cost_scale=10.0)
    adv, critics = agent.targets(batch)
    with torch.no_grad():
        cost_values = agent.cost_critic(batch["obs"])
    adv_r, _ = agent.compute_gae(batch["rewards"] * agent.cfg.reward_scale, batch["values"])
    adv_c, returns_c = agent.compute_gae(batch["costs"] * 10.0, cost_values)
    assert torch.allclose(adv, adv_r - 0.7 * adv_c)
    assert critics["cost_value_loss"][0] is agent.cost_critic
    assert torch.equal(critics["cost_value_loss"][1], returns_c)


def test_update_trains_every_network_and_moves_lambda_once():
    _, agent, batch = setup(lambda_init=0.1)
    networks = {"actor": agent.actor, "critic": agent.critic, "cost_critic": agent.cost_critic}
    before = {name: copy.deepcopy(net.state_dict()) for name, net in networks.items()}
    stats = agent.update(batch)
    for name, net in networks.items():
        assert any(not torch.equal(before[name][k], v) for k, v in net.state_dict().items()), name
    expected = max(0.0, 0.1 + agent.cfg.lambda_lr * (batch["ep_cost"].mean() - agent.cfg.cost_budget))
    assert np.isclose(agent.lagrange, expected) and stats["lagrange"] == agent.lagrange
    assert all(np.isfinite(v) for v in stats.values())


def test_state_keeps_lambda_and_cost_critic():
    _, agent, batch = setup(lambda_init=0.3, cost_budget=0.0)
    agent.update(batch)
    other = PPOLagrangian(14, LagrangianConfig())
    other.load_state(agent.state())
    assert other.lagrange == agent.lagrange > 0 and other.lambda_i == agent.lambda_i
    for a, b in zip(agent.cost_critic.parameters(), other.cost_critic.parameters(), strict=True):
        assert torch.equal(a, b)


def test_a_binding_constraint_lowers_the_cost():
    """Same training with and without a budget of 0: only the constrained agent cuts its position."""
    def final_cost(lambda_lr):
        torch.manual_seed(1)
        env = VecMarket(B=128, T=60, mu=0.002, cost_mode="max_drawdown", cost_start=0.0, seed=1)
        agent = PPOLagrangian(env.obs_dim, LagrangianConfig(cost_budget=0.0, lambda_lr=lambda_lr, cost_scale=100.0,
                                                            lr=3e-3))
        for _ in range(20):
            agent.update(collect_rollout(env, agent))
        return collect_rollout(env, agent)["ep_cost"].mean()
    free, constrained = final_cost(0.0), final_cost(200.0)
    assert constrained < 0.6 * free, (constrained, free)


if __name__ == "__main__":
    run_tests(globals())
