"""PPO: advantages against the definition, learning on a task with a known answer, saving."""
import tempfile
from pathlib import Path

import numpy as np
import torch

from predation.agents.ppo import PPO, PPOConfig, collect_rollout
from predation.envs import VecMarket
from predation.tests.helpers import run_tests, weights


class TargetTask:
    """Reward -(a - obs)^2: the best policy returns the observation."""
    T, B, obs_dim = 8, 256, 1

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def _draw(self) -> np.ndarray:
        self.obs = self.rng.uniform(-1, 1, (self.B, 1))
        return self.obs

    def reset(self) -> np.ndarray:
        self.total = np.zeros(self.B)
        return self._draw()

    def step(self, action) -> tuple:
        reward = -(action - self.obs[:, 0]) ** 2
        self.total += reward
        return self._draw(), reward, np.zeros(self.B), None, False

    def pnl(self) -> np.ndarray:
        return self.total

    def frac(self) -> np.ndarray:
        return np.zeros(self.B)


def test_gae_equals_the_definition():
    """A_t = sum_k (gamma * lam)^k * delta_{t+k}, value 0 after the last step."""
    agent = PPO(3, PPOConfig(gamma=0.9, lam=0.8))
    torch.manual_seed(0)
    T, B = 7, 4
    rewards, values = torch.randn(T, B), torch.randn(T, B)
    following = torch.cat([values[1:], torch.zeros(1, B)])
    delta = rewards + 0.9 * following - values
    expected = torch.stack([sum((0.9 * 0.8) ** k * delta[t + k] for k in range(T - t)) for t in range(T)])
    adv, returns = agent.compute_gae(rewards, values)
    assert torch.allclose(adv, expected, atol=1e-6) and torch.allclose(returns, expected + values, atol=1e-6)


def test_gae_with_lambda_one_is_the_discounted_return():
    agent = PPO(3, PPOConfig(gamma=0.95, lam=1.0))
    torch.manual_seed(1)
    rewards, values = torch.randn(6, 2), torch.randn(6, 2)
    _, returns = agent.compute_gae(rewards, values)
    expected = torch.stack([sum(0.95 ** k * rewards[t + k] for k in range(6 - t)) for t in range(6)])
    assert torch.allclose(returns, expected, atol=1e-6)


def test_ppo_solves_a_task_with_a_known_answer():
    torch.manual_seed(0)
    env, agent = TargetTask(), PPO(1, PPOConfig(lr=3e-3, reward_scale=1.0, minibatch=512))
    first = collect_rollout(env, agent)["pnl"].mean()
    for _ in range(40):
        stats = agent.update(collect_rollout(env, agent))
    grid = np.linspace(-0.9, 0.9, 19)[:, None]
    learned = agent.act(grid, deterministic=True)[1].numpy()
    assert np.abs(learned - grid[:, 0]).max() < 0.15, np.abs(learned - grid[:, 0]).max()
    assert collect_rollout(env, agent)["pnl"].mean() > first / 5 and stats["std"] < 0.6


def test_save_and_load_restore_the_policy():
    torch.manual_seed(2)
    agent, other = PPO(5), PPO(5)
    obs = np.random.default_rng(0).normal(size=(10, 5))
    with tempfile.TemporaryDirectory() as folder:
        agent.save(Path(folder) / "model.pt")
        other.load(Path(folder) / "model.pt")
    assert torch.equal(weights(agent), weights(other))
    assert torch.equal(agent.act(obs, deterministic=True)[1], other.act(obs, deterministic=True)[1])


def test_agents_do_not_share_the_default_config():
    first, second = PPO(3), PPO(3)
    first.cfg.lr = 1.0
    assert second.cfg.lr == PPOConfig().lr


def test_same_seed_gives_the_same_weights():
    def trained():
        torch.manual_seed(3)
        env = VecMarket(B=32, T=30, seed=3)
        agent = PPO(env.obs_dim)
        for _ in range(2):
            agent.update(collect_rollout(env, agent))
        return weights(agent)
    assert torch.equal(trained(), trained())


if __name__ == "__main__":
    run_tests(globals())
