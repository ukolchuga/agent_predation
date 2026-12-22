"""Test runner and small agents and markets shared by the tests."""
import numpy as np
import torch

from predation.agents.ippo import LearningVictim
from predation.agents.ppo import PPO
from predation.agents.ppo_lagrangian import PPOLagrangian
from predation.envs import PredatorEnv, VecMarket

B, T, WARMUP = 32, 120, 10


def run_tests(namespace: dict) -> int:
    """Call every test_* function of a module, print its name -> number of tests."""
    tests = {name: fn for name, fn in namespace.items() if name.startswith("test_") and callable(fn)}
    for name, fn in tests.items():
        fn()
        print(f"ok  {name}", flush=True)
    return len(tests)


def weights(agent: PPO) -> torch.Tensor:
    """All parameters of an agent as one copied vector."""
    return torch.cat([p.detach().flatten().clone() for p in agent.params])


def constant(action: float):
    """Policy that always returns the same action."""
    return lambda obs: np.full(len(obs), action)


def quiet_market(**kw) -> VecMarket:
    """Market without drift, noise and noise traders: prices move only through the agents."""
    return VecMarket(**{"B": 4, "mu": 0.0, "sigma": 0.0, "noise_flow": 0.0, "clearing": "uniform", **kw})


def cotraining_setup(seed: int = 0) -> tuple:
    """-> (PredatorEnv with a learning victim, victim, predator), untrained."""
    torch.manual_seed(seed)
    market = VecMarket(B=B, T=T, clearing="uniform", cost_mode="max_drawdown", seed=seed)
    victim = PPOLagrangian(market.obs_dim)
    env = PredatorEnv(market, LearningVictim(victim), warmup=WARMUP, action_mode="position", close_steps=10)
    return env, victim, PPO(env.obs_dim)
