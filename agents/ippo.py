"""Independent PPO (IPPO): victim and predator learn together, no shared critic."""
import numpy as np
import torch

from .ppo import PPO, collect_rollout


class LearningVictim:
    """Learning victim inside PredatorEnv; records its own trajectory."""
    def __init__(self, agent: PPO):
        self.agent = agent

    def reset(self, B: int):
        self.steps = {k: [] for k in ("obs", "actions", "logp", "values", "rewards", "costs", "frac")}

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        obs, action, logp, value = self.agent.act(obs)
        for key, x in zip(("obs", "actions", "logp", "values"), (obs, action, logp, value), strict=True):
            self.steps[key].append(x)
        return action.numpy()

    def observe(self, market, reward: np.ndarray, cost: np.ndarray):
        self.steps["rewards"].append(torch.as_tensor(reward, dtype=torch.float32))
        self.steps["costs"].append(torch.as_tensor(cost, dtype=torch.float32))
        self.steps["frac"].append(torch.as_tensor(market.frac()))

    def batch(self, market) -> dict:
        batch = {k: torch.stack(v) for k, v in self.steps.items()}
        batch["mean_frac"] = batch.pop("frac").mean(0).numpy()
        batch["pnl"] = market.pnl()
        batch["ep_cost"] = batch["costs"].sum(0).numpy()
        return batch


def collect_joint_rollout(env, predator: PPO | None) -> tuple:
    """One episode -> (victim batch, predator batch); predator None = control without predator."""
    if predator is None:
        env.reset()
        for _ in range(env.T):
            env.step(np.zeros(env.B))
        return env.victim_policy.batch(env.market), None
    batch_p = collect_rollout(env, predator)
    return env.victim_policy.batch(env.market), batch_p
