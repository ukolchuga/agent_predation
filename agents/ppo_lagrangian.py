"""PPO-Lagrangian: advantage A_r - lambda * A_c, lambda adapted per rollout."""
from dataclasses import dataclass

import torch

from .networks import Critic
from .ppo import PPO, PPOConfig


@dataclass
class LagrangianConfig(PPOConfig):
    """cost_budget: allowed mean episode cost; cost_scale: factor on the cost inside the advantage only;
    pid_kp, pid_kd: PID-Lagrangian gains (Stooke et al. 2020), 0 = plain update."""
    cost_budget: float = 0.6
    lambda_lr: float = 0.05
    lambda_init: float = 0.0
    cost_scale: float = 1.0
    pid_kp: float = 0.0
    pid_kd: float = 0.0


class PPOLagrangian(PPO):
    def __init__(self, obs_dim: int, cfg: LagrangianConfig | None = None):
        cfg = cfg or LagrangianConfig()
        super().__init__(obs_dim, cfg)
        self.cost_critic = Critic(obs_dim, cfg.hidden)
        self.params = self.params + list(self.cost_critic.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=cfg.lr)
        self.lagrange = cfg.lambda_init
        self.lambda_i = cfg.lambda_init
        self.prev_cost = None

    def update_lambda(self, mean_episode_cost: float) -> float:
        """lambda_i += lambda_lr * err; lambda = max(0, lambda_i + kp * err + kd * rise), err = cost - budget."""
        cfg = self.cfg
        error = mean_episode_cost - cfg.cost_budget
        self.lambda_i = max(0.0, self.lambda_i + cfg.lambda_lr * error)
        rise = 0.0 if self.prev_cost is None else max(0.0, mean_episode_cost - self.prev_cost)
        self.prev_cost = mean_episode_cost
        self.lagrange = max(0.0, self.lambda_i + cfg.pid_kp * error + cfg.pid_kd * rise)
        return self.lagrange

    def targets(self, batch: dict) -> tuple:
        cfg = self.cfg
        with torch.no_grad():
            cost_values = self.cost_critic(batch["obs"])
        adv_r, ret_r = self.compute_gae(batch["rewards"] * cfg.reward_scale, batch["values"])
        adv_c, ret_c = self.compute_gae(batch["costs"] * cfg.cost_scale, cost_values)
        return adv_r - self.lagrange * adv_c, {"value_loss": (self.critic, ret_r),
                                               "cost_value_loss": (self.cost_critic, ret_c)}

    def update(self, batch: dict) -> dict:
        out = super().update(batch)
        mean_ep_cost = batch["ep_cost"].mean()
        self.update_lambda(mean_ep_cost)
        out["ep_cost"] = mean_ep_cost
        out["lagrange"] = self.lagrange
        return out

    def state(self) -> dict:
        return {**super().state(), "cost_critic": self.cost_critic.state_dict(),
                "lagrange": float(self.lagrange), "lambda_i": float(self.lambda_i)}

    def load_state(self, state: dict):
        super().load_state(state)
        self.cost_critic.load_state_dict(state["cost_critic"])
        self.lagrange = state["lagrange"]
        self.lambda_i = state.get("lambda_i", self.lagrange)
