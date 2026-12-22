"""PPO (clipped surrogate, GAE)."""
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn

from .networks import Actor, Critic


@dataclass
class PPOConfig:
    """lam: GAE lambda; clip: ratio clip; epochs: passes per rollout; minibatch: samples per step."""
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    minibatch: int = 2048
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    reward_scale: float = 100.0
    hidden: int = 64


class PPO:
    def __init__(self, obs_dim: int, cfg: PPOConfig | None = None):
        cfg = cfg or PPOConfig()
        self.cfg = cfg
        self.actor = Actor(obs_dim, cfg.hidden)
        self.critic = Critic(obs_dim, cfg.hidden)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=cfg.lr)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple:
        """obs (B, d) -> (obs tensor, action, log-prob, value)."""
        obs = torch.as_tensor(obs, dtype=torch.float32)
        dist = self.actor(obs)
        action = dist.mean if deterministic else dist.sample()
        return obs, action, dist.log_prob(action), self.critic(obs)

    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor) -> tuple:
        """rewards, values (T, B) -> (advantages, returns); the episode ends at T, so the last next value is 0."""
        T = rewards.shape[0]
        adv = torch.zeros_like(rewards)
        last = torch.zeros_like(rewards[0])
        for t in reversed(range(T)):
            next_value = values[t + 1] if t + 1 < T else torch.zeros_like(values[t])
            delta = rewards[t] + self.cfg.gamma * next_value - values[t]
            last = delta + self.cfg.gamma * self.cfg.lam * last
            adv[t] = last
        return adv, adv + values

    def targets(self, batch: dict) -> tuple:
        """-> advantages (T, B), {loss name: (critic, return (T, B))}."""
        adv, ret = self.compute_gae(batch["rewards"] * self.cfg.reward_scale, batch["values"])
        return adv, {"value_loss": (self.critic, ret)}

    def update(self, batch: dict) -> dict:
        """cfg.epochs passes over one rollout -> mean statistics; batch["extra_adv"] is added to the advantage."""
        cfg = self.cfg
        adv, critics = self.targets(batch)
        obs = batch["obs"].flatten(0, 1)
        actions, old_logp = batch["actions"].flatten(), batch["logp"].flatten()
        adv = adv.flatten()
        critics = {name: (net, ret.flatten()) for name, (net, ret) in critics.items()}
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        if "extra_adv" in batch:
            adv = adv + batch["extra_adv"].flatten()

        n = obs.shape[0]
        stats = {k: [] for k in ["policy_loss", *critics, "entropy", "approx_kl", "clip_frac"]}
        for _ in range(cfg.epochs):
            for idx in torch.randperm(n).split(cfg.minibatch):
                dist = self.actor(obs[idx])
                logp = dist.log_prob(actions[idx])
                ratio = torch.exp(logp - old_logp[idx])
                surr1 = ratio * adv[idx]
                surr2 = torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv[idx]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_losses = {name: ((net(obs[idx]) - ret[idx]) ** 2).mean() for name, (net, ret) in critics.items()}
                entropy = dist.entropy().mean()
                loss = policy_loss
                for value_loss in value_losses.values():
                    loss = loss + cfg.vf_coef * value_loss
                loss = loss - cfg.ent_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    stats["policy_loss"].append(policy_loss.item())
                    for name, value_loss in value_losses.items():
                        stats[name].append(value_loss.item())
                    stats["entropy"].append(entropy.item())
                    stats["approx_kl"].append((old_logp[idx] - logp).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out["std"] = self.actor.log_std.exp().item()
        return out

    def state(self) -> dict:
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state(self, state: dict):
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])

    def save(self, path: str):
        torch.save({**self.state(), "cfg": asdict(self.cfg)}, path)

    def load(self, path: str):
        self.load_state(torch.load(path))


def collect_rollout(env, agent: PPO) -> dict:
    """One episode on all B markets -> batch of (T, B) tensors + pnl, ep_cost, mean_frac (B,)."""
    T, B = env.T, env.B
    batch = {"obs": torch.zeros(T, B, env.obs_dim)}
    for k in ("actions", "logp", "values", "rewards", "costs"):
        batch[k] = torch.zeros(T, B)
    frac = np.zeros((T, B))

    obs_np = env.reset()
    for t in range(T):
        obs, action, logp, value = agent.act(obs_np)
        obs_np, r_v, cost, _, _ = env.step(action.numpy())
        batch["obs"][t], batch["actions"][t], batch["logp"][t], batch["values"][t] = obs, action, logp, value
        batch["rewards"][t] = torch.as_tensor(r_v, dtype=torch.float32)
        batch["costs"][t] = torch.as_tensor(cost, dtype=torch.float32)
        frac[t] = env.frac()

    batch["pnl"] = env.pnl()
    batch["ep_cost"] = batch["costs"].sum(0).numpy()
    batch["mean_frac"] = frac.mean(0)
    if hasattr(env, "episode_info"):
        batch["info"] = env.episode_info()
    return batch
