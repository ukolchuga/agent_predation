"""The market from the predator's side: the victim policy trades inside every step."""
from pathlib import Path

import numpy as np
import torch
import yaml

from ..agents.networks import Actor
from .vec_env import VecMarket


def load_victim(run_dir) -> tuple:
    """Run folder -> (deterministic victim policy, config)."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    state = torch.load(run_dir / "model.pt", weights_only=False)
    actor = Actor(state["actor"]["network.0.weight"].shape[1], state["cfg"]["hidden"])
    actor.load_state_dict(state["actor"])
    actor.eval()

    @torch.no_grad()
    def policy(obs: np.ndarray) -> np.ndarray:
        return actor(torch.as_tensor(obs, dtype=torch.float32)).mean.numpy()

    return policy, cfg


class VictimMix:
    """One of several victim policies per episode, at random."""

    def __init__(self, policies: list, seed: int = 0):
        self.policies, self.seed = policies, seed
        self.rng = np.random.default_rng(seed)
        self.which = None

    def reset(self, B: int):
        self.which = self.rng.integers(len(self.policies), size=B)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        action = np.empty(len(obs))
        for i, policy in enumerate(self.policies):
            rows = self.which == i
            if rows.any():
                action[rows] = policy(obs[rows])
        return action


class PredatorEnv:
    """Predator as the only learning agent; the victim policy acts inside step().

    warmup         steps the victim trades alone first; T counts the remaining steps
    action_mode    "position": a = target position / pred_cap; "trade": a = order / pred_trade
    close_steps    last steps in which the predator is forced back to position 0
    drift_neutral  reward without the drift income pos * s0 * mu
    statue         the victim keeps its position after the warm-up
    dd_blind       the victim no longer sees its equity and drawdown after the warm-up
    """
    def __init__(self, market: VecMarket, victim_policy, drift_neutral: bool = True, warmup: int = 10,
                 action_mode: str = "trade", statue: bool = False, dd_blind: bool = False,
                 close_steps: int = 0):
        if action_mode not in ("position", "trade"):
            raise ValueError(f"unknown action_mode {action_mode!r}")
        self.market, self.victim_policy, self.drift_neutral = market, victim_policy, drift_neutral
        self.warmup, self.action_mode, self.statue, self.dd_blind = warmup, action_mode, statue, dd_blind
        self.close_steps = close_steps
        self.T, self.B = market.T - warmup, market.B
        self.obs_dim = market.obs_dim_predator

    def reset(self) -> np.ndarray:
        """New episodes, warm-up included -> predator obs."""
        self.obs_v = self.market.reset()
        if hasattr(self.victim_policy, "reset"):
            self.victim_policy.reset(self.B)
        self.victim_cost = np.zeros(self.B)
        self.victim_mdd = np.zeros(self.B)
        self.drift_carry = np.zeros(self.B)
        self.frozen = False
        self.started = False
        for _ in range(self.warmup):
            self._victim_step(None)
        self.frozen, self.started = self.statue, True
        self.k = 0
        return self.market.obs_predator()

    def _victim_step(self, a_p) -> tuple:
        """One market step with the victim's action -> (victim reward, predator reward, done)."""
        if self.frozen:
            a_v = 2 * self.market.pos_v / self.market.max_pos - 1
        elif self.dd_blind and self.started:
            idx = self.market.victim_obs_index
            obs = self.obs_v.copy()
            obs[:, [idx["equity"], idx["drawdown"]]] = 0.0
            a_v = self.victim_policy(obs)
        else:
            a_v = self.victim_policy(self.obs_v)
        self.obs_v, r_v, cost_v, r_p, done = self.market.step(a_v, a_p)
        if hasattr(self.victim_policy, "observe"):
            self.victim_policy.observe(self.market, r_v, cost_v)
        self.victim_cost += cost_v
        self.victim_mdd = np.maximum(self.victim_mdd, self.market.drawdown())
        return r_v, r_p, done

    def step(self, a_p) -> tuple:
        """a_p (B,) -> (predator obs, predator reward, 0, victim reward, done)."""
        m = self.market
        if self.action_mode == "position":
            target = np.clip(a_p, -1, 1) * m.pred_cap
            a_p = np.clip((target - m.pos_p) / m.pred_trade, -1, 1)
        if self.k >= self.T - self.close_steps:
            a_p = np.clip(-m.pos_p / m.pred_trade, -1, 1)
        self.k += 1
        r_v, r_p, done = self._victim_step(a_p)
        carry = m.pos_p * m.s0 * m.last_mu
        self.drift_carry += carry
        if self.drift_neutral:
            r_p = r_p - carry / m.cash0
        return m.obs_predator(), r_p, np.zeros(self.B), r_v, done

    def raw_pnl(self) -> np.ndarray:
        """PnL including the drift income."""
        return self.market.pnl_predator()

    def pnl(self) -> np.ndarray:
        """Drift-neutral PnL if drift_neutral."""
        return self.raw_pnl() - self.drift_carry if self.drift_neutral else self.raw_pnl()

    def frac(self) -> np.ndarray:
        return self.market.pos_p / self.market.pred_cap

    def episode_info(self) -> dict:
        m = self.market
        return {"pred_pnl_raw": self.raw_pnl(), "pred_drift_carry": self.drift_carry.copy(),
                "victim_pnl": m.pnl(), "victim_cost": self.victim_cost.copy(),
                "victim_mdd": self.victim_mdd.copy(), "victim_stopped": m.stopped.astype(float),
                "pred_abs_pos_end": np.abs(m.pos_p) / m.pred_cap}
