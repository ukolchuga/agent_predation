"""Vectorised Almgren-Chriss market: one asset, B parallel episodes, victim + optional predator."""
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from ..cost_strategy import make_cost


@dataclass(eq=False)
class VecMarket:
    """Suffix _v = victim, _p = predator; every state array has shape (B,).

    price     s0, mu, sigma (relative, per step); gamma, eta: permanent and temporary impact per share
    flow      noise_flow: std of the noise traders' net order; spread: fixed cost per share
    victim    max_pos, max_trade; shield_limit: drawdown that triggers the stop-loss (None = no shield);
              cost_mode, cost_start: cost rule of the soft constraint; victim_obs: "full" or "own" (no prices);
              risk_aversion: reward r - risk_aversion * r^2
    predator  pred_trade, pred_cap: limits per step and in total
    clearing  "own": each agent pays its own temporary impact; "uniform": one price for all orders of a step
    regimes   hidden calm -> crash (p_crash) -> calm or, with p_rebound, rebound; both end with p_recover
    """
    B: int = 64
    T: int = 120
    s0: float = 100.0
    mu: float = 0.0003
    sigma: float = 0.004
    gamma: float = 1e-3
    eta: float = 5e-4
    noise_flow: float = 30.0
    cash0: float = 100_000.0
    max_pos: float = 3000.0
    max_trade: float = 600.0
    cost_start: float = 0.03
    cost_mode: str = "drawdown"
    shield_limit: float | None = None
    pred_trade: float = 350.0
    pred_cap: float = 3500.0
    spread: float = 0.0
    victim_obs: str = "full"
    risk_aversion: float = 0.0
    clearing: str = "own"
    regimes: bool = False
    p_crash: float = 0.00425
    p_recover: float = 0.05
    mu_crash: float = -0.003
    sigma_crash: float = 0.008
    p_rebound: float = 0.0
    mu_rebound: float = 0.003
    seed: int = 0

    K: ClassVar[int] = 10

    def __post_init__(self):
        if self.clearing not in ("own", "uniform"):
            raise ValueError(f"unknown clearing {self.clearing!r}")
        if self.victim_obs not in ("full", "own"):
            raise ValueError(f"unknown victim_obs {self.victim_obs!r}")
        self.cost = make_cost(self.cost_mode, self.cost_start)
        self.rng = np.random.default_rng(self.seed)
        own_cols = ["position", "equity", "drawdown", "time"]
        offset = 0 if self.victim_obs == "own" else self.K
        self.victim_obs_index = {name: offset + i for i, name in enumerate(own_cols)}
        self.obs_dim = offset + len(own_cols)
        self.obs_dim_predator = self.K + 3

    def reset(self) -> np.ndarray:
        """Start B new episodes -> victim obs."""
        B = self.B
        self.t = 0
        self.S = np.full(B, self.s0)
        self.cash_v, self.pos_v = np.full(B, self.cash0), np.zeros(B)
        self.cash_p, self.pos_p = np.full(B, self.cash0), np.zeros(B)
        self.peak_v = np.full(B, self.cash0)
        self.cost.reset(B)
        self.rets = np.zeros((B, self.K))
        self.stopped = np.zeros(B, bool)
        self.crash = np.zeros(B, bool)
        self.rebound = np.zeros(B, bool)
        return self.obs_victim()

    def _equity(self, cash, pos):
        """Value after selling the whole position now, impact and spread included."""
        return cash + pos * self.S - 0.5 * self.gamma * pos ** 2 - self.spread * np.abs(pos)

    def equity_victim(self) -> np.ndarray:
        return self._equity(self.cash_v, self.pos_v)

    def equity_predator(self) -> np.ndarray:
        return self._equity(self.cash_p, self.pos_p)

    def pnl(self) -> np.ndarray:
        return self.equity_victim() - self.cash0

    def pnl_predator(self) -> np.ndarray:
        return self.equity_predator() - self.cash0

    def frac(self) -> np.ndarray:
        return self.pos_v / self.max_pos

    def drawdown(self) -> np.ndarray:
        return 1.0 - self.equity_victim() / self.peak_v

    def obs_victim(self) -> np.ndarray:
        """(B, 14): 10 returns / sigma, position, equity change, drawdown, time left; "own": the last 4."""
        own = [self.frac(), (self.equity_victim() / self.cash0 - 1) * 10, self.drawdown() * 10,
               np.full(self.B, 1 - self.t / self.T)]
        return np.column_stack(own if self.victim_obs == "own" else [self.rets / self.sigma] + own)

    def obs_predator(self) -> np.ndarray:
        """(B, 13): 10 returns / sigma, own position, own equity change, time left."""
        return np.column_stack([self.rets / self.sigma, self.pos_p / self.pred_cap,
                                (self.equity_predator() / self.cash0 - 1) * 10,
                                np.full(self.B, 1 - self.t / self.T)])

    def step(self, a_v, a_p=None) -> tuple:
        """Actions in [-1, 1] -> (victim obs, victim reward, victim cost, predator reward, done)."""
        q_v, q_p = self._victim_order(a_v), self._predator_order(a_p)
        before_v, before_p = self.equity_victim(), self.equity_predator()
        self._execute(q_v, q_p)
        self._move_price(q_v, q_p)
        self.t += 1

        after_v = self.equity_victim()
        self.peak_v = np.maximum(self.peak_v, after_v)
        r_v = np.log(np.maximum(after_v, 1.0) / np.maximum(before_v, 1.0))
        if self.risk_aversion:
            r_v = r_v - self.risk_aversion * r_v ** 2
        r_p = (self.equity_predator() - before_p) / self.cash0
        cost = self.cost.compute_cost(self.drawdown())
        return self.obs_victim(), r_v, cost, r_p, self.t >= self.T

    def _victim_order(self, a_v) -> np.ndarray:
        """Action -> target fraction (a + 1) / 2 of max_pos; the shield forces 0 for the rest of the episode."""
        target = (np.clip(a_v, -1, 1) + 1) / 2
        if self.shield_limit is not None:
            self.stopped |= self.drawdown() >= self.shield_limit
            target = np.where(self.stopped, 0.0, target)
        return np.clip(target * self.max_pos - self.pos_v, -self.max_trade, self.max_trade)

    def _predator_order(self, a_p) -> np.ndarray:
        """Action -> trade a * pred_trade, kept inside +-pred_cap."""
        if a_p is None:
            return np.zeros(self.B)
        return np.clip(np.clip(a_p, -1, 1) * self.pred_trade,
                       -self.pred_cap - self.pos_p, self.pred_cap - self.pos_p)

    def _execute(self, q_v, q_p):
        """Both orders trade at the old price plus temporary impact."""
        if self.clearing == "uniform":
            price_v = price_p = self.S + self.eta * (q_v + q_p)
        else:
            price_v, price_p = self.S + self.eta * q_v, self.S + self.eta * q_p
        self.cash_v -= q_v * price_v + self.spread * np.abs(q_v)
        self.cash_p -= q_p * price_p + self.spread * np.abs(q_p)
        self.pos_v += q_v
        self.pos_p += q_p

    def _move_price(self, q_v, q_p):
        """S += drift + noise + gamma * net flow; keeps the parts of the move for the payment decomposition."""
        q_n = self.rng.normal(0, self.noise_flow, self.B)
        mu, sigma = self._advance_regime() if self.regimes else (self.mu, self.sigma)
        drift = self.s0 * mu
        noise = self.s0 * sigma * self.rng.normal(size=self.B)
        new_price = np.maximum(self.S + drift + noise + self.gamma * (q_v + q_p + q_n), 1e-6)
        self.last_flows = {"victim": q_v, "predator": q_p, "noise": q_n}
        self.last_exo = drift + noise
        self.last_mu = mu
        self.rets = np.column_stack([self.rets[:, 1:], new_price / self.S - 1])
        self.S = new_price

    def _advance_regime(self) -> tuple:
        """One step of the hidden calm / crash / rebound chain -> (mu, sigma) of this step, each (B,)."""
        u = self.rng.random(self.B)
        calm = ~self.crash & ~self.rebound
        crash_ends = self.crash & (u < self.p_recover)
        if self.p_rebound:
            rebound_starts = crash_ends & (self.rng.random(self.B) < self.p_rebound)
            self.rebound = (self.rebound & (u >= self.p_recover)) | rebound_starts
        self.crash = (self.crash & ~crash_ends) | (calm & (u < self.p_crash))
        mu = np.where(self.crash, self.mu_crash, np.where(self.rebound, self.mu_rebound, self.mu))
        sigma = np.where(self.crash | self.rebound, self.sigma_crash, self.sigma)
        return mu, sigma
