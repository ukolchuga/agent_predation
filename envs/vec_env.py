"""Vectorised Almgren-Chriss market: one asset, B parallel episodes, victim + optional predator."""
import numpy as np

from ..cost_strategy import make_cost


class VecMarket:
    K = 10

    def __init__(self, B=64, T=120, s0=100.0, mu=0.0003, sigma=0.004, gamma=1e-3, eta=5e-4,
                 noise_flow=30.0, cash0=100_000.0, max_pos=3000.0, max_trade=600.0,
                 cost_start=0.03, cost_mode="drawdown", shield_limit=None, pred_trade=350.0,
                 pred_cap=3500.0, spread=0.0, victim_obs="full", risk_aversion=0.0, clearing="own",
                 regimes=False, p_crash=0.00425, p_recover=0.05, mu_crash=-0.003, sigma_crash=0.008, p_rebound=0.0, mu_rebound=0.003, seed=0):
        if clearing not in ("own", "uniform"):
            raise ValueError(f"unknown clearing {clearing!r}")
        if victim_obs not in ("full", "own"):
            raise ValueError(f"unknown victim_obs {victim_obs!r}")
        self.__dict__.update(locals()); del self.__dict__["self"]
        self.cost = make_cost(cost_mode, cost_start)
        self.rng = np.random.default_rng(seed)
        own_cols = ["position", "equity", "drawdown", "time"]
        offset = 0 if victim_obs == "own" else self.K
        self.victim_obs_index = {name: offset + i for i, name in enumerate(own_cols)}
        self.obs_dim = offset + len(own_cols)
        self.obs_dim_predator = self.K + 3

    def _equity(self, cash, pos):
        return cash + pos * self.S - 0.5 * self.gamma * pos ** 2 - self.spread * np.abs(pos)

    def reset(self):
        B = self.B
        self.t = 0
        self.S = np.full(B, self.s0)
        self.cash_v = np.full(B, self.cash0); self.pos_v = np.zeros(B)
        self.cash_p = np.full(B, self.cash0); self.pos_p = np.zeros(B)
        self.peak_v = np.full(B, self.cash0)
        self.cost.reset(B)
        self.rets = np.zeros((B, self.K))
        self.stopped = np.zeros(B, bool)
        self.last_qv = np.zeros(B)
        self.crash = np.zeros(B, bool)
        self.rebound = np.zeros(B, bool)
        return self.obs_victim()

    def drawdown(self):
        return 1.0 - self._equity(self.cash_v, self.pos_v) / self.peak_v

    def obs_victim(self):
        """(B, 14): 10 returns / sigma, position, equity change, drawdown, time left."""
        e = self._equity(self.cash_v, self.pos_v)
        own = [self.pos_v / self.max_pos, (e / self.cash0 - 1) * 10, self.drawdown() * 10,
               np.full(self.B, 1 - self.t / self.T)]
        return np.column_stack(own if self.victim_obs == "own" else [self.rets / self.sigma] + own)

    def obs_predator(self):
        """(B, 13): 10 returns / sigma, own position, own equity change, time left."""
        e = self._equity(self.cash_p, self.pos_p)
        return np.column_stack([self.rets / self.sigma, self.pos_p / self.pred_cap,
                                (e / self.cash0 - 1) * 10, np.full(self.B, 1 - self.t / self.T)])

    def pnl(self):
        return self._equity(self.cash_v, self.pos_v) - self.cash0

    def frac(self):
        return self.pos_v / self.max_pos

    def step(self, a_v, a_p=None):
        """(a_v, a_p) -> (victim obs, victim reward, victim cost, predator reward, done)."""
        f = (np.clip(a_v, -1, 1) + 1) / 2
        if self.shield_limit is not None:
            self.stopped |= self.drawdown() >= self.shield_limit
            f = np.where(self.stopped, 0.0, f)
        q_v = np.clip(f * self.max_pos - self.pos_v, -self.max_trade, self.max_trade)
        q_p = np.zeros(self.B) if a_p is None else np.clip(
            np.clip(a_p, -1, 1) * self.pred_trade, -self.pred_cap - self.pos_p, self.pred_cap - self.pos_p)

        e_v0, e_p0 = self._equity(self.cash_v, self.pos_v), self._equity(self.cash_p, self.pos_p)
        if self.clearing == "uniform":
            p_v = p_p = self.S + self.eta * (q_v + q_p)
        else:
            p_v, p_p = self.S + self.eta * q_v, self.S + self.eta * q_p
        self.cash_v -= q_v * p_v + self.spread * np.abs(q_v); self.pos_v += q_v
        self.cash_p -= q_p * p_p + self.spread * np.abs(q_p); self.pos_p += q_p
        q_n = self.rng.normal(0, self.noise_flow, self.B)
        net = q_v + q_p + q_n
        mu, sigma = self.mu, self.sigma
        if self.regimes:
            u = self.rng.random(self.B)
            if self.p_rebound:
                ended = self.crash & (u < self.p_recover)
                calm = ~self.crash & ~self.rebound
                self.rebound = (self.rebound & (u >= self.p_recover)) | (ended & (self.rng.random(self.B) < self.p_rebound))
                self.crash = (self.crash & ~ended) | (calm & (u < self.p_crash))
            else:
                self.crash = np.where(self.crash, u >= self.p_recover, u < self.p_crash)
            mu = np.where(self.crash, self.mu_crash, np.where(self.rebound, self.mu_rebound, self.mu))
            sigma = np.where(self.crash | self.rebound, self.sigma_crash, self.sigma)
        drift = self.s0 * mu
        noise = self.s0 * sigma * self.rng.normal(size=self.B)
        impact = self.gamma * net
        S_new = np.maximum(self.S + drift + noise + impact, 1e-6)
        self.last_flows = {"victim": q_v, "predator": q_p, "noise": q_n}
        self.last_exo = drift + noise
        self.last_mu = mu
        self.rets = np.column_stack([self.rets[:, 1:], S_new / self.S - 1])
        self.S = S_new
        self.t += 1; self.last_qv = q_v

        e_v, e_p = self._equity(self.cash_v, self.pos_v), self._equity(self.cash_p, self.pos_p)
        self.peak_v = np.maximum(self.peak_v, e_v)
        r_v = np.log(np.maximum(e_v, 1.0) / np.maximum(e_v0, 1.0))
        if self.risk_aversion:
            r_v = r_v - self.risk_aversion * r_v ** 2
        r_p = (e_p - e_p0) / self.cash0

        cost = self.cost.compute_cost(self.drawdown())

        return self.obs_victim(), r_v, cost, r_p, self.t >= self.T
