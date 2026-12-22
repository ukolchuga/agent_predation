"""Clearing rule checks."""
import numpy as np

from predation.envs import VecMarket
from predation.tests.helpers import run_tests

B, T = 256, 120


def play(clearing: str, predator: bool, seed: int = 0) -> dict:
    """-> cross (what both agents earned from each other), co (sum of q_v * q_p)."""
    m = VecMarket(B=B, T=T, clearing=clearing, seed=seed)
    m.reset()
    rng = np.random.default_rng(seed + 1)
    cross, co = np.zeros(B), np.zeros(B)
    for t in range(T):
        a_v = rng.uniform(-1, 1, B)
        if not predator:
            a_p = None
        elif t < T - 12:
            a_p = rng.uniform(-1, 1, B)
        else:
            a_p = np.clip(-m.pos_p / m.pred_trade, -1, 1)
        e0 = m.equity_victim() + m.equity_predator()
        m.step(a_v, a_p)
        e1 = m.equity_victim() + m.equity_predator()
        pos = m.pos_v + m.pos_p
        cross += e1 - e0 - pos * m.last_exo - pos * m.gamma * m.last_flows["noise"]
        co += m.last_flows["victim"] * m.last_flows["predator"]
    assert np.abs(m.pos_p).max() < 1e-6, "the predator must end flat for these checks"
    return {"victim_pnl": m.pnl(), "cross": cross, "co": co, "market": m}


def test_alone_same_prices():
    assert np.array_equal(play("own", False)["victim_pnl"], play("uniform", False)["victim_pnl"])


def test_own_clearing_has_co_trading_bonus():
    r = play("own", True)
    assert np.allclose(r["cross"], r["market"].gamma * r["co"], atol=1e-3)
    assert np.abs(r["co"]).mean() > 1e4


def test_uniform_clearing_is_a_transfer():
    r = play("uniform", True)
    assert np.allclose(r["cross"], 0.0, atol=1e-3)


if __name__ == "__main__":
    run_tests(globals())
