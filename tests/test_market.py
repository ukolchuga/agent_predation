"""Market mechanics against hand-computed numbers: orders, prices, equity, shield, costs, rewards."""
import numpy as np

from predation.envs import VecMarket
from predation.tests.helpers import quiet_market, run_tests


def test_one_step_by_hand():
    """Victim buys 600, predator sells 350: price S + eta * 250, then S moves by gamma * 250."""
    m = quiet_market()
    m.reset()
    m.step(np.ones(4), -np.ones(4))
    price = 100 + 5e-4 * 250
    assert np.allclose(m.pos_v, 600) and np.allclose(m.pos_p, -350)
    assert np.allclose(m.cash_v, 100_000 - 600 * price) and np.allclose(m.cash_p, 100_000 + 350 * price)
    assert np.allclose(m.S, 100 + 1e-3 * 250)


def test_equity_is_what_selling_everything_brings():
    m = quiet_market(max_pos=600.0)
    m.reset()
    m.step(np.ones(4))
    promised = m.equity_victim()
    m.step(-np.ones(4))
    assert np.allclose(m.pos_v, 0) and np.allclose(m.cash_v, promised)


def test_round_trip_alone_earns_nothing():
    m = quiet_market()
    m.reset()
    for action in [1.0] * 6 + [-1.0] * 6:
        m.step(np.full(4, action))
        assert np.allclose(m.pnl(), 0, atol=1e-6)


def test_spread_costs_each_traded_share():
    m = quiet_market(spread=0.02)
    m.reset()
    m.step(np.ones(4))
    m.step(-np.ones(4))
    assert np.allclose(m.pnl(), -0.02 * 1200)


def test_position_and_trade_limits():
    m = VecMarket(B=200, seed=1)
    m.reset()
    rng = np.random.default_rng(0)
    for _ in range(m.T):
        before_v, before_p = m.pos_v.copy(), m.pos_p.copy()
        m.step(rng.uniform(-3, 3, 200), rng.uniform(-3, 3, 200) + 0.5)
        assert np.abs(m.pos_v - before_v).max() <= m.max_trade + 1e-9
        assert np.abs(m.pos_p - before_p).max() <= m.pred_trade + 1e-9
        assert m.pos_v.min() >= -1e-9 and m.pos_v.max() <= m.max_pos + 1e-9
        assert np.abs(m.pos_p).max() <= m.pred_cap + 1e-9


def test_shield_sells_everything_and_stays_out():
    m = VecMarket(B=500, shield_limit=0.08, seed=2)
    m.reset()
    stopped, fired = np.zeros(500, bool), 0
    for _ in range(m.T):
        must_stop = stopped | (m.drawdown() >= 0.08)
        before = m.pos_v.copy()
        m.step(np.ones(500))
        assert np.array_equal(m.stopped, must_stop)
        assert np.allclose(m.pos_v[must_stop], np.maximum(before[must_stop] - m.max_trade, 0))
        assert (m.pos_v[~must_stop] >= before[~must_stop]).all()
        fired += (must_stop & ~stopped).sum()
        stopped = must_stop
    assert 200 < fired < 400


def test_reward_is_the_log_equity_change():
    for kappa in (0.0, 6.0):
        m = VecMarket(B=50, risk_aversion=kappa, seed=3)
        m.reset()
        for _ in range(20):
            before = m.equity_victim()
            _, reward, *_ = m.step(np.full(50, 0.5))
            r = np.log(m.equity_victim() / before)
            assert np.allclose(reward, r - kappa * r ** 2)


def test_costs_follow_the_drawdown():
    """Per-step cost = excess drawdown now; max-drawdown cost sums to the excess of the episode maximum."""
    for mode in ("drawdown", "max_drawdown"):
        m = VecMarket(B=300, cost_mode=mode, cost_start=0.03, seed=4)
        m.reset()
        total, by_hand, mdd = np.zeros(300), np.zeros(300), np.zeros(300)
        for _ in range(m.T):
            _, _, cost, _, _ = m.step(np.ones(300))
            assert (cost >= 0).all()
            total += cost
            by_hand += np.maximum(m.drawdown() - 0.03, 0)
            mdd = np.maximum(mdd, m.drawdown())
        assert np.allclose(total, by_hand if mode == "drawdown" else np.maximum(mdd - 0.03, 0))
        assert total.max() > 0


def test_observations():
    m = VecMarket(B=5, seed=5)
    obs = m.reset()
    assert obs.shape == (5, 14) and m.obs_predator().shape == (5, 13)
    prices = [m.S.copy()]
    for _ in range(12):
        obs, *_ = m.step(np.ones(5), np.ones(5))
        prices.append(m.S.copy())
    returns = np.diff(prices, axis=0) / np.array(prices[:-1])
    assert np.allclose(obs[:, :10], returns[-10:].T / m.sigma)
    index = m.victim_obs_index
    assert np.allclose(obs[:, index["position"]], m.pos_v / m.max_pos)
    assert np.allclose(obs[:, index["drawdown"]], 10 * m.drawdown())
    assert np.allclose(obs[:, index["time"]], 1 - 12 / 120)
    assert np.allclose(m.obs_predator()[:, 10], m.pos_p / m.pred_cap)
    own = VecMarket(B=5, victim_obs="own", seed=5)
    assert own.reset().shape == (5, 4) == (5, own.obs_dim)


def test_same_seed_same_episode():
    def final(seed):
        m = VecMarket(B=20, seed=seed)
        m.reset()
        for _ in range(m.T):
            *_, done = m.step(np.ones(20))
        assert done
        return m.S
    assert np.array_equal(final(7), final(7)) and not np.array_equal(final(7), final(8))


def test_unknown_options_are_refused():
    for bad in ({"clearing": "x"}, {"victim_obs": "x"}, {"cost_mode": "x"}):
        try:
            VecMarket(**bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} was accepted")


if __name__ == "__main__":
    run_tests(globals())
