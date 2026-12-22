"""Predator's side of the market: warm-up, forced close, drift-neutral reward, counterfactual victims, mix."""
import numpy as np

from predation.envs import PredatorEnv, VecMarket, VictimMix
from predation.tests.helpers import constant, quiet_market, run_tests


def play(env: PredatorEnv, action: float) -> np.ndarray:
    """Constant predator action for one episode -> summed predator reward (B,)."""
    env.reset()
    total = np.zeros(env.B)
    for _ in range(env.T):
        _, reward, _, _, done = env.step(np.full(env.B, action))
        total += reward
    assert done
    return total


def test_victim_trades_alone_in_the_warmup():
    env = PredatorEnv(VecMarket(B=8), constant(1.0), warmup=10)
    env.reset()
    assert env.T == 110 and env.market.t == 10
    assert np.allclose(env.market.pos_v, env.market.max_pos) and np.allclose(env.market.pos_p, 0)


def test_forced_close_ends_flat():
    for mode in ("position", "trade"):
        for action in (-1.0, 1.0):
            env = PredatorEnv(VecMarket(B=8, clearing="uniform"), constant(0.0), action_mode=mode, close_steps=10)
            play(env, action)
            assert np.allclose(env.market.pos_p, 0)


def test_position_action_is_a_target():
    env = PredatorEnv(VecMarket(B=8, clearing="uniform"), constant(0.0), action_mode="position")
    env.reset()
    for _ in range(3):
        env.step(np.full(8, 0.2))
    assert np.allclose(env.market.pos_p, 0.2 * env.market.pred_cap)


def test_rewards_add_up_to_the_pnl():
    for neutral in (True, False):
        env = PredatorEnv(VecMarket(B=64, clearing="uniform", seed=1), constant(0.5), drift_neutral=neutral,
                          action_mode="position", close_steps=10)
        total = play(env, 1.0)
        assert np.allclose(total * env.market.cash0, env.pnl())
        assert np.allclose(env.raw_pnl() - env.pnl(), env.drift_carry if neutral else 0)
    assert env.drift_carry.min() > 5_000


def test_no_profit_from_a_victim_that_does_not_trade():
    """Proposition of the thesis at its simplest: without victim flow the predator's round trip earns 0."""
    env = PredatorEnv(quiet_market(), constant(-1.0), action_mode="position", close_steps=10)
    play(env, -1.0)
    assert np.allclose(env.pnl(), 0, atol=1e-6)


def test_statue_keeps_its_position():
    env = PredatorEnv(VecMarket(B=16, seed=2), lambda obs: np.sin(100 * obs[:, 0]), statue=True)
    env.reset()
    held = env.market.pos_v.copy()
    for _ in range(env.T):
        env.step(-np.ones(16))
        assert np.allclose(env.market.pos_v, held)


def test_dd_blind_hides_equity_and_drawdown_only():
    seen = []

    def spy(obs):
        seen.append(obs.copy())
        return np.ones(len(obs))

    env = PredatorEnv(VecMarket(B=16, seed=3), spy, dd_blind=True)
    env.reset()
    for _ in range(20):
        env.step(-np.ones(16))
    index = env.market.victim_obs_index
    own = [index["equity"], index["drawdown"]]
    assert all((obs[:, own] == 0).all() for obs in seen[env.warmup:])
    assert any((obs[:, own] != 0).any() for obs in seen[1:env.warmup])
    assert all((obs[:, index["position"]] > 0).all() for obs in seen[1:])


def test_mix_keeps_one_hidden_victim_per_episode():
    mix = VictimMix([constant(-1.0), constant(0.0), constant(1.0)], seed=0)
    env = PredatorEnv(VecMarket(B=3_000, T=30, seed=0), mix)
    env.reset()
    which = mix.which.copy()
    assert np.allclose(np.bincount(which) / 3_000, 1 / 3, atol=0.03)
    for _ in range(env.T):
        env.step(np.zeros(3_000))
    assert np.array_equal(which, mix.which)
    assert np.allclose(env.market.frac(), which / 2)
    env.reset()
    assert not np.array_equal(which, mix.which)


if __name__ == "__main__":
    run_tests(globals())
