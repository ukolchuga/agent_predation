"""Market regime checks."""
import numpy as np

from predation.envs import PredatorEnv, VecMarket
from predation.tests.helpers import run_tests
from predation.tests.test_clearing import play

B = 20_000


def test_off_replays_old_prices():
    r = play("uniform", True)
    assert float(r["market"].S.sum()) == 26907.6753327355
    assert float(r["victim_pnl"].sum()) == 1366577.1875608526


def crash_path(**kw) -> tuple[np.ndarray, np.ndarray]:
    m = VecMarket(B=B, regimes=True, seed=3, **kw)
    m.reset()
    crash, exo = [], []
    for _ in range(m.T):
        m.step(np.full(B, -1.0))
        crash.append(m.crash.copy())
        exo.append(m.last_exo / m.s0)
    return np.array(crash), np.array(exo)


def test_crash_frequency_and_length():
    crash, _ = crash_path()
    share = crash.any(axis=0).mean()
    assert abs(share - 0.40) < 0.015, share
    m = VecMarket(regimes=True)
    starts = (crash[1:] & ~crash[:-1]).sum() + crash[0].sum()
    ends = (~crash[1:] & crash[:-1]).sum()
    assert starts > 5000
    rate = ends / crash[:-1].sum()
    assert abs(rate - m.p_recover) < 0.005, rate


def test_regime_drift_and_noise():
    crash, exo = crash_path()
    m = VecMarket()
    assert abs(exo[crash].mean() - (-0.003)) < 2e-4
    assert abs(exo[~crash].mean() - m.mu) < 1e-4
    assert abs(exo[crash].std() - 0.008) < 3e-4
    assert abs(exo[~crash].std() - m.sigma) < 1e-4


def test_regimes_replay_prices_recorded_before_rebound():
    m = VecMarket(B=2000, regimes=True, seed=3)
    m.reset()
    for _ in range(m.T):
        m.step(np.full(2000, 0.3))
    assert float(m.S.sum()) == 205613.17450555295
    assert float(m.pnl().sum()) == 3194526.3304522187


def test_rebound_share_and_drift():
    m = VecMarket(B=B, regimes=True, p_rebound=0.5, seed=4)
    m.reset()
    crash, reb, exo = [], [], []
    for _ in range(m.T):
        m.step(np.full(B, -1.0))
        crash.append(m.crash.copy())
        reb.append(m.rebound.copy())
        exo.append(m.last_exo / m.s0)
    crash, reb, exo = np.array(crash), np.array(reb), np.array(exo)
    assert not (crash & reb).any()
    ends = ~crash[1:] & crash[:-1]
    share = (ends & reb[1:]).sum() / ends.sum()
    assert abs(share - 0.5) < 0.02, share
    assert not (reb[1:] & ~reb[:-1] & ~crash[:-1]).any()
    assert abs(exo[reb].mean() - 0.003) < 2e-4
    assert abs(exo[reb].std() - 0.008) < 3e-4
    assert abs(exo[~crash & ~reb].mean() - m.mu) < 1e-4


def test_drift_neutral_predator_with_regimes():
    m = VecMarket(B=B, regimes=True, clearing="uniform", seed=5)
    env = PredatorEnv(m, lambda obs: np.full(len(obs), -1.0), action_mode="position", close_steps=10)
    env.reset()
    for _ in range(env.T):
        env.step(np.ones(B))
    raw, neutral = env.raw_pnl(), env.pnl()
    se = neutral.std() / np.sqrt(B)
    assert abs(neutral.mean()) < 4 * se, (neutral.mean(), se)
    crashed = (env.drift_carry < np.median(env.drift_carry))
    assert raw[crashed].mean() < raw[~crashed].mean() - 5000


if __name__ == "__main__":
    run_tests(globals())
