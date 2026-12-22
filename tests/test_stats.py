"""Rank correlation and bootstrap intervals."""
import numpy as np

from predation.scripts.defence_ratio import defence_ratio
from predation.tests.helpers import run_tests
from predation.utils.stats import bootstrap_ci, spearman


def mean_of(rows):
    return rows[..., 0].mean(-1)


def test_spearman():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.isclose(spearman(x, x ** 3), 1) and np.isclose(spearman(x, -x), -1)
    assert np.isclose(spearman([1, 2, 3, 4], [2, 1, 4, 3]), 0.6)


def test_bootstrap_interval_matches_the_normal_one():
    x = np.random.default_rng(0).normal(5, 2, (400, 1))
    value, low, high = bootstrap_ci(mean_of, [x])
    half = 1.96 * x.std() / np.sqrt(400)
    assert np.isclose(value, x.mean())
    assert np.isclose(low, value - half, atol=0.03) and np.isclose(high, value + half, atol=0.03)


def test_bootstrap_is_repeatable_and_resamples_groups_separately():
    a, b = np.arange(10.0)[:, None], np.full((3, 1), 2.0)

    def difference(x, y):
        return mean_of(x) - mean_of(y)

    first = bootstrap_ci(difference, [a, b])
    assert first == bootstrap_ci(difference, [a, b]) and first[0] == 2.5 and first[1] < 2.5 < first[2]


def test_defence_ratio_by_hand():
    """Frontier through (2, 4) and (4, 8) gives 6 at calm profit 3; a transfer of 2 is a ratio of 3."""
    cotrained, cautious, alone = np.array([[2.0, 1.0], [4.0, 3.0]]), np.array([[2.0, 4.0]]), np.array([[4.0, 8.0]])
    assert np.isclose(defence_ratio(cotrained, cautious, alone), 3)
    stacked = defence_ratio(*(np.stack([g, g]) for g in (cotrained, cautious, alone)))
    assert np.allclose(stacked, [3, 3])


if __name__ == "__main__":
    run_tests(globals())
