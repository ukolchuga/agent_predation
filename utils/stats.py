"""Numbers shared by the analysis scripts: transfer, calm profit, rank correlation, bootstrap intervals."""
import json

import numpy as np

from .run_io import RUNS_DIR


def payments_of(run: str) -> list[dict]:
    """payments.json of every seed of a predator run."""
    return [json.loads((d / "payments.json").read_text()) for d in sorted((RUNS_DIR / run).glob("seed*"))]


def transfer_of(run: str) -> np.ndarray:
    """Money the victim pays the predator per episode, one value per predator seed."""
    victims = [p["trained predator"]["victim"] for p in payments_of(run)]
    return np.array([-(v["predator"] + v.get("shared price", 0.0)) for v in victims])


def calm_pnl(run: str) -> np.ndarray:
    """Victim's profit without a predator in the same episodes, one value per predator seed."""
    return np.array([sum(p["no predator"]["victim"].values()) for p in payments_of(run)])


def spearman(x, y) -> float:
    """Rank correlation; ties are not averaged."""
    def ranks(v):
        return np.argsort(np.argsort(v))
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def bootstrap_ci(statistic, groups: list[np.ndarray], samples: int = 20_000, seed: int = 0) -> tuple:
    """-> (value, low, high), 95 % percentile interval; the rows of every group are resampled independently.

    statistic takes the groups with shape (..., rows, columns) and works on the second last axis."""
    rng = np.random.default_rng(seed)
    resampled = [g[rng.integers(0, len(g), (samples, len(g)))] for g in groups]
    low, high = np.percentile(statistic(*resampled), [2.5, 97.5])
    return float(statistic(*groups)), float(low), float(high)
