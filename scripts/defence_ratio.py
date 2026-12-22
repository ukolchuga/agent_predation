"""Per-victim defence of co-trained victims against victims trained alone, with bootstrap intervals (E52-E54).

Every victim is one point (calm profit, transfer to its own best-response predators, mean over their seeds). The
caution frontier is the line through the mean points of two groups trained alone, with a tight and with the normal
budget. Defence ratio = frontier at the calm profit of the co-trained victims / their transfer; above 1 they lose
less than equally profitable victims that are only more cautious. The intervals resample victims.
"""
import argparse
import re

import numpy as np

from ..utils.run_io import RUNS_DIR
from ..utils.stats import bootstrap_ci, calm_pnl, transfer_of

COTRAINED = ["cotrain_lagrangian_mdd_std05_ent_long", "cotrain_lagrangian_mdd_std05_ent_long_rep"]
CAUTIOUS = ["victim_lagrangian_mdd_b010", "victim_lagrangian_mdd_b010_rep"]
ALONE = ["victim_lagrangian_mdd", "victim_lagrangian_mdd_rep"]


def points(victim_runs: list[str]) -> np.ndarray:
    """-> (victims, 2): calm profit and transfer of every victim that has its own predators."""
    rows = []
    for run in victim_runs:
        pattern = re.compile(rf"predator_vs_{re.escape(run)}_seed(\d+)_uc")
        seeds = sorted(int(m[1]) for m in map(pattern.fullmatch, (d.name for d in RUNS_DIR.iterdir())) if m)
        if not seeds:
            raise FileNotFoundError(f"no predator_vs_{run}_seed<N>_uc in {RUNS_DIR}")
        names = [f"predator_vs_{run}_seed{s}_uc" for s in seeds]
        rows += [(calm_pnl(name).mean(), transfer_of(name).mean()) for name in names]
    return np.array(rows)


def defence_ratio(cotrained, cautious, alone):
    """Groups (..., victims, 2) -> frontier at the co-trained calm profit / co-trained transfer."""
    (calm, transfer), (calm_lo, transfer_lo), (calm_hi, transfer_hi) = (
        np.moveaxis(g.mean(-2), -1, 0) for g in (cotrained, cautious, alone))
    slope = (transfer_hi - transfer_lo) / (calm_hi - calm_lo)
    return (transfer_lo + slope * (calm - calm_lo)) / transfer


def mean_column(column: int):
    return lambda rows: rows[..., column].mean(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cotrained", nargs="+", default=COTRAINED, help="co-trained victim runs, pooled")
    parser.add_argument("--cautious", nargs="+", default=CAUTIOUS, help="trained alone with a tight budget")
    parser.add_argument("--alone", nargs="+", default=ALONE, help="trained alone with the normal budget")
    parser.add_argument("--baseline", nargs="+", help="same victims under another method: adds paired differences")
    args = parser.parse_args()

    groups = {name: points(getattr(args, name)) for name in ("cotrained", "cautious", "alone")}
    print(f"{'group':10} {'victims':>7} {'calm':>7} {'transfer':>9}   transfer per victim")
    for name, rows in groups.items():
        print(f"{name:10} {len(rows):7d} {rows[:, 0].mean():7.0f} {rows[:, 1].mean():9.0f}   "
              + " ".join(f"{t:.0f}" for t in rows[:, 1]))
    value, low, high = bootstrap_ci(defence_ratio, list(groups.values()))
    print(f"defence ratio {value:.2f}, 95 % CI [{low:.2f}, {high:.2f}]")
    if args.baseline:
        difference = groups["cotrained"] - points(args.baseline)
        for column, name in enumerate(["calm profit", "transfer"]):
            value, low, high = bootstrap_ci(mean_column(column), [difference])
            print(f"{name} - baseline: {value:+.0f}, 95 % CI [{low:+.0f}, {high:+.0f}]")


if __name__ == "__main__":
    main()
