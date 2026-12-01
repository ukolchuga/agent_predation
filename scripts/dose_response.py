"""Transfer and calm PnL vs constraint tightness (E21/E22)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from predation.scripts.compare_victims import transfer_of
from predation.scripts.event_study import INK, INK2, style
from predation.train_victim import RUNS_DIR

SHIELD = [(8, "predator_vs_shield_08_mix_uc"), (10, "predator_vs_shield_10_mix_uc"),
          (12, "predator_vs_shield_12_mix_uc"), (15, "predator_vs_shield_15_mix_uc"),
          (20, "predator_vs_shield_20_mix_uc")]
BUDGET = [(0.015, "predator_vs_lagrangian_mdd_b015_mix_uc"), (0.025, "predator_vs_lagrangian_mdd_mix_uc"),
          (0.05, "predator_vs_lagrangian_mdd_b05_mix_uc"), (0.1, "predator_vs_lagrangian_mdd_b1_mix_uc")]
CONTROL = "predator_vs_unconstrained_mix_uc"
COLOR = {"shield": "#1baf7a", "lagrangian": "#2a78d6"}


def calm_pnl(run: str) -> np.ndarray:
    return np.array([sum(json.loads((d / "payments.json").read_text())["no predator"]["victim"].values())
                     for d in sorted((RUNS_DIR / run).glob("seed*"))])


def panel(ax, levels, color, xlabel, control):
    xs = np.arange(len(levels))
    tr = [transfer_of(run) for _, run in levels]
    calm = [calm_pnl(run).mean() for _, run in levels]
    for x, t in zip(xs, tr):
        ax.plot(np.full(len(t), x), t, "o", color=color, alpha=0.35, markersize=5, markeredgewidth=0)
    ax.plot(xs, [t.mean() for t in tr], "-o", color=color, linewidth=2, markersize=8,
            markeredgecolor="#fcfcfb", markeredgewidth=2, label="taken by the predator (transfer)")
    ax.plot(xs, calm, "--", color=INK2, linewidth=1.5, label="victim's PnL without predator")
    ax.axhline(control, color=INK2, linewidth=1, linestyle=":", label="transfer from the unconstrained victim")
    ax.set_xticks(xs, [str(l) for l, _ in levels])
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    return [{"level": l, "run": run, "transfer": t.mean(), "transfer_seeds": t.tolist(), "calm_pnl": c}
            for (l, run), t, c in zip(levels, tr, calm)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="figure path (.png); json next to it")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    control = float(transfer_of(CONTROL).mean())

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    res = {"control_transfer": control,
           "shield": panel(a, SHIELD, COLOR["shield"], "shield: stop at drawdown (%)  ← tighter | looser →", control),
           "lagrangian": panel(b, BUDGET, COLOR["lagrangian"], "Lagrangian: max-DD cost budget  ← tighter | looser →",
                               control)}
    style(a, "money per episode")
    style(b, "")
    a.set_title("Shield (hard constraint)", color=INK, fontsize=10, loc="left")
    b.set_title("PPO-Lagrangian (soft constraint)", color=INK, fontsize=10, loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Exploitation vs tightness of the constraint (predator against a hidden mix of 5 victim seeds)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(res, f, indent=1)
    for k in ["shield", "lagrangian"]:
        for r in res[k]:
            print(f"{k:10} {r['level']:>6}: transfer {r['transfer']:7.0f}, calm PnL {r['calm_pnl']:7.0f}")
    print(f"control (unconstrained) transfer {control:.0f}\nsaved {out}")


if __name__ == "__main__":
    main()
