"""Figure 5.13: caution frontier. Numbers from EXPERIMENTS.md (E15-E46)."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

MIX_ALONE = [("d 0.006", 2438, 3391),
             ("d 0.008", 2603, 3839),
             ("d 0.010", 2919, 4742),
             ("d 0.015", 3756, 5799),
             ("d 0.018", 4235, 5615),
             ("d 0.023", 4984, 7240),
             ("d 0.025", 5267, 7099, (-4, -16))]
MIX_COTRAINED = [("E24 plain", 4914, 5158),
                 ("E32", 3673, 3989),
                 ("E35 recipe", 2887, 1448),
                 ("recipe, d 0.015", 2203, 2255),
                 ("recipe, d 0.05", 4410, 3033)]
PER_ALONE = [("d 0.006", 2421, 4100),
             ("d 0.010", 2928, 6034),
             ("d 0.018", 4228, 8067),
             ("d 0.025", 5275, 9565)]
PER_COTRAINED = [("E35 recipe", 2887, 3509),
                 ("recipe, d 0.015", 2204, 3173),
                 ("recipe, d 0.05", 4373, 5656)]


def panel(ax, alone, cotrained, title):
    alone = sorted(alone, key=lambda r: r[1])
    ax.plot([r[1] for r in alone], [r[2] for r in alone], color=BLUE, lw=2, zorder=2)
    ax.scatter([r[1] for r in alone], [r[2] for r in alone], s=48, color=BLUE, edgecolor="white", lw=2, zorder=3,
               label="trained alone (tighter budget)")
    ax.scatter([r[1] for r in cotrained], [r[2] for r in cotrained], s=64, marker="D", color=ORANGE,
               edgecolor="white", lw=2, zorder=4, label="co-trained with the predator")
    for name, x, y, *offset in alone:
        ax.annotate(name, (x, y), xytext=offset[0] if offset else (-8, 8), textcoords="offset points", fontsize=8,
                    color=INK2, ha="right")
    for name, x, y in cotrained:
        ax.annotate(name, (x, y), xytext=(7, -12), textcoords="offset points", fontsize=8, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel("calm-market profit of the victim (no predator)", fontsize=9, color=INK2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="figures/2026-12-08_caution_frontier/caution_frontier.png")
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    panel(axes[0], MIX_ALONE, MIX_COTRAINED, "Hidden mix of five victims")
    panel(axes[1], PER_ALONE, PER_COTRAINED, "One known victim (mean over five)")
    axes[0].set_ylabel("taken by a fresh best response (transfer)", fontsize=9, color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    top = max(r[2] for rows in (MIX_ALONE, MIX_COTRAINED, PER_ALONE, PER_COTRAINED) for r in rows)
    axes[0].set_ylim(0, top * 1.08)
    for ax in axes:
        ax.set_xlim(2000, 5600)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"saved {out} and .pdf")


if __name__ == "__main__":
    main()
