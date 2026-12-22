"""Learning curves from log.csv and the common figure style."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def style(ax, ylabel: str):
    """Common look of the thesis figures."""
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def _four_panels(log_csv: str, panels: list, lw: float) -> tuple:
    """2x2 grid, one log.csv column per panel -> (fig, axes, rows, column getter, iterations)."""
    with open(log_csv) as f:
        rows = list(csv.DictReader(f))

    def col(key: str) -> list:
        return [float(r[key]) for r in rows]

    it = col("iteration")
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for a, (key, label) in zip(ax.flat, panels, strict=True):
        a.plot(it, col(key), lw=lw)
        a.set_title(label, fontsize=10)
        a.grid(alpha=0.3)
    return fig, ax, rows, col, it


def _save(fig, ax, title: str, out_png: str):
    for a in ax[1]:
        a.set_xlabel("iteration")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def plot_training(log_csv: str, out_png: str, title: str = "", cost_budget: float | None = None):
    fig, ax, rows, col, it = _four_panels(log_csv, [
        ("pnl_mean", "victim PnL per episode"), ("mean_frac", "mean position / max_pos"),
        ("ep_cost", "episode cost"), ("std", "policy std")], lw=1.5)
    ax[0, 1].set_ylim(0, 1.02)
    if cost_budget is not None:
        ax[1, 0].axhline(cost_budget, color="k", ls="--", lw=1, label="budget")
        ax[1, 0].legend(loc="upper left", fontsize=8)
    if "lagrange" in rows[0]:
        lam_ax = ax[1, 0].twinx()
        lam_ax.plot(it, col("lagrange"), color="tab:red", lw=1.2)
        lam_ax.set_ylabel("lambda", color="tab:red")
        ax[1, 0].set_title("episode cost (blue) and lambda (red)", fontsize=10)
    _save(fig, ax, title, out_png)


def plot_predator_training(log_csv: str, out_png: str, title: str = ""):
    fig, ax, rows, col, it = _four_panels(log_csv, [
        ("pred_pnl", "predator PnL per episode"), ("victim_pnl", "victim PnL per episode"),
        ("victim_mdd", "victim max drawdown (blue), shield stop rate (red)"), ("std", "predator policy std")], lw=1.2)
    ax[0, 0].axhline(0, color="k", lw=0.8)
    stop_ax = ax[1, 0].twinx()
    stop_ax.plot(it, col("victim_stopped"), color="tab:red", lw=1.0)
    stop_ax.set_ylim(0, 1.02)
    _save(fig, ax, title, out_png)


def plot_cotraining(log_csv: str, out_png: str, title: str = "", cost_budget: float | None = None):
    fig, ax, rows, col, it = _four_panels(log_csv, [
        ("pred_pnl", "predator PnL per episode (drift-neutral)"), ("victim_pnl", "victim PnL per episode"),
        ("victim_cost", "victim episode cost (blue) and lambda (red)"),
        ("victim_frac", "victim mean position / max_pos")], lw=1.2)
    ax[0, 0].axhline(0, color="k", lw=0.8)
    ax[1, 1].set_ylim(0, 1.02)
    if cost_budget is not None:
        ax[1, 0].axhline(cost_budget, color="k", ls="--", lw=1)
    lam_ax = ax[1, 0].twinx()
    lam_ax.plot(it, col("lagrange"), color="tab:red", lw=1.0)
    _save(fig, ax, title, out_png)
