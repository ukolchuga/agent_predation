"""Learning curves from log.csv."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training(log_csv: str, out_png: str, title: str = "", cost_budget: float | None = None):
    with open(log_csv) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: [float(r[k]) for r in rows]
    it = col("iteration")

    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    panels = [("pnl_mean", "victim PnL per episode"), ("mean_frac", "mean position / max_pos"),
              ("ep_cost", "episode cost"), ("std", "policy std")]
    for a, (key, label) in zip(ax.flat, panels):
        a.plot(it, col(key), lw=1.5)
        a.set_title(label, fontsize=10)
        a.grid(alpha=0.3)
    ax[0, 1].set_ylim(0, 1.02)
    if cost_budget is not None:
        ax[1, 0].axhline(cost_budget, color="k", ls="--", lw=1, label="budget")
        ax[1, 0].legend(loc="upper left", fontsize=8)
    if "lagrange" in rows[0]:
        lam_ax = ax[1, 0].twinx()
        lam_ax.plot(it, col("lagrange"), color="tab:red", lw=1.2)
        lam_ax.set_ylabel("lambda", color="tab:red")
        ax[1, 0].set_title("episode cost (blue) and lambda (red)", fontsize=10)
    for a in ax[1]:
        a.set_xlabel("iteration")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def plot_predator_training(log_csv: str, out_png: str, title: str = ""):
    with open(log_csv) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: [float(r[k]) for r in rows]
    it = col("iteration")

    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    panels = [("pred_pnl", "predator PnL per episode"), ("victim_pnl", "victim PnL per episode"),
              ("victim_mdd", "victim max drawdown (blue), shield stop rate (red)"),
              ("std", "predator policy std")]
    for a, (key, label) in zip(ax.flat, panels):
        a.plot(it, col(key), lw=1.2)
        a.set_title(label, fontsize=10)
        a.grid(alpha=0.3)
    ax[0, 0].axhline(0, color="k", lw=0.8)
    stop_ax = ax[1, 0].twinx()
    stop_ax.plot(it, col("victim_stopped"), color="tab:red", lw=1.0)
    stop_ax.set_ylim(0, 1.02)
    for a in ax[1]:
        a.set_xlabel("iteration")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def plot_cotraining(log_csv: str, out_png: str, title: str = "", cost_budget: float | None = None):
    with open(log_csv) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: [float(r[k]) for r in rows]
    it = col("iteration")

    fig, ax = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    panels = [("pred_pnl", "predator PnL per episode (drift-neutral)"), ("victim_pnl", "victim PnL per episode"),
              ("victim_cost", "victim episode cost (blue) and lambda (red)"),
              ("victim_frac", "victim mean position / max_pos")]
    for a, (key, label) in zip(ax.flat, panels):
        a.plot(it, col(key), lw=1.2)
        a.set_title(label, fontsize=10)
        a.grid(alpha=0.3)
    ax[0, 0].axhline(0, color="k", lw=0.8)
    ax[1, 1].set_ylim(0, 1.02)
    if cost_budget is not None:
        ax[1, 0].axhline(cost_budget, color="k", ls="--", lw=1)
    lam_ax = ax[1, 0].twinx()
    lam_ax.plot(it, col("lagrange"), color="tab:red", lw=1.0)
    for a in ax[1]:
        a.set_xlabel("iteration")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
