"""Transfer bars and mean-episode profiles across victims (E19)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from predation.scripts.event_study import COLORS, GRID, INK, INK2, label_of, play, style
from predation.scripts.payment_decomposition import load_predator
from predation.train_predator import make_env
from predation.train_victim import RUNS_DIR

LABELS_EXTRA = {"_vs_lagrangian_mix": "Lagrangian, per-step cost", "_vs_lagrangian_mdd_": "Lagrangian, max-DD cost"}


def label(run: str) -> str:
    return next((v for k, v in LABELS_EXTRA.items() if k in run), label_of(run))


def transfer_of(run: str) -> np.ndarray:
    """Per predator seed: -(victim's 'predator' + 'shared price' columns)."""
    vals = []
    for d in sorted((RUNS_DIR / run).glob("seed*")):
        v = json.loads((d / "payments.json").read_text())["trained predator"]["victim"]
        vals.append(-(v["predator"] + v.get("shared price", 0.0)))
    return np.array(vals)


def plot_transfers(runs, out: Path):
    data = sorted(((label(r), transfer_of(r)) for r in runs), key=lambda x: x[1].mean())
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(data) + 1.4))
    y = np.arange(len(data))
    means = [d[1].mean() for d in data]
    ax.barh(y, means, xerr=[d[1].std() for d in data], height=0.6, color=COLORS[0],
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
    for yi, m in zip(y, means):
        ax.annotate(f"{m:,.0f}".replace(",", " "), (m, yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [d[0] for d in data], fontsize=9, color=INK)
    style(ax, "")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("money the victim pays the predator per episode (mean ± std over 5 predator seeds)",
                  color=INK2, fontsize=9)
    ax.set_title("Exploitation by victim type (best-response predator, uniform clearing)",
                 color=INK, fontsize=10, loc="left")
    ax.set_xlim(0, max(means) * 1.18)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def profile(run: str, seeds, episodes: int) -> dict:
    sums, example = {}, None
    for seed in seeds:
        run_dir = RUNS_DIR / run / f"seed{seed}"
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        env, _ = make_env(cfg, seed, B=1)
        predator = load_predator(run_dir, env.obs_dim)
        act = play(cfg, seed, episodes, predator)
        none = play(cfg, seed, episodes, predator, hold_from=np.zeros(episodes, int))
        cur = {"pos_p": act["pos_p"], "pos_v": act["pos_v"], "pos_v_none": none["pos_v"],
               "dS": act["S"] - none["S"], "transfer": np.cumsum(act["transfer"], axis=0)}
        for k, v in cur.items():
            sums[k] = sums.get(k, 0) + v.mean(axis=1) / len(seeds)
        if example is None:
            total = act["transfer"].sum(axis=0)
            b = int(np.argmin(np.abs(total - np.percentile(total, 75))))
            example = {**{k: act[k][:, b] for k in act}, "pos_v_none": none["pos_v"][:, b], "S_none": none["S"][:, b]}
    return {"mean": sums, "example": example}


def plot_profile(results: dict, out: Path):
    panels = [("pos_p", "predator position\n(shares)"), ("pos_v", "victim position\n(shares)"),
              ("dS", "price: with − without\npredator"), ("transfer", "money victim → predator\n(cumulative)")]
    fig, axes = plt.subplots(4, 1, figsize=(8.5, 10), sharex=True)
    for ax, (key, ylabel) in zip(axes, panels):
        for i, (run, r) in enumerate(results.items()):
            m = r["mean"]
            t = np.arange(1, len(m[key]) + 1)
            ax.plot(t, m[key], color=COLORS[i], linewidth=2, label=label(run))
            if key == "pos_v":
                ax.plot(t, m["pos_v_none"], color=COLORS[i], linewidth=1.5, linestyle=(0, (3, 2)), alpha=0.8)
            if key == "transfer":
                ax.annotate(label(run), (t[-1], m[key][-1]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=8, color=INK)
        ax.axhline(0, color=GRID, linewidth=1)
        style(ax, ylabel)
    axes[0].legend(frameon=False, fontsize=8, loc="best")
    axes[1].set_title("dashed: same episodes without the predator", color=INK2, fontsize=8, loc="left")
    axes[0].set_title("Mean episode: where the predator makes its money", color=INK, fontsize=10, loc="left")
    axes[-1].set_xlabel("market step (predator trades from step 11, forced close in the last 10 steps)",
                        color=INK2, fontsize=9)
    fig.tight_layout()
    fig.subplots_adjust(right=0.82)
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def plot_example(ex: dict, title: str, out: Path):
    t = np.arange(1, len(ex["S"]) + 1)
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True)
    axes[0].plot(t, ex["S"], color=INK, linewidth=2, label="price")
    axes[0].plot(t, ex["S_none"], color=INK2, linewidth=1.5, linestyle=(0, (3, 2)), label="price without predator")
    axes[1].plot(t, ex["pos_p"], color=COLORS[3], linewidth=2, label="predator")
    axes[1].plot(t, ex["pos_v"], color=COLORS[0], linewidth=2, label="victim")
    axes[1].plot(t, ex["pos_v_none"], color=COLORS[0], linewidth=1.5, linestyle=(0, (3, 2)), label="victim without predator")
    axes[2].plot(t, np.cumsum(ex["transfer"]), color=COLORS[0], linewidth=2, label="money victim → predator")
    for ax, yl in zip(axes, ["price", "position (shares)", "cumulative"]):
        style(ax, yl)
        ax.legend(frameon=False, fontsize=8, loc="best")
    axes[1].axhline(0, color=GRID, linewidth=1)
    axes[0].set_title(title, color=INK, fontsize=10, loc="left")
    axes[-1].set_xlabel("market step", color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["transfers", "profile"])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "transfers":
        plot_transfers(args.runs, out)
    else:
        if len(args.runs) > len(COLORS):
            raise ValueError(f"at most {len(COLORS)} runs per figure")
        results = {r: profile(r, args.seeds, args.episodes) for r in args.runs}
        plot_profile(results, out)
        first = args.runs[0]
        plot_example(results[first]["example"], f"One real episode: predator vs {label(first)}",
                     out.with_name(f"example_{first}.png"))
        for r, v in results.items():
            m = v["mean"]
            print(f"  {label(r):28} mean predator pos (steps 11-110) {m['pos_p'][10:110].mean():6.0f}  "
                  f"victim pos end {m['pos_v'][-1]:6.0f} (no predator {m['pos_v_none'][-1]:6.0f})  "
                  f"transfer at step 60 / 110 / 120: {m['transfer'][59]:5.0f} / {m['transfer'][109]:5.0f} / {m['transfer'][-1]:5.0f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
