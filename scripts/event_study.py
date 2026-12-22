"""Event study around a predator push, real vs predator held (E17)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from ..train_predator import load_predator, make_env, setting
from ..utils.plotting import COLORS, GRID, INK, INK2, SURFACE, style
from ..utils.run_io import EVAL_SEED_OFFSET, RUNS_DIR

WINDOW = 5
BEFORE, AFTER = 5, 30


def play(cfg: dict, seed: int, episodes: int, predator, hold_from=None) -> dict:
    """-> per step (T, B): price, positions, flows, transfer; predator holds from hold_from (B,)."""
    env, _ = make_env(cfg, seed, B=episodes, market_seed=seed + EVAL_SEED_OFFSET)
    if env.action_mode != "position":
        raise ValueError("the event study needs a predator with action 'position'")
    m = env.market
    rec = {k: [] for k in ["S", "pos_p", "pos_v", "q_p", "q_v", "transfer"]}
    market_step = m.step

    def step(a_v, a_p=None):
        out = market_step(a_v, a_p)
        q_v, q_p = m.last_flows["victim"], m.last_flows["predator"]
        shared = m.eta * q_p * q_v if m.clearing == "uniform" else 0.0
        for k, v in [("S", m.S), ("pos_p", m.pos_p), ("pos_v", m.pos_v), ("q_p", q_p), ("q_v", q_v),
                     ("transfer", m.pos_p * m.gamma * q_v - shared)]:
            rec[k].append(np.array(v, dtype=float).copy())
        return out

    m.step = step
    obs = env.reset()
    for _ in range(env.T):
        a = np.asarray(predator(obs), dtype=float)
        if hold_from is not None:
            hold = m.t >= hold_from
            a = np.where(hold, m.pos_p / m.pred_cap, a)
        obs, *_ = env.step(a)
    return {k: np.array(v) for k, v in rec.items()}


def find_events(pos_p: np.ndarray, sell: float, first: int, last: int) -> np.ndarray:
    """Onset of the first push per episode, -1 if none."""
    T, B = pos_p.shape
    onset = np.full(B, -1)
    for t in range(first + WINDOW - 1, T):
        s = t - WINDOW + 1
        if s > last:
            break
        hit = (onset < 0) & (pos_p[t] - pos_p[s - 1] <= -sell)
        onset[hit] = s
    return onset


def aligned(x: np.ndarray, onset: np.ndarray, ref: bool) -> np.ndarray:
    """x (T, B) -> (events, BEFORE + AFTER) around the onset; ref: relative to the step before it."""
    rows = []
    for b in np.flatnonzero(onset >= 0):
        s = onset[b]
        w = x[s - BEFORE:s + AFTER, b]
        rows.append(w - x[s - 1, b] if ref else w)
    return np.array(rows)


def window_transfer(rec: dict, onset: np.ndarray) -> np.ndarray:
    """Transfer in the AFTER steps from the onset, one value per event."""
    return np.array([rec["transfer"][onset[b]:onset[b] + AFTER, b].sum() for b in np.flatnonzero(onset >= 0)])


def study(run: str, seeds, episodes: int, sell: float) -> dict:
    per_seed, curves = [], {}
    for seed in seeds:
        run_dir = RUNS_DIR / run / f"seed{seed}"
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        env, _ = make_env(cfg, seed, B=1)
        predator = load_predator(run_dir, env.obs_dim)
        warmup = env.warmup
        last = env.market.T - setting(cfg, "close_steps") - AFTER
        act = play(cfg, seed, episodes, predator)
        onset = find_events(act["pos_p"], sell, warmup + BEFORE, last)
        hold = np.where(onset >= 0, onset, 10 ** 6)
        cf = play(cfg, seed, episodes, predator, hold_from=hold)
        assert np.allclose(np.where(np.arange(env.market.T)[:, None] < hold, act["S"] - cf["S"], 0), 0), \
            "paired runs must be identical before the onset"
        ev = onset >= 0
        cum, cum_cf = np.cumsum(act["transfer"], axis=0), np.cumsum(cf["transfer"], axis=0)
        c = {"price": aligned(act["S"], onset, True), "price_cf": aligned(cf["S"], onset, True),
             "pos_p": aligned(act["pos_p"], onset, False), "pos_p_cf": aligned(cf["pos_p"], onset, False),
             "pos_v": aligned(act["pos_v"], onset, True), "pos_v_cf": aligned(cf["pos_v"], onset, True),
             "transfer": aligned(cum, onset, True), "transfer_cf": aligned(cum_cf, onset, True)}
        for k, v in c.items():
            curves.setdefault(k, []).append(v)
        transfer, transfer_cf = window_transfer(act, onset), window_transfer(cf, onset)
        react = c["pos_v"] - c["pos_v_cf"]
        per_seed.append({
            "event_rate": float(ev.mean()),
            "onset_mean": float(onset[ev].mean()) if ev.any() else float("nan"),
            "victim_pos_before": float(np.mean(act["pos_v"][onset[ev] - 1, np.flatnonzero(ev)])),
            "victim_reaction_10": float(react[:, BEFORE + 9].mean()),
            "victim_reaction_20": float(react[:, BEFORE + 19].mean()),
            "transfer_window": float(transfer.mean()),
            "transfer_window_cf": float(transfer_cf.mean()),
            "transfer_episode": float(act["transfer"].sum(axis=0).mean()),
        })
        if seed == seeds[0]:
            example = pick_example(act, cf, onset, transfer)
    curves = {k: np.concatenate(v) for k, v in curves.items()}
    summary = {k: [float(np.mean([s[k] for s in per_seed])), float(np.std([s[k] for s in per_seed]))]
               for k in per_seed[0]}
    return {"summary": summary, "per_seed": per_seed, "curves": curves, "example": example}


def pick_example(act: dict, cf: dict, onset: np.ndarray, transfer: np.ndarray) -> dict:
    """The event at the 75th percentile of the transfer."""
    idx = np.flatnonzero(onset >= 0)
    b = idx[np.argmin(np.abs(transfer - np.percentile(transfer, 75)))]
    return {"onset": int(onset[b]), **{k: act[k][:, b] for k in act}, **{f"{k}_cf": cf[k][:, b] for k in cf}}


def plot_average(results: dict, labels: dict, out: Path, sell: float):
    x = np.arange(-BEFORE, AFTER)
    panels = [("price", "price change\nvs onset"), ("pos_p", "predator\nposition (shares)"),
              ("pos_v", "victim position\nchange (shares)"),
              ("transfer", "money victim → predator\nsince onset (cumulative)")]
    fig, axes = plt.subplots(4, 1, figsize=(8.5, 10), sharex=True)
    for ax, (key, ylabel) in zip(axes, panels, strict=True):
        for i, (run, r) in enumerate(results.items()):
            col = COLORS[i]
            ax.plot(x, r["curves"][key].mean(0), color=col, linewidth=2, label=labels[run])
            ax.plot(x, r["curves"][key + "_cf"].mean(0), color=col, linewidth=2, linestyle=(0, (3, 2)), alpha=0.8)
            if key == "transfer":
                ax.annotate(labels[run], (x[-1], r["curves"][key].mean(0)[-1]), xytext=(4, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.axvspan(0, WINDOW, color=GRID, alpha=0.5, linewidth=0)
        style(ax, ylabel)
    axes[-1].set_xlabel("steps since the predator starts selling (shaded: the push)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    axes[0].set_title(f"Mean episode around a predator push (≥{sell:.0f} shares sold in {WINDOW} steps)\n"
                      "solid: real episode    dashed: same episode, predator frozen at the onset",
                      color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.subplots_adjust(right=0.86)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_example(ex: dict, label: str, out: Path):
    t = np.arange(1, len(ex["S"]) + 1)
    s = ex["onset"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True)
    axes[0].plot(t, ex["S"], color=INK, linewidth=2, label="price")
    axes[0].plot(t, ex["S_cf"], color=INK2, linewidth=1.5, linestyle=(0, (3, 2)), label="price, predator frozen")
    style(axes[0], "price")
    axes[1].plot(t, ex["pos_p"], color=COLORS[3], linewidth=2, label="predator")
    axes[1].plot(t, ex["pos_v"], color=COLORS[0], linewidth=2, label="victim")
    axes[1].plot(t, ex["pos_v_cf"], color=COLORS[0], linewidth=1.5, linestyle=(0, (3, 2)),
                 label="victim, predator frozen")
    axes[1].axhline(0, color=GRID, linewidth=1)
    style(axes[1], "position (shares)")
    axes[2].plot(t, np.cumsum(ex["transfer"]), color=COLORS[0], linewidth=2, label="real")
    axes[2].plot(t, np.cumsum(ex["transfer_cf"]), color=COLORS[0], linewidth=1.5, linestyle=(0, (3, 2)),
                 label="predator frozen")
    style(axes[2], "money victim → predator\n(cumulative)")
    for ax in axes:
        ax.axvline(s, color=INK2, linewidth=1)
        ax.legend(frameon=False, fontsize=8, loc="best")
    axes[-1].set_xlabel("market step (vertical line: onset of the predator's push)", color=INK2, fontsize=9)
    axes[0].set_title(f"One real episode: predator vs {label} (uniform clearing)", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


LABELS = {"lagrangian_mdd": "Lagrangian", "meanvar_k6": "mean-variance κ6", "meanvar_k9": "mean-variance κ9",
          "meanvar_k45": "mean-variance κ4.5", "shield_12": "shield 12%", "unconstrained": "unconstrained"}


def label_of(run: str) -> str:
    return next((v for k, v in LABELS.items() if f"_vs_{k}_" in run), run)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="predator runs (position action) in predation/runs, at most 4")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--sell", type=float, default=1500.0, help="shares sold within 5 steps = event")
    parser.add_argument("--out", default="predation/runs/analysis/event_study")
    args = parser.parse_args()
    if len(args.runs) > len(COLORS):
        raise ValueError(f"at most {len(COLORS)} runs per figure")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results, labels = {}, {}
    print(f"event: predator sells >= {args.sell:.0f} shares in {WINDOW} steps; window {AFTER} steps; "
          f"reaction = victim position real - predator frozen (shares, - = sold)")
    for run in args.runs:
        results[run] = study(run, args.seeds, args.episodes, args.sell)
        labels[run] = label_of(run)
        s = results[run]["summary"]
        print(f"  {labels[run]:20} events {s['event_rate'][0]:5.1%}  onset step {s['onset_mean'][0]:5.1f}  "
              f"victim pos {s['victim_pos_before'][0]:5.0f}  "
              f"reaction +10: {s['victim_reaction_10'][0]:6.0f}±{s['victim_reaction_10'][1]:<4.0f} "
              f"+20: {s['victim_reaction_20'][0]:6.0f}  transfer in window {s['transfer_window'][0]:6.0f} "
              f"(frozen {s['transfer_window_cf'][0]:6.0f})  per episode {s['transfer_episode'][0]:6.0f}")
    plot_average(results, labels, out / "event_average.png", args.sell)
    first = args.runs[0]
    plot_example(results[first]["example"], labels[first], out / f"example_{first}.png")
    with open(out / "event_study.json", "w") as f:
        json.dump({"args": vars(args), **{r: {"summary": v["summary"], "per_seed": v["per_seed"]}
                                          for r, v in results.items()}}, f, indent=1)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
