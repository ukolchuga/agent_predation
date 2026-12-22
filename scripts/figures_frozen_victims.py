"""All figures of the frozen-victim part."""
import argparse
import json
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from ..envs import VecMarket, load_victim
from ..train_predator import load_predator, make_env
from ..utils.plotting import GRID, INK, INK2, SURFACE, style
from ..utils.run_io import RUNS_DIR
from ..utils.stats import payments_of, spearman, transfer_of
from .event_study import play

VICTIMS = {
    "lag_mdd": ("Lagrangian, max-DD cost", "#2a78d6", "victim_lagrangian_mdd",
                "predator_vs_lagrangian_mdd_mix_uc", "predator_vs_lagrangian_mdd_mix"),
    "lag_step": ("Lagrangian, per-step cost", "#eb6834", "victim_lagrangian",
                 "predator_vs_lagrangian_mix_uc", None),
    "shield": ("shield 12%", "#1baf7a", "victim_shield_12",
               "predator_vs_shield_12_mix_uc", "predator_vs_shield_12_mix"),
    "mv6": ("mean-variance κ6", "#eda100", "victim_meanvar_k6",
            "predator_vs_meanvar_k6_mix_uc", "predator_vs_meanvar_k6_mix"),
    "unc": ("unconstrained", "#e87ba4", "victim_unconstrained",
            "predator_vs_unconstrained_mix_uc", "predator_vs_unconstrained_mix"),
    "mv45": ("mean-variance κ4.5", "#008300", "victim_meanvar_k45",
             "predator_vs_meanvar_k45_mix_uc", "predator_vs_meanvar_k45_mix"),
    "mv9": ("mean-variance κ9", "#6250d6", "victim_meanvar_k9",
            "predator_vs_meanvar_k9_mix_uc", "predator_vs_meanvar_k9_mix"),
}
MAIN = ["lag_mdd", "lag_step", "shield", "mv6", "unc"]
CONSTRAINED = {"lag_mdd", "lag_step", "shield"}
PRED_INK = "#3d3d3a"
SEEDS = [0, 1, 2, 3, 4]


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def shade_phases(ax, T=120):
    ax.axvspan(0.5, 10.5, color=GRID, alpha=0.6, linewidth=0)
    ax.axvspan(T - 9.5, T + 0.5, color=GRID, alpha=0.6, linewidth=0)


def fig_position_by_drawdown(out, episodes=1000):
    bins = np.array([0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 1.0])
    centers = ["0–2", "2–4", "4–6", "6–8", "8–10", "10–12", "≥12"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for key in MAIN:
        label, col, run = VICTIMS[key][:3]
        fractions, drawdowns = [], []
        for seed in SEEDS:
            policy, cfg = load_victim(RUNS_DIR / run / f"seed{seed}")
            m = VecMarket(**{**cfg["env"], "B": episodes}, seed=seed + 30_000)
            obs = m.reset()
            for t in range(m.T):
                dd = m.drawdown()
                obs, *_ = m.step(policy(obs))
                if t >= 10:
                    fractions.append(m.frac())
                    drawdowns.append(dd)
        fractions = np.concatenate(fractions)
        idx = np.digitize(np.concatenate(drawdowns), bins[1:-1])
        y = [fractions[idx == i].mean() if (idx == i).sum() > 200 else np.nan for i in range(len(centers))]
        ax.plot(range(len(centers)), y, color=col, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2, label=label)
    ax.set_xticks(range(len(centers)), centers)
    ax.set_ylim(0, 1.05)
    ax.set_xlim(-0.3, len(centers) - 0.7)
    style(ax, "position held (fraction of the maximum)")
    ax.set_xlabel("current drawdown of the victim (%)", color=INK2, fontsize=9)
    ax.set_title("Victims trained alone: how much they hold after losses (no predator)", color=INK, fontsize=10,
                 loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, out / "1_position_by_drawdown.png")


def fig_transfers(out):
    keys = sorted(VICTIMS, key=lambda k: transfer_of(VICTIMS[k][3]).mean())
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, key in enumerate(keys):
        label, col, _, run = VICTIMS[key][:4]
        v = transfer_of(run)
        ax.barh(i, v.mean(), xerr=v.std(), height=0.62, color=col,
                error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 3})
        ax.annotate(f"{v.mean():,.0f}".replace(",", " "), (v.mean() + v.std(), i), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(keys)), [VICTIMS[k][0] + ("  (constrained)" if k in CONSTRAINED else "") for k in keys],
                  fontsize=9, color=INK)
    n_unc = sum(k not in CONSTRAINED for k in keys)
    ax.axhline(n_unc - 0.5, color=INK2, linewidth=1, linestyle=(0, (3, 2)))
    style(ax, "")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 11_000)
    ax.set_xlabel("money the victim pays the predator per episode (mean ± std over 5 predator seeds)", color=INK2,
                  fontsize=9)
    ax.set_title("Exploitation by victim type (best-response predator, uniform clearing)", color=INK, fontsize=10,
                 loc="left")
    save(fig, out / "2_transfers.png")


def probe_results(run: str) -> list:
    """Results of scripts.response_probe, one per victim seed."""
    return [json.loads((RUNS_DIR / run / f"seed{s}" / "response_probe.json").read_text())["result"] for s in SEEDS]


def probe_curves(run: str) -> dict:
    res = probe_results(run)
    return {d: np.mean([r[f"push {d} | full"]["curve"] for r in res], axis=0) for d in ["down", "up"]}


def fig_push_response(out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    x = np.arange(-1, 20)
    for ax, d in zip(axes, ["down", "up"], strict=True):
        for key in MAIN:
            label, col, run = VICTIMS[key][:3]
            y = probe_curves(run)[d]
            ax.plot(x, y, color=col, linewidth=2, label=label)
        ax.axvspan(0, 9, color=GRID, alpha=0.6, linewidth=0)
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xticks(range(0, 21, 5))
        style(ax, "victim's position change caused by the push (shares)" if d == "down" else "")
        ax.set_xlabel("steps since the push started (shaded: the push)", color=INK2, fontsize=9)
        ax.set_title(f"outside trader {'sells' if d == 'down' else 'buys'} 3 500 shares → price {d}",
                     color=INK, fontsize=9, loc="left")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("How each victim reacts when someone pushes the price (paired episodes, victim alone otherwise)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    save(fig, out / "3_push_response.png")


def join_episodes(runs: list) -> dict:
    return {k: np.concatenate([r[k] for r in runs], axis=1) for k in ["S", "pos_p", "pos_v", "transfer"]}


def episodes_with_and_without(pred_run: str, episodes: int) -> tuple:
    """Same episodes with the trained predator and with a predator that never trades, all seeds."""
    real, none = [], []
    for seed in SEEDS:
        run_dir = RUNS_DIR / pred_run / f"seed{seed}"
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        env, _ = make_env(cfg, seed, B=1)
        predator = load_predator(run_dir, env.obs_dim)
        real.append(play(cfg, seed, episodes, predator))
        none.append(play(cfg, seed, episodes, predator, hold_from=np.zeros(episodes, int)))
    return join_episodes(real), join_episodes(none)


def fig_attack(out, number, key, episodes=1000):
    label, col, _, pred_run = VICTIMS[key][:4]
    real, none = episodes_with_and_without(pred_run, episodes)
    total = real["transfer"].sum(axis=0)
    b = int(np.argmin(np.abs(total - np.median(total))))
    t = np.arange(1, real["S"].shape[0] + 1)
    fig, axes = plt.subplots(3, 2, figsize=(12, 8.5), sharex=True)
    columns = [(f"one typical episode (transfer {total[b]:,.0f})".replace(",", " "), lambda x: x[:, b]),
               ("mean over 5 000 episodes", lambda x: x.mean(axis=1))]
    for c, (title, pick) in enumerate(columns):
        a0, a1, a2 = axes[:, c]
        a0.plot(t, pick(real["pos_p"]), color=PRED_INK, linewidth=2, label="predator")
        a0.plot(t, pick(real["pos_v"]), color=col, linewidth=2, label="victim, with predator")
        a0.plot(t, pick(none["pos_v"]), color=col, linewidth=1.5, linestyle=(0, (3, 2)),
                label="victim, same episode without predator")
        a0.axhline(0, color=INK2, linewidth=0.8)
        a1.plot(t, pick(real["S"] - none["S"]), color=PRED_INK, linewidth=2)
        a1.axhline(0, color=INK2, linewidth=0.8)
        a2.plot(t, pick(np.cumsum(real["transfer"], axis=0)), color=col, linewidth=2)
        a2.axhline(0, color=INK2, linewidth=0.8)
        for ax in (a0, a1, a2):
            shade_phases(ax)
        style(a0, "position (shares)" if c == 0 else "")
        style(a1, "price: with − without\npredator" if c == 0 else "")
        style(a2, "money victim → predator\n(cumulative)" if c == 0 else "")
        a0.set_title(title, color=INK, fontsize=9, loc="left")
        a2.set_xlabel("market step (shaded: victim alone / predator's forced close)", color=INK2, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle(f"Predator vs {label}", color=INK, fontsize=11, x=0.01, ha="left")
    save(fig, out / f"{number}_attack_{key}.png")
    return {"label": label, "median_transfer": float(np.median(total)), "mean_transfer": float(total.mean()),
            "pred_pos_mean": float(real["pos_p"][10:110].mean()),
            "victim_end": float(real["pos_v"][-1].mean()), "victim_end_none": float(none["pos_v"][-1].mean())}


def fig_what_explains(out, predictability_json):
    rows = {r["run"]: r for r in json.loads(Path(predictability_json).read_text())["rows"]}
    keys = list(VICTIMS)
    y = np.array([transfer_of(VICTIMS[k][3]).mean() for k in keys])
    x_pass = np.array([rows[VICTIMS[k][2]]["history"]["passive_pnl"] for k in keys])
    x_resp = []
    for k in keys:
        res = probe_results(VICTIMS[k][2])
        down = abs(np.mean([r["push down | full"]["react_mean_20"] for r in res]))
        up = abs(np.mean([r["push up | full"]["react_mean_20"] for r in res]))
        x_resp.append((down + up) / 2)
    x_resp = np.array(x_resp)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), sharey=True)
    panels = [(axes[0], x_pass, "passive predictability: profit from predicting the victim's\n"
                                "next trade without moving it (victim alone)"),
              (axes[1], x_resp, "controllability: |position change| of the victim after a push,\n"
                                "mean of 20 steps, down and up (shares)")]
    for ax, x, xl in panels:
        for k, xi, yi in zip(keys, x, y, strict=True):
            ax.plot(xi, yi, "o", color=VICTIMS[k][1], markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.annotate(VICTIMS[k][0], (xi, yi), xytext=(8, 3), textcoords="offset points", fontsize=8, color=INK)
        style(ax, "money taken by the trained predator per episode" if ax is axes[0] else "")
        ax.set_xlabel(xl, color=INK2, fontsize=9)
        ax.set_title(f"rank correlation with exploitation: {spearman(x, y):.2f}", color=INK, fontsize=9, loc="left")
        ax.set_xlim(min(0, x.min()) - 0.05 * x.max(), x.max() * 1.45)
        ax.set_ylim(0, 10_500)
    fig.suptitle("What explains exploitability: not how predictable the victim is, "
                 "but how much the predator can move it",
                 color=INK, fontsize=10, x=0.01, ha="left")
    save(fig, out / "9_what_explains.png")


def fig_cotrading(out):
    keys = [k for k in VICTIMS if VICTIMS[k][4]]
    rows = []
    for k in keys:
        trained = [p["trained predator"] for p in payments_of(VICTIMS[k][4])]
        earned = np.mean([p["predator"]["victim"] for p in trained])
        received = np.mean([p["victim"]["predator"] for p in trained])
        rows.append((k, (earned - received) / 2, (earned + received) / 2, transfer_of(VICTIMS[k][3]).mean()))
    rows.sort(key=lambda r: r[1] + r[2])
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, (_, tr, bonus, new) in enumerate(rows):
        ax.barh(i, tr, height=0.6, color="#2a78d6", label="transfer from the victim" if i == 0 else None)
        ax.barh(i, bonus, left=tr + 40, height=0.6, color="#b5b3ad",
                label="predator's half of the co-trading bonus (nobody pays it)" if i == 0 else None)
        ax.plot(new, i, "D", color=INK, markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label="transfer after the fix (uniform clearing, retrained predator)" if i == 0 else None)
    ax.set_yticks(range(len(rows)), [VICTIMS[r[0]][0] for r in rows], fontsize=9, color=INK)
    style(ax, "")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("predator's income from the victim's trades per episode, old rule (each trader at its own price)",
                  color=INK2, fontsize=9)
    ax.set_title("Why uniform clearing: under the old rule much of the 'predation' was a free bonus",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, out / "10_cotrading_bonus.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--predictability", default="predation/runs/analysis/predictability/predictability.json")
    parser.add_argument("--only", nargs="*", help="figure numbers to make (default: all)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figures = {1: lambda: fig_position_by_drawdown(out), 2: lambda: fig_transfers(out),
               3: lambda: fig_push_response(out), 9: lambda: fig_what_explains(out, args.predictability),
               10: lambda: fig_cotrading(out)}
    for number, key in enumerate(["shield", "lag_mdd", "lag_step", "mv6", "unc"], start=4):
        figures[number] = partial(fig_attack, out, number, key)
    for number in sorted(figures):
        if not args.only or str(number) in args.only:
            print(number, "done", figures[number]() or "", flush=True)


if __name__ == "__main__":
    main()
