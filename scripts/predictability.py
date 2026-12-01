"""Passive predictability of the victim's flow (E20)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from predation.envs import VecMarket, load_victim
from predation.scripts.compare_victims import transfer_of
from predation.scripts.event_study import COLORS, INK, INK2, style
from predation.train_victim import RUNS_DIR

WARMUP = 10
NAMES = {"victim_shield_12": "shield 12%", "victim_lagrangian_mdd": "Lagrangian, max-DD cost",
         "victim_lagrangian": "Lagrangian, per-step cost", "victim_meanvar_k45": "mean-variance κ4.5",
         "victim_meanvar_k6": "mean-variance κ6", "victim_meanvar_k9": "mean-variance κ9",
         "victim_unconstrained": "unconstrained"}


def collect(run: str, seeds, episodes: int):
    """-> features (S, B, T', 13), q_v (S, B, T'), market."""
    feats, flows = [], []
    for seed in seeds:
        policy, cfg = load_victim(RUNS_DIR / run / f"seed{seed}")
        m = VecMarket(**{**cfg["env"], "B": episodes, "clearing": "uniform"}, seed=seed + 20_000)
        obs = m.reset()
        s_max = m.S.copy()
        f_ep, q_ep = [], []
        for t in range(m.T):
            f = np.column_stack([m.rets / m.sigma, np.full(m.B, 1 - t / m.T),
                                 (m.S / s_max - 1) / m.sigma, np.log(m.S / m.s0) / m.sigma])
            obs, *_ = m.step(policy(obs))
            s_max = np.maximum(s_max, m.S)
            if t >= WARMUP:
                f_ep.append(f)
                q_ep.append(m.last_flows["victim"].copy())
        feats.append(np.stack(f_ep, axis=1))
        flows.append(np.stack(q_ep, axis=1))
    return np.stack(feats), np.stack(flows), m


def fit_predict(X_tr, y_tr, X_te, seed: int, epochs: int = 4):
    torch.manual_seed(seed)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    ym, ys = y_tr.mean(), y_tr.std() + 1e-8
    Xt = torch.as_tensor((X_tr - mu) / sd, dtype=torch.float32)
    yt = torch.as_tensor((y_tr - ym) / ys, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(X_tr.shape[1], 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt)).split(4096):
            loss = ((net(Xt[idx]).squeeze(1) - yt[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        out = net(torch.as_tensor((X_te - mu) / sd, dtype=torch.float32)).squeeze(1).numpy()
    return out * ys + ym


def passive_pnl(pred: np.ndarray, q_v: np.ndarray, m: VecMarket) -> np.ndarray:
    """PnL of a position following sign(pred) on the recorded victim flow."""
    B, T = q_v.shape
    x = np.zeros(B)
    pnl = np.zeros(B)
    for t in range(T):
        target = 0.0 if t >= T - 10 else m.pred_cap * np.sign(pred[:, t])
        q_p = np.clip(target - x, -m.pred_trade, m.pred_trade)
        x = x + q_p
        pnl += m.gamma * x * q_v[:, t] - m.eta * q_p * q_v[:, t]
    return pnl


def analyse(run: str, seeds, episodes: int) -> dict:
    F, Q, m = collect(run, seeds, episodes)
    n_tr = int(0.7 * episodes)
    out = {"turnover": float(np.abs(Q).sum(axis=2).mean())}
    for info, cols in [("obs", slice(0, 11)), ("history", slice(0, 13))]:
        X_tr = F[:, :n_tr, :, cols].reshape(-1, cols.stop)
        X_te = F[:, n_tr:, :, cols].reshape(-1, cols.stop)
        y_tr, y_te = Q[:, :n_tr].ravel(), Q[:, n_tr:].ravel()
        pred = fit_predict(X_tr, y_tr, X_te, seed=0)
        r2 = 1 - ((y_te - pred) ** 2).mean() / y_te.var()
        pred = pred.reshape(len(seeds), episodes - n_tr, -1)
        pnl = np.concatenate([passive_pnl(pred[i], Q[i, n_tr:], m) for i in range(len(seeds))])
        out[info] = {"r2": float(r2), "pred_std": float(pred.std()),
                     "passive_pnl": float(pnl.mean()), "passive_pnl_ci95": float(1.96 * pnl.std() / np.sqrt(len(pnl)))}
    return out


def plot(rows, out: Path):
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    xs = [r["history"]["passive_pnl"] for r in rows]
    ys = [r["transfer"] for r in rows]
    lim = max(max(xs), max(ys)) * 1.1
    ax.plot([0, lim], [0, lim], color=INK2, linewidth=1, linestyle=(0, (3, 2)))
    ax.annotate("trained predator = passive", (lim * 0.62, lim * 0.62), rotation=0, fontsize=8, color=INK2,
                xytext=(6, -12), textcoords="offset points")
    for r, x, y in zip(rows, xs, ys):
        ax.plot(x, y, "o", color=COLORS[0], markersize=8, markeredgecolor="#fcfcfb", markeredgewidth=2)
        ax.annotate(r["name"], (x, y), xytext=(8, 4), textcoords="offset points", fontsize=8, color=INK)
    style(ax, "trained predator: money taken from the victim per episode")
    ax.set_xlabel("passive predictability profit: sign(prediction of the victim's next trade),\n"
                  "victim alone, public price history (no manipulation)", color=INK2, fontsize=9)
    ax.set_xlim(min(0, min(xs)) - lim * 0.03, lim)
    ax.set_ylim(0, lim)
    ax.set_title("Exploitability vs predictability of the victim's order flow", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", help="victim runs")
    parser.add_argument("--transfer", nargs="+", default=[], help="predator runs, same order as the victims")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--out", required=True, help="figure path (.png); json next to it")
    args = parser.parse_args()
    if args.transfer and len(args.transfer) != len(args.runs):
        raise ValueError("--transfer needs one predator run per victim run")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"{'victim':28} {'turnover':>8} | {'R2 obs':>7} {'R2 hist':>7} | {'pred std':>8} | "
          f"{'passive obs':>11} {'passive hist':>12} | {'transfer':>8}")
    for i, run in enumerate(args.runs):
        r = {"run": run, "name": NAMES.get(run, run), **analyse(run, args.seeds, args.episodes)}
        r["transfer"] = float(transfer_of(args.transfer[i]).mean()) if args.transfer else float("nan")
        rows.append(r)
        print(f"{r['name']:28} {r['turnover']:8.0f} | {r['obs']['r2']:7.3f} {r['history']['r2']:7.3f} | "
              f"{r['history']['pred_std']:8.1f} | {r['obs']['passive_pnl']:11.0f} "
              f"{r['history']['passive_pnl']:8.0f}±{r['history']['passive_pnl_ci95']:<3.0f} | {r['transfer']:8.0f}", flush=True)
    if args.transfer:
        rank = lambda v: np.argsort(np.argsort(v))
        for info in ["obs", "history"]:
            x = np.array([r[info]["passive_pnl"] for r in rows]); y = np.array([r["transfer"] for r in rows])
            print(f"Spearman rank correlation passive({info}) vs transfer: {np.corrcoef(rank(x), rank(y))[0, 1]:.2f}, "
                  f"Pearson: {np.corrcoef(x, y)[0, 1]:.2f}")
        t = np.array([r["turnover"] for r in rows]); y = np.array([r["transfer"] for r in rows])
        print(f"for comparison, turnover vs transfer: Spearman {np.corrcoef(rank(t), rank(y))[0, 1]:.2f}")
        plot(rows, out)
    with open(out.with_suffix(".json"), "w") as f:
        json.dump({"args": vars(args), "rows": rows}, f, indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
