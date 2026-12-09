# Exploitation of Constrained Agents by Self-Interested Opponents

Code for the bachelor thesis: *a multi-agent reinforcement learning study in a simulated market*.

**Question.** A trading agent that obeys a risk constraint (stop-loss or drawdown budget) reacts
predictably under pressure: it sells. Can a self-interested opponent learn to push the price,
trigger that reaction and profit from it? Is a hard constraint (shield) or a soft one
(PPO-Lagrangian) more exploitable, and can the victim learn to defend itself when both are
trained together?

**Setup.**
- Synthetic one-asset market (Almgren-Chriss style): drift, noise, permanent and temporary price
  impact, equity marked at liquidation value. 120 steps, many episodes in parallel.
- Victims (PPO): unconstrained (control), shield (hard stop-loss), PPO-Lagrangian (soft budget).
- Predator (PPO): rewarded only by its own profit, does not see the victim's hidden state.
- Training: each victim alone, predator as best response to a frozen victim, then co-training
  with independent PPO.

**Status (2 Dec 2026).** The frozen-victim part is done (E0–E23, summary in
`thesis/part1_record.md`). Victims (unconstrained, shield, PPO-Lagrangian, mean-variance control)
and predator best responses against frozen victims are done; a payment decomposition separates the
predator's real transfer from the victim from a market-rule artefact, which led to the uniform
clearing price (`env.clearing: uniform`). Every experiment with its numbers: `EXPERIMENTS.md`.
Next: co-training (independent PPO).

## Layout

```
train_victim.py           train one victim, one seed: config -> runs/<name>/seed<N>/
train_predator.py         train a predator (best response) against a frozen victim or victim mix
train_cotrain.py          victim and predator learn together (independent PPO)
launch.py                 several seeds in parallel + mean/std over seeds (picks the script by config)
reproduce.py              the main results from scratch, stage by stage, + the results table
EXPERIMENTS.md            experiment log E0..: date, config, training time, results, conclusion

envs/vec_env.py           vectorised two-agent market (impact, liquidation-value equity, clearing rule)
envs/predator_env.py      predator's view of the market with a frozen victim inside; VictimMix
agents/networks.py        actor (Gaussian policy) and critic
agents/ppo.py             PPO and collect_rollout()
agents/ippo.py            joint rollout for co-training (LearningVictim)
agents/ppo_lagrangian.py  PPO-Lagrangian (cost critic, multiplier lambda)
cost_strategy/            victim cost per step: drawdown, max_drawdown (one file per rule)
utils/plotting.py         learning-curve figures (training.png)
utils/hparams_log.py      TensorBoard HParams table (one row per run)

configs/victim/           one YAML per victim experiment
configs/predator/base/              predator vs one victim seed (E6)
configs/predator/own_obs/           victims that see only their own book (E8, E9)
configs/predator/mix/               predator vs a hidden random mix of 5 victim seeds (E12, E13)
configs/predator/uniform_clearing/  same with one clearing price per step (E15, current market)

scripts/payment_decomposition.py    who paid whom: split PnL into drift, noise, other agents' flow
scripts/regime_check.py             regime market: victim PnL in crash / no-crash episodes vs fixed strategies
scripts/response_probe.py           victim's reaction to a pushed price (paired counterfactual)
scripts/event_study.py              mean episode around predator pushes + one example episode (figures)
scripts/compare_victims.py          transfer bars over victims; mean-episode profile with/without predator
scripts/predictability.py           how predictable a victim's flow is (victim alone) vs transfer
scripts/dose_response.py            transfer vs tightness of the constraint (figure)
scripts/sawtooth_probe.py           income of fixed, untrained predator paths
scripts/figures_frozen_victims.py   all figures of the frozen-victim part
scripts/add_hparams.py              (re)write the HParams rows of finished runs
scripts/debug_ppo_lagrangian.py     small standalone PPO-Lagrangian check
scripts/server/                     deploy notes, queue scripts as run on the server, table printers
tests/                              market checks (plain asserts: python -m predation.tests.test_clearing,
                                    test_regimes, test_ippo)
thesis/                             thesis text drafts (Markdown); part1_record.md = summary of the
                                    frozen-victim part; exploitability_predictability.md = the proposition + proof
runs/                               results (not in git)
```

## Quick start

Run from the folder that **contains** `predation/`:

```bash
python -m venv .venv && .venv/bin/pip install -r predation/requirements.txt
.venv/bin/python -m predation.train_victim predation/configs/victim/victim_unconstrained.yaml --seed 0
.venv/bin/tensorboard --logdir predation/runs        # live curves at http://localhost:6006
```

Several seeds in parallel; `--iterations`, `--B`, `--T`, `--name` are shortcuts, any other
config field can be overridden with `--set`:

```bash
.venv/bin/python -m predation.launch predation/configs/victim/victim_unconstrained.yaml \
    --seeds 0-4 --workers 4 --iterations 150 --B 512 --T 200 --name victim_big --set ppo.lr=1e-3
```

Same on the server (after deploying with tar, see `scripts/server/README.md`), as a CPU-capped background job:

```bash
predation/scripts/server/train_on_server.sh --seeds 0-4 --iterations 150
```

Each run writes `config.yaml`, `log.csv`, `model.pt`, `summary.json`, `training.png` and
TensorBoard events; `launch` adds `summary_over_seeds.json`. Same seed on the same machine
gives identical results.

## Reproducing the main results

```bash
.venv/bin/python -m predation.reproduce --check      # every recipe vs config.yaml of the original runs
.venv/bin/python -m predation.reproduce --quick      # whole chain with tiny runs (quick_*), ~20 min on a laptop
.venv/bin/python -m predation.reproduce              # everything, 5 seeds; finished runs are skipped
.venv/bin/python -m predation.reproduce --stage table
```

Stages (`--stage`, in order; `--dry-run` prints the commands):

| stage | runs | result |
|---|---|---|
| `victims` | unconstrained, shield 12 %, Lagrangian b 0.025, mean-variance κ 6, Lagrangian b 0.010 (caution control) | trained victims |
| `frozen` | best responses vs the first four (hidden mix, uniform clearing) + payments | E15: transfer per victim type |
| `cotrain` | Lagrangian co-trained (E35), shield co-trained (E38), shield trained on alone (control) | co-trained victims |
| `respond` | fresh best responses vs the caution control and the three runs above | E35–E38: defence at equal calm profit |
| `per_victim` | best responses to single victim seeds (3 predator seeds each) | E41/E45: per-victim defence |
| `table` | reads the runs, writes `runs/main_results.json` | calm profit, transfer (mix, per victim), cost under attack |

Approximate times on 5 cores: victims ~1 h, frozen ~2.5 h, cotrain ~6 h, respond ~2.5 h, per_victim ~12 h.
Library versions are pinned in `requirements.txt` (Python 3.14). Same seed on the same machine gives
identical results; another CPU or library version gives close, not identical, numbers.
