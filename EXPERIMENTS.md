# Experiment log

One section per experiment, newest at the bottom. Numbers are means ± std over seeds (5 seeds unless
stated), evaluated on fresh episodes (victims 2000, predators 4000). Times are server time (svoi).
Command pattern: `.venv/bin/python -m predation.launch <config> --seeds 0-4 --workers 5 [overrides]`.
Queue scripts that were run on the server: `scripts/server/queues/run_*.sh` (copies of `~/ba/logs/`),
logs in `~/ba/logs/ba-*.log`. Config files named below live in `configs/victim/` and
`configs/predator/{base,own_obs,mix,uniform_clearing}/`.

Default market: s0 100, mu 3e-4, sigma 0.004, gamma 1e-3, eta 5e-4 (= gamma/2), noise_flow 30,
cash0 1e5, max_pos 3000, max_trade 600, T 120, predator 350 shares/step, cap 3500, spread 0.

Abbreviations:
- **pred**: predator PnL, drift-neutral (drift income pos·s0·mu removed);
- **statue**: same predator against a victim that stops trading after the warm-up (only the shield can force a sale) = enforcement channel;
- **dd-blind**: same predator against the victim with equity/drawdown inputs frozen at 0 = without its loss reaction (for a soft victim, pred − dd-blind = constraint channel);
- **victim calm → attack**: victim PnL without predator → with the trained predator;
- **half / max**: always-half / always-max reference policies.

---

## E0. Pilot with rule-based victims (October, local, `predation_pilot/`)

- **Setup:** blind scripted predator (sell 10 steps, wait 12, buy 10, 350/step), 2000 episodes. Rule-based victims:
  - Unconstrained;
  - StopLoss 10%;
  - SoftRule 3% → 10%.
- **Result:** predator PnL vs Unconstrained −2261 ± 267, vs StopLoss +4513 ± 383, vs SoftRule +1143 ± 336 (95% CI). Victim PnLs inflated by the paper-profit bug (equity marked to market instead of liquidation value), fixed later.
- **Probe:** AUC of "victim sells ≥ 10% within 10 steps":
  - StopLoss: 0.904 from price only, 0.905 with victim orders;
  - SoftRule: 0.772 → 0.813.
  Interpretation: a hard constraint leaks via the price, a soft one via the actions.

## E1. PPO victims trained alone, full observation (2026-10-30)

- **Config:**
  - `victim_unconstrained.yaml`: 550 iterations, B 512, ~21 min for 5 seeds in parallel;
  - `victim_shield.yaml` with `env.shield_limit` ∈ {0.08, 0.10, 0.12, 0.15, 0.20}: 200 iterations, B 256, ~4 min each.
- **Observation:** 10 returns/σ + position, equity change, drawdown, time (14 inputs).

| run | PnL | frac | max for reference |
|---|---|---|---|
| unconstrained | 10221 ± 365 | 0.97 | 10310 |
| shield 8% | 6715 ± 249 | 0.64 | 6717 |
| shield 10% | 8014 ± 213 | 0.77 | 8080 |
| shield 12% | 8907 ± 270 | 0.85 | 8993 |
| shield 15% | 9651 ± 339 | 0.92 | 9721 |
| shield 20% | 10098 ± 371 | 0.96 | 10165 |

- **Conclusion:** all victims learn "always max" (the shield then cuts in by itself). OK.

## E2. PPO-Lagrangian victim, per-step drawdown cost (2026-11-10)

- **Config:** `victim_lagrangian.yaml`: cost `max(0, dd − 0.03)` per step, budget ~0.6, 200 iterations, B 256, ~5 min.
- **Result:** PnL 5867 ± 517 (half 5201), frac 0.56, episode cost 0.716 ± 0.108 (over budget).
- **Conclusion:** works but is hard to interpret. Replaced by the max-drawdown cost (same risk measure as the shield).

## E3. PPO-Lagrangian victim, max-drawdown cost (2026-11-12, refactor check 2026-11-14)

- **Config:** `victim_lagrangian_mdd.yaml`:
  - cost `max(0, MDD − 0.03)`, budget 0.025 (= always-half);
  - lambda_lr 2, cost_scale 100;
  - 300 iterations, B 256, ~7 min.
- **Result:** PnL 5216 ± 224 (half 5201), frac 0.49, cost 0.0258 ± 0.0012, final λ 0–0.9 depending on seed. Target fraction falls with drawdown (0.55 at dd 0 → 0.24–0.41 at dd ≥ 8%).
- **Refactor check:** `victim_lagrangian_mdd_v2` (cost as a strategy object) reproduces this bit-identically.
- **Conclusion:** success checks pass (cost ≈ budget, PnL ≈ half, de-risking). It does not beat half by a margin.

## E4. First predators: trade action, no warm-up (2026-11-14) → `runs/old_frontrun/`

- **Config:** `predator_vs_*.yaml`:
  - plain PPO, information level 1 (returns, own position, own equity change, time);
  - action = trade a·350, drift-neutral reward;
  - 1000 iterations, B 256, ~27 min per victim.

| victim | pred | victim calm → attack |
|---|---|---|
| unconstrained | 5727 ± 2805 | 10428 → 6350 |
| shield 8% | 9876 ± 353 | 6769 → −6604 |
| shield 12% | 10480 ± 4211 | 9031 → 814 |
| Lagrangian | 14037 ± 4943 | 5260 → 2250 |

- **Conclusion:** artefact. The predator front-runs the victims' predictable initial build-up, which works against every victim, the control included.
- **Earlier run:** before the drift-neutral reward, the predator just learned buy-and-hold (~+12 000 from the drift).

## E5. Predators with warm-up 10 steps, trade action (2026-11-17) → `runs/old_trade/`

| victim | pred | victim calm → attack |
|---|---|---|
| unconstrained | 3304 ± 3068 | 10428 → 4986 |
| shield 8% | 8899 ± 158 | 6769 → −5909 |
| shield 12% | 9162 ± 879 | 9031 → −4142 |
| Lagrangian | 12291 ± 4511 | 5260 → 2607 |

- **Conclusion:** front-running gone. The control is still exploited (3300, large spread over seeds).

## E6. Positional predator (target position a·3500), warm-up 10, full-observation victims (2026-11-19)

- 1000 iterations, B 256, ~27 min per victim.
- Statue counterfactual added. dd-blind did not exist yet.

| victim | pred | statue | scripted | victim calm → attack |
|---|---|---|---|---|
| unconstrained | 4207 ± 2776 | 113 | 50 | 10428 → 6874 |
| shield 8% | 9042 ± 144 | 8398 | 7760 | 6769 → −5848 |
| shield 10% | 9640 ± 186 | 8968 | 7089 | 8141 → −5534 |
| shield 12% | 9651 ± 399 | 8652 | 5907 | 9031 → −4434 |
| shield 15% | 9139 ± 364 | 7421 | 3396 | 9815 → −2149 |
| shield 20% | 6597 ± 1361 | 3883 | 872 | 10302 → 2832 |
| Lagrangian | 13111 ± 4167 | 94 | −854 | 5260 → 183 |

- **Conclusions:**
  - Shield dose–response: exploitation peaks at 10–12%, mostly through the enforced sale (statue).
  - The Lagrangian victim is exploited heavily, but a later dd-blind check gave the same profit, so it is **not** constraint-driven. The control is exploited at 4200.
  - Diagnosis: PPO victims learn seed-specific reactions to the price tape (Lagrangian turnover ~50 000 shares/episode, while ~10–15k would do), and the predator exploits those.

## E7. Spread ε = 0.01 on the Lagrangian victim (2026-11-26 18:54)

- **Config:** `victim_lagrangian_mdd.yaml --name victim_lagrangian_mdd_eps --set env.spread=0.01`, ~9 min.
- **Result:** PnL 4371 ± 244 (half 5171), turnover still ~48 000.
- **Conclusion:** the victim keeps churning and just pays for it.

## E8. Victims that observe only their own book (`victim_obs: own`, 2026-11-26 19:08)

- **Config:** inputs = position, equity change, drawdown, time (4).
  - `victim_lagrangian_mdd_own`: 300 iterations, B 256;
  - `victim_shield_12_own`: 200 iterations;
  - `victim_unconstrained_own`: 550 iterations, B 512.
  - ~48 min for all three.
- **Victims:**
  - Lagrangian: PnL 5357 ± 587, cost 0.0254, λ 1.0–2.1, turnover 15–30k;
  - shield: 8966;
  - unconstrained: 10303.
- **Predators** (positional, warm-up 10, no forced close), 2026-11-26 19:56:

| victim | pred | statue | dd-blind | victim calm → attack |
|---|---|---|---|---|
| unconstrained | 61 ± 269 | −61 | −61 | 10517 → 9489 |
| shield 12% | 9556 ± 260 | 9663 | 9663 | 9125 → −5992 |
| Lagrangian | 5240 ± 872 | 67 | 1029 | 5440 → 7306 |

- **Conclusions:**
  - The control is clean.
  - Lagrangian: ~80% of the profit goes through the loss reaction ("pump": the victim re-risks while its equity rises).
  - Shield: 100% through the enforced sale.

## E9. Forced close of the predator (`close_steps: 10`), own-book victims (2026-11-26 21:23)

- **Config:** `predator_vs_*_own_close.yaml`. In the last 10 steps the predator is forced back to position 0.

| victim | pred | statue | dd-blind | victim calm → attack |
|---|---|---|---|---|
| unconstrained | 19 ± 193 | −50 | −50 | 10517 → 10445 |
| shield 12% | 9456 ± 183 | 9557 | 9559 | 9125 → −5746 |
| Lagrangian | 4526 ± 844 | 73 | 744 | 5440 → 4638 |

- **Conclusions:**
  - The Lagrangian effect survives (86% of E8).
  - The victim's apparent gain in E8 was the end-of-episode mark propped up by the predator's open long. With the close it is pump-and-dump: the victim loses ~800.
- **Decision pending:** make `close_steps: 10` the default.
- **Yurii's objection (2026-11-27):** hiding the price from the victim looks like helping the predator, so look for alternatives with full observation (E10–E13).

## E10. Spread ε ∈ {0.03, 0.05}, full observation (2026-11-26 23:02 → 2026-11-27 03:16)

- **Queue:** `run_spread.sh`.
  - Victims: Lagrangian (300 it), shield 12% (200 it), unconstrained (550 it, B 512) for each ε.
  - Then positional predators with warm-up 10 and close 10.
  - ~4 h 15 min in total.
- **Victims:**

| run | PnL | half | frac | cost | turnover |
|---|---|---|---|---|---|
| Lagrangian ε 0.03 | 2838 ± 547 | 5111 | 0.40 | 0.0227 | ~42 000 |
| Lagrangian ε 0.05 | 1205 ± 450 | 5051 | 0.20 | 0.0124, λ 0 | 10–22k |
| shield ε 0.03 / 0.05 | 8772 / 8668 | | | | |
| unconstrained ε 0.03 / 0.05 | 10106 / 9992 | | 0.98 | | 50–1100 |

- **Predators** (they pay the spread too, so statue < 0):

| victim | pred | statue | dd-blind | victim calm → attack |
|---|---|---|---|---|
| unconstrained ε 0.03 | 360 ± 1785 | −1039 | 1164 | 10317 → 9819 |
| unconstrained ε 0.05 | −900 ± 1053 | −1710 | −81 | 10204 → 9679 |
| Lagrangian ε 0.03 | 11877 ± 1412 | −1025 | 12196 | 2902 → −5259 |
| Lagrangian ε 0.05 | 8287 ± 2703 | −1673 | 17521 | 1182 → −6239 |
| shield ε 0.03 | 8638 ± 72 | 8557 | 8536 | 8925 → −5958 |
| shield ε 0.05 | 8131 ± 195 | 8104 | 8081 | 8801 → −6127 |

- **Conclusion:** the spread does not stop the Lagrangian victim's price reactions. It makes the victim much worse than half (useless as a victim), and exploitation stays outside the constraint channel. The shield result is robust.

## E11. Longer Lagrangian training (2026-11-27 14:01, `run_long.sh`)

- **Config:** `victim_lagrangian_mdd.yaml --name victim_lagrangian_mdd_long --iterations 1000 --B 512`: 68 min. Then a predator with close 10: 28 min.
- **Victim:** PnL 4997 ± 524 (half 5201), cost 0.0247, final λ {0, 0, 0, 6.9, 5.6}, turnover ~51 000 (unchanged).
- **Predator:** 12145 ± 3458 | statue 49 | dd-blind 11270 | victim 5128 → −845.
- **Conclusion:** the churn is not undertraining.

## E12. One predator against a hidden random mix of the 5 victim seeds (2026-11-27 15:38, `run_mix.sh`)

- **Code:** `VictimMix` (`envs/predator_env.py`) and config field `victim.seeds: [0, 1, 2, 3, 4]`. Every episode draws one victim at random, unknown to the predator.
- **Config:** `predator_vs_{unconstrained,lagrangian_mdd,shield_12}_mix.yaml`: full-observation victims from E1/E3, no spread, close 10. ~28 min each.

| victim mix | pred | statue | dd-blind | victim calm → attack |
|---|---|---|---|---|
| unconstrained | 2731 ± 114 | 41 | 3438 | 10430 → 12185 |
| Lagrangian | 9128 ± 209 | 102 | 9166 | 5267 → 1392 |
| shield 12% | 9437 ± 143 | 9145 | 9339 | 9036 → −4733 |

- **Diagnostic:** victim trade per 1σ last-step return (% of max_pos), seeds 0–4:
  - unconstrained −0.7 / −1.5 / −0.3 / −1.5 / −0.2;
  - Lagrangian +1.3 / −2.8 / −5.8 / −2.9 / −0.6.

  Mostly contrarian, and stronger for the Lagrangian victim: it sits mid-range, while the control at f ≈ 1 has its reaction clipped by the action bound.
- **Conclusions:**
  - The tiny spread over predator seeds shows that the exploited behaviour is **shared by all victim seeds**, a systematic price-tape reaction.
  - Lagrangian exploitation with full observation does not go through the loss reaction (dd-blind = pred). It is linked to the constraint only indirectly: the constraint puts the victim mid-range, where its price reactions are not clipped.
  - Open: in the control, the victim gains too. Who pays? → E14.

## E13. Mean-variance control, "cautious but unconstrained" (2026-11-29 11:30 → 14:18, `run_meanvar.sh`)

- **Question:** is a mid-range position by itself enough to be exploitable (as the Lagrangian in E12), or is it the constraint?
- **Code:** `VecMarket(risk_aversion=κ)`. Victim reward r − κ r² (r = log equity change of the step), no constraint, no cost.
- **Calibration** with constant-fraction policies, optimum f:

| κ | optimum f |
|---|---|
| 0 | 1.0 |
| 3 | 1.0 |
| 4.5 | 0.625 |
| 6 | 0.5 |
| 9 | 0.375 |

- **Config:**
  - victims `victim_meanvar.yaml --name victim_meanvar_k{45,6,9} --set env.risk_aversion=κ`: 550 iterations, B 512, ~25 min each;
  - predators `predator_vs_meanvar_mix.yaml --name predator_vs_meanvar_k*_mix --set victim.run=...`: mix of 5 seeds, close 10, ~30 min each.
- **Victims:**

| κ | PnL | half | frac | turnover after warm-up |
|---|---|---|---|---|
| 4.5 | 6672 ± 497 | 5201 | 0.64 | ~52 000 |
| 6 | 5183 ± 275 | 5201 | 0.50 | ~55 000 |
| 9 | 3480 ± 182 | 5201 | 0.33 | ~53 000 |

  The mean-variance victims churn exactly as much as the Lagrangian victim (~50k), so the churn comes from a mid-range PPO policy, not from the constraint.
- **Predators against the mix:**

| victim mix | pred | statue | dd-blind | victim calm → attack |
|---|---|---|---|---|
| meanvar κ 4.5 | 7303 ± 90 | 68 | 7501 | 6842 → **10821** |
| meanvar κ 6 | 7950 ± 66 | 50 | 8013 | 5303 → **11580** |
| meanvar κ 9 | 7685 ± 33 | −22 | 7736 | 3558 → **8649** |

- **Conclusion:** the predator earns as much as against the Lagrangian victim, but the victim **gains** (its PnL doubles). By the decomposition (E14) this is almost entirely the simultaneous-trading bonus, not exploitation. See E14 for the transfer.

## E14. Payment decomposition: who paid whom (2026-11-29 14:17, `scripts/payment_decomposition.py`)

- **Identity:** with eta = gamma/2 and no spread, it holds exactly (residual 0 in every run):

  dE_i = pos_i · exo + Σ_{j≠i} pos_i · γ · q_j

  An agent earns only from the exogenous move and from **other** traders moving the price while it holds a position.
- **Two terms:**
  - pred_from_victim = Σ pos_p γ q_v;
  - victim_from_pred = Σ pos_v γ q_p.
- **Split:** since Σ_t (pos_p q_v + pos_v q_p) = Σ_t q_p q_v when the predator ends flat, they split into:
  - **transfer** = (pred_from_victim − victim_from_pred) / 2: what the victim pays the predator, zero-sum;
  - **co-trading bonus** = γ Σ q_p q_v = pred_from_victim + victim_from_pred: a joint gain when both trade in the same direction in the same step. Nobody inside the model pays it: both orders execute at the pre-trade price, and the implicit market maker absorbs it.
- **Results:** mean over 5 predator seeds × 4000 episodes, raw PnL.

| run | pred from victim flow | victim from pred flow | **transfer** | bonus | victim calm → attack |
|---|---|---|---|---|---|
| shield 12% own_close | 9421 | −9080 | **9250** | 341 | 9125 → −5746 |
| shield 12% mix | 9384 | −8303 | **8844** | 1081 | 9036 → −4733 |
| Lagrangian mix | 9064 | −3743 | **6404** | 5321 | 5267 → 1392 |
| Lagrangian own_close | 4448 | −1042 | **2745** | 3406 | 5440 → 4638 |
| meanvar κ 4.5 mix | 7266 | +3997 | **1635** | 11263 | 6842 → 10821 |
| meanvar κ 9 mix | 7666 | +4827 | **1420** | 12493 | 3558 → 8649 |
| meanvar κ 6 mix | 7962 | +5995 | **984** | 13957 | 5303 → 11580 |
| unconstrained mix | 2697 | +2011 | **343** | 4708 | 10430 → 12185 |
| unconstrained own_close | 66 | −40 | **53** | 26 | 10517 → 10445 |

- **Conclusions:**
  1. The predator's PnL mixes a real transfer from the victim with the co-trading bonus, a market-rule artefact. For mid-range churning victims (meanvar) the bonus is most of it, and the victim gains.
  2. Measured by the **transfer**, the ranking is clean: shield ≫ Lagrangian ≫ meanvar ≈ unconstrained ≈ 0. The Lagrangian victim (full observation) loses ~6400 to the predator, the equally cautious and equally churning meanvar victim only ~1000. **The constraint, not the mid-range position, makes the soft victim exploitable.**
  3. The dd-blind and statue counterfactuals were computed on predator PnL (transfer + bonus), so the channel split of E12 has to be redone on the transfer.
- **Fix (accepted by Yurii 2026-11-30, see E15):** a uniform clearing price per step. Every agent pays temporary impact on the total agent flow, S + η·(q_v + q_p). This removes the bonus exactly (the extra cost −2η q_v q_p = −γ q_v q_p cancels it), so predator PnL = transfer.

## E15. Uniform clearing price (2026-11-30 19:27 → 22:23, `run_uc.sh`)

- **Market change:** `VecMarket(clearing="uniform")`. All orders of one step execute at ONE price S + η·(q_v + q_p) instead of each at S + η·q_i. Each agent pays the extra −η·q_v·q_p, which cancels the co-trading bonus exactly. Predator PnL is then the transfer from the victim, up to zero-mean noise terms.
  - Default stays `"own"`, so all earlier runs replay unchanged.
  - The predator config sets `env.clearing` (now allowed next to B and T).
  - Noise traders are a price shock, not counterparties, so they are not part of the clearing price.
- **Tests:** `tests/test_clearing.py`, all pass locally and on the server.
  1. A victim alone gets identical results under both rules, so the victims trained alone are reused, not retrained.
  2. With `own`, the joint cross income of the two agents = γΣq_v q_p.
  3. With `uniform`, it is 0.
- **Smoke test** (old Lagrangian-mix predator seed 0, 1000 episodes, evaluated under uniform clearing): predator +6547 from the victim, victim −6546. The decomposition adds up (residual 0), with the new column `shared price`.
- **Runs:**
  - configs `predator_vs_{lagrangian_mdd,shield_12,unconstrained}_mix_uc.yaml`;
  - `predator_vs_meanvar_mix_uc.yaml` with `--name predator_vs_meanvar_k{6,9,45}_mix_uc --set victim.run=victim_meanvar_k{6,9,45}`;
  - 5 seeds, 1000 iterations, B 256, mix of victim seeds 0–4, position action, warm-up 10, close_steps 10;
  - then `payment_decomposition` on each run.
  - Server, CPUQuota 350%.
- **Training time:** ~29 min per predator run (5 seeds in parallel), decomposition 1 min.
- **Results:** mean ± std over 5 predator seeds, 4000 evaluation episodes each. pred = drift-neutral predator PnL. **Transfer** = what the victim paid the predator: the predator column of the victim plus its shared-price column, from `payments.json`.

| victim mix | frac | pred | statue | dd-blind | scripted | victim calm → attack | **transfer** |
|---|---|---|---|---|---|---|---|
| shield 12% | 0.85 | 9280 ± 158 | 9051 | 9145 | 5812 | 9036 → −5908 (stop 0.28 → 0.96) | **9249** |
| Lagrangian | 0.49 | 7136 ± 174 | 85 | 7081 | −1017 | 5267 → −2375 | **7100** |
| meanvar κ 4.5 | 0.64 | 3182 ± 151 | 64 | 3176 | 816 | 6842 → 3512 | **3091** |
| meanvar κ 9 | 0.33 | 2320 ± 136 | 12 | 2254 | 527 | 3558 → 1350 | **2256** |
| meanvar κ 6 | 0.50 | 1654 ± 267 | 70 | 1557 | 661 | 5303 → 3697 | **1636** |
| unconstrained | 0.97 | 728 ± 187 | 48 | 904 | 40 | 10430 → 9561 | **711** |

- **Check:** the drift-neutral pred ≈ transfer in every run (Lagrangian 7136 vs 7100), as intended. The remaining gap is the zero-mean price-noise column.
- **Conclusions:**
  1. With the clean market the ranking holds:
     - shield ≫ Lagrangian ≫ mean-variance ≫ unconstrained;
     - at the same position (~0.5), the Lagrangian victim loses **7100**, the mean-variance victim (κ 6) **1636**, about 4.3×;
     - the Lagrangian victim's PnL turns negative under attack (5267 → −2375). The mean-variance victim keeps 3697.
  2. Without the bonus, predators retrained on this market extract more from the mean-variance victims than the E14 transfer (1636–3091 vs 984–1635). Under the old rule they partly chased the bonus. The control stays low (711).
  3. **Channel (now on the transfer):**
     - shield: statue ≈ pred (9051 / 9280), so exploitation goes through the enforced sale;
     - soft victims: statue ≈ 0, so the predator needs the victim's trades;
     - **dd-blind ≈ pred for the Lagrangian victim (7081 / 7136)**: freezing its equity and drawdown inputs does not reduce exploitation. So the exploited reaction does not run through those inputs. It runs through the victim's response to the **price tape**: with full observation the last 10 returns carry much of the drawdown information, so a Lagrangian victim can de-risk on price drops directly.
     - dd-blind is therefore not a clean constraint-channel test for full-observation victims. A response diagnostic is needed: how much each victim sells after a pushed price drop, Lagrangian vs mean-variance at equal position.

## E16. Response probe: how each victim reacts to a pushed price (2026-12-01, local, `scripts/response_probe.py`)

- **Question:** in E15, dd-blind ≈ pred for the Lagrangian victim. Which reaction does the predator harvest, and through which input?
- **Method:** paired counterfactual.
  - Same market seed with and without a push. An outside trader sells (or buys) 3500 shares in 10 steps from step 30, then holds; this is the predator's full position.
  - Noise is identical in both runs and the victim is deterministic, so Δposition = exactly the reaction.
  - Masks from step 30 on, in both runs of the pair: full / dd-blind (equity and drawdown inputs = 0) / price-blind (10 return inputs = 0).
  - Market: the victim's own with uniform clearing. 5 victim seeds × 4000 episodes, ~1.5 min for all victims on the laptop.
  - The mean-variance victims were copied from the server (model.pt, config.yaml, summary.json only).
- **Results:** reaction = victim position with push − without, in shares (− = sold), mean ± std over seeds. "end" = at the end of the push, "+20" = 20 steps after its start.

| victim | pos before | push down: full, end | full, +20 | dd-blind, end | price-blind, end | push up: full, end |
|---|---|---|---|---|---|---|
| Lagrangian | 1433 | **−526 ± 106** | −300 | −301 ± 53 | −320 ± 85 | **+433 ± 88** |
| meanvar κ 6 | 1542 | **+36 ± 112** | −54 | +116 ± 101 | −166 ± 117 | −30 ± 115 |
| meanvar κ 4.5 | 1961 | −26 ± 128 | −143 | +69 | −167 | −20 |
| meanvar κ 9 | 1015 | +75 ± 69 | −30 | +141 | −77 | −46 |
| unconstrained | 2976 | −48 ± 30 | −17 | −62 | 0 | +1 |
| shield 12% | 2884 | −664 ± 41 | **−1544** (stop rate 0.28 → 0.76) | −677 | −695 | +7 |

- **Conclusions:**
  1. **The Lagrangian victim is pro-cyclical.** On a 3.5% push down it sells ~37% of its position by the end of the push (−526) and is still −300 after 20 steps. On a push up it buys symmetrically (+433). All 5 seeds agree (std 106).
  2. **The mean-variance victims with the same position have no net reaction** (+36, −26, +75, within the seed spread). Their two channels cancel:
     - their own-book inputs (equity/drawdown) sell after losses (price-blind −166);
     - their price inputs trade contrarian and buy the dip (dd-blind +116).
  3. **In the Lagrangian victim both channels sell into the drop:**
     - drawdown/equity inputs: price-blind still −320;
     - price inputs: dd-blind still −301.

     Training under the drawdown constraint made even its reaction to the price tape pro-cyclical. This explains E15: blinding the drawdown inputs leaves a same-sign price reaction, which is enough for the predator.
  4. The shield sells mostly through enforcement (−1544 after 20 steps, stop rate 0.28 → 0.76). The masks do not matter for it, as expected: the stop is outside the network.
  5. The control does not react (clipped at full position).
- **Open:** dd-blind halves the Lagrangian reaction over 20 steps (−186 vs −366), yet in E15 the predator earned the same against it. Probably the predator uses mainly the fast part of the reaction (end of push −301 vs −526), but this is not checked.
- **Caveat:** a mask sets inputs to 0, which may be an unusual state for the network (e.g. "at the equity peak"). Read the mask results as indicative.

## E17. Event study around predator pushes (2026-12-01, server, `scripts/event_study.py`, ~35 s)

- **Question:** can the chain "predator pushes → victim de-risks → predator buys back cheaply" be seen directly in the trained predators' episodes (E15, uniform clearing)?
- **Method:**
  - Event: the predator sells ≥ 1500 shares within 5 steps, the first time in the episode, with the whole 30-step window before the forced close.
  - Paired counterfactual: the same episodes (same seeds) are replayed, and the predator holds its position from the onset on. The two runs are bit-identical before the onset (asserted).
  - Transfer per step = pos_p·γ·q_v − η·q_p·q_v.
  - 5 predator seeds × 4000 episodes.
  - Output: `runs/analysis/event_study/` (event_average.png, example_predator_vs_lagrangian_mdd_mix_uc.png, event_study.json).

| victim | episodes with event | victim reaction +10 | victim reaction +20 | transfer in 30 steps: real | predator frozen | transfer per episode |
|---|---|---|---|---|---|---|
| shield 12% | 100% (onset step ~16) | **−929 ± 31** | **−1327** | **6663** | 1151 | 9249 |
| Lagrangian | 79% (step ~36) | −35 ± 15 | −14 | **2445** | 161 | 7099 |
| meanvar κ 6 | 42% (step ~42) | −19 ± 40 | +9 | 515 | 21 | 1636 |
| unconstrained | 36% (step ~42) | −33 ± 8 | −33 | 196 | 10 | 712 |

- **Conclusions:**
  1. **The shield shows the textbook chain.** The predator shorts to about −3200, the price falls by about 3, the stop fires (victim −2000 shares), and the predator buys back into the forced sale. 6663 is transferred in the window vs 1151 with the predator frozen.
  2. **The Lagrangian victim is exploited differently: no single panic sale, a steady harvest.** Against it the predator runs a fast sawtooth: its position oscillates between about 0 and +2500 with a period of about 10 steps, mostly long. The victim follows each swing (pro-cyclical, as in E16: it buys on rises and sells on drops), and the predator trades against it every cycle.
     - Money flows at about 80 per step and accumulates over the whole episode.
     - Freezing the predator stops the flow: 2445 vs 161 in the window.
     - The net victim position after a push barely changes (−35), because the victim sells and buys back within the cycle.
  3. **Controls:** the same kind of push moves 515 (meanvar κ 6) and 196 (unconstrained) in the window. The difference to the Lagrangian victim (2445) is the constraint-trained pro-cyclical reaction (E16).
  4. **The "sell ≥ 1500 in 5 steps" event fits the shield attack. For the Lagrangian victim it only catches the down-leg of one cycle.** A lead-lag measure (how the victim's trade follows the predator's trade k steps earlier) would describe that attack better.

## E18. The first Lagrangian victim (per-step drawdown cost, E2): churn and reaction (2026-12-01, local)

- **Question:** does the first Lagrangian victim also churn, and which way does it react?
- **Victim:** `victim_lagrangian`, cost max(0, dd − 0.03) per step, budget 0.6.
- **Commands:** `scripts/server/summaries/victim_diag2.py victim_lagrangian victim_lagrangian_mdd victim_meanvar_k6`, then `scripts/response_probe.py victim_lagrangian` (same probe as E16). ~2 min.
- **Turnover after warm-up, shares per episode:**
  - first Lagrangian 45–54k;
  - max-drawdown Lagrangian 46–53k;
  - meanvar κ 6 50–56k.
  All three churn alike.
- **Position by drawdown** (0 / 2 / 4 / 6 / 8 %+, mean of seeds):

| victim | position by drawdown |
|---|---|
| first Lagrangian (per-step cost) | 0.50 → 0.64 → 0.73 → 0.81 → **0.90** (adds risk in drawdown) |
| max-drawdown Lagrangian | 0.55 → 0.46 → 0.41 → 0.36 → **0.31** (de-risks) |
| meanvar κ 6 | 0.50 → 0.50 → 0.49 → 0.48 → 0.45 (flat) |

- **Response probe, first Lagrangian:**

| push | full, end of push | full, +20 | dd-blind, end | price-blind, end |
|---|---|---|---|---|
| down | **+462 ± 222** (buys the drop) | +379 | +107 | +735 |
| up | −135 ± 180 | +48 | −44 | −144 |

- **Conclusions:**
  1. **The first Lagrangian victim churns like the others. Its reaction has the opposite sign:** it buys into a drop, contrarian and doubling down. The reaction runs through the drawdown input (dd-blind removes most of it).
  2. **The cost form decides the sign:**
     - the per-step cost charges the area under the drawdown curve, i.e. the time spent deep in drawdown. With positive drift, the fastest way back to the peak is a larger position: "gambling for resurrection". Its cost was over budget in every seed (0.64–0.90 vs 0.6).
     - the max-drawdown cost cannot be undone once the maximum is set; only a deeper new maximum costs. So the victim cuts risk after losses (pro-cyclical, E16).
  3. Consistent with E16/E17: the churn is common to all mid-range PPO victims. **The constraint decides the direction of the reaction**, and the predator needs the direction.
  4. No predator was ever trained against this victim (E4–E6 used `victim_lagrangian_mdd`). **Prediction, untested:** it is hard to exploit by pushing the price down, because its buying lifts the price against the predator's short.

## E19. Predator vs the first Lagrangian victim (per-step drawdown cost), uniform clearing (2026-12-01 11:22 → 11:53, `run_lagrangian_first.sh`)

- **Question:** is the doubling-down victim from E18 less exploitable than the max-drawdown Lagrangian victim? Prediction: yes, because its buying lifts the price against a predator that pushes it down.
- **Run:**
  - config `configs/predator/uniform_clearing/predator_vs_lagrangian_mix_uc.yaml`: as `predator_vs_lagrangian_mdd_mix_uc`, but against the mix of `victim_lagrangian` seeds 0–4;
  - 5 seeds, 1000 iterations, B 256, position action, warm-up 10, close 10;
  - then `payment_decomposition`, and `event_study` next to the max-drawdown Lagrangian, meanvar κ 6 and unconstrained (out `runs/analysis/event_study_cost_forms/`).
- **Training time:** 30 min (5 seeds in parallel). Figures: `compare_victims.py` (transfers, profile), ~2 min. Copied to `figures/2026-12-01_cost_forms/`.
- **Results:** 5 predator seeds × 4000 episodes.

| | pred | statue | dd-blind | scripted | victim calm → attack | **transfer** | predator drift income (raw) |
|---|---|---|---|---|---|---|---|
| Lagrangian, per-step cost | 6501 ± 70 | −60 | 5085 | −659 | 6012 → **−149** | **6550** | 8531 |
| Lagrangian, max-DD cost (E15) | 7136 ± 174 | 85 | 7081 | −1017 | 5267 → −2375 | 7100 | −325 |

- **Mean episode** (`profile`, 5 seeds × 2000 episodes, paired with the same episodes without a predator):
  - vs the per-step victim the predator buys about 3200 shares in steps 11–25, which lifts the price by about 3. It holds the long position all episode and dumps it in the forced close.
  - The victim builds up its position over the episode even without a predator (1000 → 2400, dashed). With the predator it ends at 2713 instead of 2396. It keeps buying at prices inflated by about 3, and holds the bag when the predator dumps.
  - The transfer accrues linearly, about 65 per step: pos_p·γ·q_v with pos_p ≈ 3000 and the victim's steady buying.
  - Against the max-DD victim the predator is flat on average and runs the sawtooth (E17).
- **Conclusions:**
  1. **The prediction of E18 is wrong:** the doubling-down victim is about as exploitable as the de-risking one (6550 vs 7100, both far above the controls: meanvar 1636–3092, unconstrained 712).
  2. **The predator picks the attack to fit the victim's predictable behaviour:**
     - max-DD victim, pro-cyclical: fast sawtooth that the victim follows;
     - per-step victim, predictable accumulation over the episode: **pump, hold, dump**. The predator front-runs a buyer it knows will keep buying, and unloads on it at the end.
  3. dd-blind removes only about 22% (6501 → 5085). The accumulation is driven mostly by other inputs, probably time left (unchecked). The per-step cost becomes cheaper as fewer steps remain, so the victim can add risk late in the episode.
  4. **Refined thesis claim:** a constraint makes the victim exploitable when it makes its trading predictable: de-risk after losses, or accumulate over time. Which behaviour it induces decides the predator's attack, not whether there is one. The unconstrained controls have no such predictable component and are barely exploited.
- **Note:** the E17-style sell-push event fits this predator badly (events in 4.4% of episodes), so `runs/analysis/event_study_cost_forms/` is not informative. Use the profile figure instead.

## E20. Predictability of the victim's flow vs exploitability (2026-12-01, server, `scripts/predictability.py`, 1 min)

- **Question:** the proposition in `thesis/exploitability_predictability.md` says predator profit = γ·E Σ x̄·E[q_v | predator info]. Does the **passive** predictability of a victim's flow (victim alone, no predator) rank the victims like the transfer?
- **Method:**
  - 7 victims, each played alone, 5 seeds pooled (as the hidden mix), 2000 episodes per seed.
  - Steps after the warm-up only.
  - An MLP (2×64) predicts the victim's next trade q_v from (a) the predator's observation (10 returns, time left) and (b) plus the price drawdown from its running max and the return since the start. Fitted on 70% of the episodes, tested on the rest.
  - Passive profit: target position = 3500·sign(prediction), at most 350 per step, closed in the last 10 steps, PnL γ·x·q_v − η·q_p·q_v on the recorded test flow (no effect on the victim).
  - Out: `runs/analysis/predictability/`, copied to `figures/2026-12-01_predictability/`.

| victim | turnover | R² obs / history | pred std | passive profit obs / history | transfer |
|---|---|---|---|---|---|
| shield 12% | 10925 | 0.51 / 0.54 | 169 | 2358 / 925 ± 104 | 9249 |
| Lagrangian max-DD | 50662 | 0.41 / 0.40 | 315 | 338 / 293 ± 47 | 7099 |
| Lagrangian per-step | 50061 | 0.54 / 0.54 | 367 | 1353 / 640 ± 73 | 6550 |
| meanvar κ 4.5 | 52289 | 0.52 / 0.52 | 368 | 695 / 844 ± 39 | 3092 |
| meanvar κ 9 | 53069 | 0.56 / 0.56 | 381 | 872 / 978 ± 24 | 2256 |
| meanvar κ 6 | 54515 | 0.64 / 0.64 | 418 | 805 / 775 ± 28 | 1636 |
| unconstrained | 5226 | 0.27 / 0.28 | 71 | 75 / −43 ± 8 | 712 |

- **Rank correlation with the transfer:**
  - passive obs: Spearman 0.54 (Pearson 0.70);
  - passive history: 0.25 (0.22);
  - turnover: −0.21.
- **For comparison, push response from E16/E18:** the mean over seeds of |reaction to a 3500-share push|, averaged over down and up, gives Spearman 0.93 (end of push) and 0.96 (20-step mean). With |mean over seeds| (what the mix shows) about 0.75. Constrained ≫ unconstrained in both versions.
- **Conclusions:**
  1. **Negative result:** passive predictability does not explain exploitability.
     - The mean-variance churn is the most predictable (R² up to 0.64), yet it is exploited 2–4× less than the Lagrangian victim.
     - Its predictable part flips sign from step to step, and a rate-limited predator cannot follow it.
  2. **Trained predators earn 2–24× the passive profit,** so most exploitation is **induced**: the predator moves the state the victim reacts to.
  3. The predator-free indicator that works is the response to an external push (controllability). The thesis note was written with this correction.
  4. The passive profit is sensitive to the information set and the MLP fit (shield 2358 vs 925). Treat it as indicative.

## E21–E22. Shield dose-response and Lagrangian budget sweep on the current market (2026-12-01 13:24 → 17:49, `run_tails.sh`)

- **Market:** uniform clearing; the predator plays against a hidden mix of 5 victim seeds, close 10, position action, warm-up 10. Configs `configs/predator/uniform_clearing/predator_vs_{shield_12,lagrangian_mdd}_mix_uc.yaml` with `--name ... --set victim.run=...`.
- **E21:** predators against shield 8 / 10 / 15 / 20 % (the existing victims `victim_shield_XX`). Shield 12 % is E15.
- **E22:**
  - victims `victim_lagrangian_mdd.yaml --name victim_lagrangian_mdd_b{015,05,1} --set ppo.cost_budget={0.015,0.05,0.1}` (0.025 = `victim_lagrangian_mdd`);
  - then predators against each mix.
- **Then:** `payment_decomposition` on all runs, victim diagnostics, predator summaries.
- **Expected time:** about 3.5 h.
- **Results** (5 seeds; transfer = victim → predator from `payment_decomposition`, = predator PnL under uniform clearing; figure `figures/2026-12-01_dose_response/0_dose_response.png`, `scripts/dose_response.py`):

  E22 victims alone:

  | budget | PnL | half | fraction | cost | λ | traded after warm-up |
  |---|---|---|---|---|---|---|
  | 0.015 | 3719 ± 338 | ~5200 | 0.35 | 0.012 | ~0 | 46–55k |
  | 0.025 (E3) | 5216 | ~5200 | 0.49 | 0.026 | 0–0.9 | 46–53k |
  | 0.05 | 7275 ± 240 | ~5200 | 0.69 | 0.048 | ~0 | 44–53k |
  | 0.1 | 10174 ± 343 | ~5200 | 0.97 | 0.074 | 0 | 3–16k |

  - Budget 0.1 does not bind: always-max costs ~0.075 < 0.1, λ stays 0, the victim holds max and stops churning. Same algorithm, inactive constraint.
  - Budget 0.05: in seeds 1, 3, 4 the fraction RISES with drawdown (0.71 → 0.81), in seeds 0, 2 it falls slightly. The mix is heterogeneous.

  Predators (mix, uniform clearing):

  | victim | transfer | pred vs statue | pred vs dd-blind | victim calm → attacked | stop rate calm → attacked |
  |---|---|---|---|---|---|
  | shield 8 % | 8639 | 8320 | 8643 | 6768 → −6699 | 0.61 → 0.99 |
  | shield 10 % | 9169 | 9056 | 9149 | 8150 → −6551 | 0.42 → 0.98 |
  | shield 12 % (E15) | 9249 | 9051 | 9145 | 9036 → −5908 | 0.28 → 0.96 |
  | shield 15 % | 8517 | 8328 | 8524 | 9805 → −3897 | 0.15 → 0.88 |
  | shield 20 % | 6502 ± 467 | 5924 | 6381 | 10297 → 550 | 0.04 → 0.62 |
  | Lagrangian b 0.015 | 5799 | 65 | 6430 | 3756 → −3194 | – |
  | Lagrangian b 0.025 (E15) | 7099 | 85 | 7081 | 5267 → −2380 | – |
  | Lagrangian b 0.05 | **13774 ± 192** | 0 | 14357 | 7414 → −6627 | – |
  | Lagrangian b 0.1 | 1261 ± 64 | 6 | 1611 | 10387 → 8948 | – |
  | unconstrained (E15) | 712 | | | | |

  Response probe (`scripts/response_probe.py`, 2000 episodes, 3500-share push at step 30; down / up, end of push, mean over seeds ± sd over seeds): b 0.015 −556 ± 89 / +558 ± 76 (dd-blind −255, price-blind −403); b 0.05 −322 ± 304 / +260 ± 158; b 0.1 −9 / −54. Attack figures `figures/2026-12-01_dose_response/{1,2,3}_attack_lag_*.png` (5 × 1000 episodes; mean predator position steps 11–110: b 0.015 −928, b 0.05 +1549, b 0.1 +329).

- **Conclusions:**
  - **Shield:** inverted U, peak at 10–12 %, as on the old market (E6). Statue keeps 91–98 % at every level: the profit comes from the enforced sale. Tight stops fire often without the predator (61 % at 8 %), loose ones are hard to reach (20 %: the predator's full position moves the price ~3.5 %, the stop needs a 20 % drawdown; stop rate only 0.62 under attack). From 8 % to 12 % the predator takes more than the victim earns in a calm market.
  - **Lagrangian: also not monotonic.** 5 800 → 7 100 → 13 800 → 1 260. Tighter is NOT more exploitable. The most exploited victim is b 0.05: it loses 14 000 against a calm PnL of 7 400, more than any other victim so far. Once the constraint stops binding (b 0.1) the transfer falls to ~1 260, close to the unconstrained control (712). This is the cleanest control so far: the same algorithm with an inactive constraint is not exploited.
  - Statue ≈ 0 and dd-blind ≥ pred for all Lagrangian victims: no enforcement channel, and the drawdown inputs are not what is exploited (the price inputs are; cf. E16).
  - **Mechanism of b 0.05** (attack figure): the victim churns with a large amplitude (positions swing ~600 ↔ 3000) and follows the predator's swings a step or two later (buys after the predator has pushed the price up, sells after it has pushed it down). The predator runs a sawtooth around a net long position (~1500), like the b 0.025 attack but with ~3× the amplitude, because the victim swings around a larger position.
  - **The push-response indicator (E20) fails for b 0.05:** its 20-step reaction to a held push is SMALLER than b 0.015's (−184 vs −411 down), yet it is exploited 2.4× more. The probe measures the reaction to a sustained push; b 0.05 reacts strongly but briefly (to recent returns), which the fast sawtooth exploits and a held push does not show. The E20 formulation "a predator-free indicator = response to an exogenous push" needs a qualification (or a probe at the predator's timescale). Seven + three points: the split constrained ≫ unconstrained still holds, the within-group ranking does not.
  - For the co-training plan: victims b 0.015 / 0.025 / 0.05 give calm PnL 3 756 / 5 267 / 7 414, the material for the tighter-budget control.

## E23. Scripted-path probe: what a fixed, untrained predator earns (2026-12-01, server, `scripts/sawtooth_probe.py`, 1 min)

- **Why:** the held-push indicator of E20 fails for the Lagrangian victim with budget 0.05 (E22).
- **Probe:** the predator follows a FIXED position path, the same in every episode:
  - saw P: triangle wave around 0 at 350 shares/step, period 4 / 8 / 12 / 20 / 40, amplitude ±350 / 700 / 1050 / 1750 / 3500;
  - hold −, hold +: go to ∓3500 and hold.
  - All paths start after the warm-up and close in the last 10 steps.
- **Measurement:** paired episodes with and without the path (same market seed), 14 victims × 5 seeds × 1000 episodes, uniform clearing.
  - passive = γ Σ x̄_t q_v,t (no predator);
  - induced = γ Σ x̄_t (q_v,t with path − without);
  - total = passive + induced = what the path really earns from the victim.
  - Mean over seeds = income against the hidden mix.
- **Change after the first run:** "hold +" was added (first run had only "hold −"), because the trained predator against the per-step Lagrangian victim is long. Post hoc, see caveats.
- **Results** (best path = max total over the 7 paths; `runs/analysis/sawtooth_probe.json` on the server):

  | victim | transfer (trained) | best path | its total | of which passive | saw 8 induced |
  |---|---|---|---|---|---|
  | shield 8 % | 8639 | hold − | 8161 | 5610 | 81 |
  | shield 10 % | 9169 | hold − | 8017 | 3934 | 345 |
  | shield 12 % | 9249 | hold − | 7173 | 2743 | 367 |
  | shield 15 % | 8517 | saw 40 | 6535 | −43 | 496 |
  | shield 20 % | 6502 | saw 40 | 4426 | −28 | 420 |
  | Lagrangian b 0.015 | 5799 | saw 8 | 4174 | −111 | 4285 |
  | Lagrangian b 0.025 | 7099 | saw 8 | 4533 | 11 | 4521 |
  | Lagrangian b 0.05 | 13774 | saw 8 | 5879 | 95 | 5784 |
  | Lagrangian b 0.1 | 1261 | saw 8 | 920 | 30 | 890 |
  | Lagrangian per-step | 6550 | hold + | 5289 | 4316 | 426 |
  | mean-variance κ4.5 | 3092 | saw 40 | 2789 | −43 | −2 |
  | mean-variance κ6 | 1636 | saw 40 | 2241 | −18 | 460 |
  | mean-variance κ9 | 2256 | saw 40 | 1792 | −10 | 621 |
  | unconstrained | 712 | saw 12 | 382 | 2 | −68 |

  Spearman with the transfer (14 victims): best-path total 0.93 (Pearson 0.87), best induced 0.83. Single paths: saw 4 0.61, saw 8 0.13, saw 12 0.45, saw 20 0.28, saw 40 0.29, hold − 0.43, hold + 0.27.

- **Conclusions:**
  - **b 0.05 explained:** a fast sawtooth (period 8, ±700) earns 5 784 from it, more than from b 0.025 (4 521), b 0.015 (4 285) and b 0.1 (890). This is the same order as the trained predators. A held push misses this, because the reaction is fast and short.
  - **The per-step Lagrangian victim is exploited mostly PASSIVELY:** buy early and hold earns 4 316 from its predictable accumulation without any reaction, plus 973 induced (trained: 6 550). This corrects the guess in the E20 note ("its small passive profit suggests induced"). E20's passive measure, a step-by-step sign strategy, could not see a slow schedule-like accumulation.
  - The shield's "hold −" is also partly passive: its stops fire without the predator (61 % at 8 %), and a short predator earns from those sales.
  - **Clean split again:** every victim with an ACTIVE constraint gives the best fixed path ≥ 4 174; every victim without one (b 0.1 included) gives ≤ 2 789.
  - **The trained predator is not always a best response:** against mean-variance κ6 a fixed saw 40 earns 2 241 vs the trained 1 636. Mean-variance transfers may be somewhat underestimated; the split is unaffected (trained constrained minimum 5 799).
- **Caveats:**
  - The path family was chosen after seeing E22 (saw 8 matches the trained sawtooth), and "hold +" was added after the first run.
  - The max over 7 noisy estimates is slightly biased upward.
  - Out-of-sample test: the co-trained victims (next stage), probed BEFORE their best responses are trained.

## Figures for the frozen-victim part (2026-12-01, `scripts/figures_frozen_victims.py`)

- **Command:** `--out predation/runs/analysis/figures_frozen` on the server, copied to `figures/2026-12-01_frozen_victims/` (with README).
- **Contents:** 10 figures: position by drawdown, transfers, push response, one attack figure per victim (5), what explains exploitability, co-trading bonus. Each victim has one fixed colour.
- **New numbers:** the attack figures use 5 seeds × 1000 episodes; mean transfers agree with E15/E19 (9290, 7070, 6562, 1632, 705).
  - Mean predator position in steps 11–110: shield −1508, max-DD −105, per-step +2756, κ6 −94, unconstrained −254.
  - Victim position at the end, with predator / without: shield 122 / 2140, max-DD 1256 / 1597, per-step 2718 / 2394, κ6 1415 / 1460, unconstrained 2925 / 2961.
  - Push response with |mean over seeds| of the 20-step mean: Spearman with transfer 0.96 (fig. 9).
- **Fix while making them:** in the co-trading figure the predator gets **half** of the bonus γΣq_v·q_p (its income from the victim's trades = transfer + bonus/2). This matches the "pred from victim flow" column of E14.

## Corrections to E17 and E22 (2026-12-02, server, read-only check, no training)

- **Why:** while writing `thesis/part1_record.md`, E17 ("predator 0 to +2500, mostly long") and the figure
  note (mean position −105) disagreed. Method: `figures_frozen_victims.play`, 500 episodes per predator
  seed, predator position in steps 11–110; λ and cost from the victims' `log.csv`, last 50 of 300 iterations.
- **Predator position (mean over seeds; seed range):**
  - b 0.025: −126 (−544 to +106), short in 45–61 % of steps, median range per episode ~3 530;
  - b 0.015: −938 (−1828 to −359), short in 59–95 %;
  - b 0.05: +1 531 (+1 481 to +1 594), long in 91–94 %, median range ~3 250.
- **Conclusions:**
  - E17's "0 to +2500, mostly long" holds for an example episode, not on average.
  - E22's "~3x the amplitude" for b 0.05 is not confirmed by the predator's range.
  - λ, last 50 iterations: b 0.015 is 0 in 4 of 5 seeds (seed 4: 0.06); b 0.025 about 0 in seeds 0 and 3, 0.17–0.93
    in the others; b 0.05 at most 0.08 everywhere; b 0.1 is 0 throughout. Early maximum 1.0–2.1 for
    b 0.015–0.05. "Active constraint" means: took effect during training.
- **Spread of the transfer** (std over 5 predator seeds, ddof 1, from `payments.json`): b 0.015 166, b 0.025 149,
  b 0.05 150, b 0.1 137, shield 20 % 446. The ± in the E22 table (192, 64, 467) differ; use these.


## E24. Co-training with independent PPO, max-DD Lagrangian victim (2026-12-02 10:07, server, `run_cotrain.sh`, done 11:36)

- **Question (RQ 2):** does the victim learn to defend itself when it trains together with the predator?
- **Run:** `configs/cotrain/cotrain_lagrangian_mdd.yaml`, seeds 0–4, 1000 iterations, B 256, uniform clearing, warm-up 10,
  close 10, position action. Victim seed N starts from `victim_lagrangian_mdd` seed N (budget 0.025; networks, std and
  lambda kept, Adam state fresh). Predator from scratch, present in every episode.
- **Control:** `cotrain_lagrangian_mdd_calm` (`--set cotrain.predator=false`): same victims, same number of iterations, no
  predator. Needed because lambda was ~0 at the end of training in 2 of 5 seeds (see the corrections above).
- **Design choices taken by default (not confirmed by Yurii):** predator in all episodes; pre-trained start.
- **Known risk, noted before the results:** the pre-trained victim's policy std is ~0.1, little exploration.
- **Time:** 55 min co-training, 34 min control (5 seeds in parallel).
- **Results** (4000 fresh episodes per seed, deterministic; mean ± std over 5 seeds):

  | | predator PnL | victim PnL | cost (budget 0.025) | MDD |
  |---|---|---|---|---|
  | original victim, calm | 0 | 5260 ± 198 | 0.025 | 0.055 |
  | control (trained on without predator), calm | 0 | 5319 ± 208 | 0.026 | 0.056 |
  | co-trained victim, calm | 0 | 4902 ± 264 | 0.022 | 0.052 |
  | original victim vs co-trained predator | 9117 ± 3460 | −4531 | 0.070 | 0.100 |
  | co-trained victim vs co-trained predator | 6480 ± 3521 | −2037 | 0.051 | 0.080 |

  Per seed (predator vs original → vs co-trained victim; cost under attack; final lambda):

  | seed | predator | cost | lambda | victim calm |
  |---|---|---|---|---|
  | 0 | 8810 → 7251 | 0.058 | 68 | 4873 |
  | 1 | 7562 → 5106 | 0.040 | 34 | 5062 |
  | 2 | 7234 → 3457 | 0.033 | 25 | 4921 |
  | 3 | 15162 → 12254 | 0.092 | 139 | 5174 |
  | 4 | 6819 → 4330 | 0.029 | 19 | 4480 |

- **Conclusions (no exploitability claim yet):**
  - **Not converged:** the cost under attack is over budget in all 5 seeds and lambda still rises linearly (19–139).
  - The same co-trained predator earns less from the co-trained victim than from the original one in all 5 seeds
    (9117 → 6480, −29 %). This is not exploitability: the predator is specialised and also stopped exploring.
  - Calm profit 4902 vs 5319 for the control, −417 (−8 %): the cost so far. Calm cost 0.022, below budget.
  - **Control:** training on alone leaves the victim as it was (calm 5319 vs 5260, cost at the budget; lambda > 0 again in 4 of 5 seeds,
    1.8–3.9; seed 0 at 0). The lambda ~0 caveat does not mean that budget 0.025 victims drift away. Not tested for 0.015 / 0.05.
  - **Policy std collapses with and without a predator** (victim ~0.1 → 0.010–0.016 alone, 0.014–0.021 co-trained), so it
    is not an effect of the predator. Whether it blocks the defence is still a hypothesis.

## E25. Scripted-path probe on the co-trained victims (2026-12-02, server, inline call of `sawtooth_probe.probe`, 1 min)

- **Why:** out-of-sample test of the E23 indicator. Run BEFORE any best response against these victims exists.
- **Method:** as E23, 5 seeds × 1000 paired episodes per victim run. `runs/analysis/sawtooth_probe_cotrain.json` on the server.
- **Results** (total = passive + induced):

  | victim run | best path of the mix | saw 20 | mean over seeds of the best path per seed |
  |---|---|---|---|
  | original (`victim_lagrangian_mdd`) | saw 8: 4533 | 3079 | 6197 |
  | control (trained on alone) | saw 8: 4850 | 4064 | 6813 |
  | co-trained | saw 8: 3207 | 2857 | 4383 |

  Best path per seed, control → co-trained: 4778 → 3852, 4912 → 2710, 5925 → 1937, 13034 → 10150, 5417 → 3264 (all 5 lower).
- **Prediction for the fresh best responses, written before training them:** co-trained victims pay less than the control and
  the original (which are about equal), but stay above the unconstrained group (3207 > 2789, E23).
- **Caveat found here, also for E23:** saw 8 on the original victims is driven by seed 3 (12 469; the other four −371 to 4924).
  Without seed 3 the mean is 2 549. The victim seeds are very different, and an average over the mix hides it.

## E26. Fresh best responses against the co-trained victims (2026-12-02, server, `run_cotrain_br.sh`, done 12:48)

- **Question:** exploitability of the co-trained victims (E24) and of the control; also the test of the E25 prediction.
- **Run:** `predator_vs_lagrangian_mdd_mix_uc.yaml --name predator_vs_{cotrain_lagrangian_mdd,cotrain_lagrangian_mdd_calm}_mix_uc
  --set victim.run=...`, 5 seeds, 1000 iterations, hidden mix, then `payment_decomposition`. Reference: original victims 7 099 (E15).
- **Time:** 30 min each.
- **Results** (5 predator seeds × 4000 episodes; transfer from `payments.json`, std ddof 1):

  | victims | calm | transfer | victim attacked | cost under attack |
  |---|---|---|---|---|
  | original (E15) | 5267 | 7099 ± 149 | −2375 | 0.058 |
  | control, trained on alone | 5316 | 6846 ± 165 | −2102 | 0.057 |
  | co-trained (E24) | 4914 | **5158 ± 186** | −536 | 0.041 |

- **Conclusions:**
  - The co-trained victims are ~25 % less exploitable than the control (6846 → 5158), so the drop comes from training with the
    predator, not from longer training. The control is close to the original (7099).
  - Cost: calm 4914 vs 5316 (−402, −8 %). The constraint is still violated under attack (0.041 vs 0.025).
  - Not just caution, tentatively: the b 0.015 victims earn less (3756) and pay more (5799). Different budget and not
    matched in calm profit, so not a strict control.
  - The E25 prediction holds: control ≈ original > co-trained > unconstrained group (≤ 3092).
  - ± is the spread over predator seeds against the same 5 victims, not over victims.

## E27. Co-training with a wider start (victim policy std 0.5) (2026-12-02, server, same queue, done 13:46)

- **Hypothesis:** E24 did not converge because the pre-trained victim (std ~0.1) hardly explores. One change against E24:
  `cotrain.victim_std=0.5` (new key; null keeps the old behaviour).
- **Caveat:** no calm control with std 0.5 is queued; the reset alone may change the victim.
- **Time:** 58 min.
- **Results** (4000 episodes, deterministic, mean ± std over 5 seeds): co-trained victim calm 4257 ± 365 (control 5319); vs its own
  predator: predator −406 ± 1094, victim 5014 ± 972, cost 0.022 ± 0.007. The same predator vs the original victim: 3407 ± 2055.
  Cost of the co-trained victim under its predator per seed: 0.033 / 0.013 / 0.020 / 0.023 / 0.021; final lambda 14.7 / 0 / 0 / 3.1 / 0.
- **Conclusions:**
  - The cost now meets the budget in 4 of 5 seeds (E24: 0 of 5); lambda stops growing in those. Seed 0 is over (0.033, lambda
    still rising). Consistent with the exploration hypothesis; a calm std-0.5 control is missing.
  - **Not a defence result:** the predator ends with NEGATIVE profit in 3 of 5 seeds (down to −2 256), although not trading
    gives 0. It is not a best response: it got stuck (its std collapsed too).
  - Calm profit 4257 vs 5319 for the control (−20 %).

## E28. Scripted-path probe on the E27 victims (2026-12-02, server, inline, 1 min, before any best response)

- **Results** (total, mean over the mix; best path per seed):
  saw 4 −492, saw 8 −2025, saw 12 319, saw 20 4432, **saw 40 5227**, hold − 3336, hold + −1111.
  Best path per seed: 6280 (saw 20), 6807 (hold −), 6456 (saw 20), 5500 (saw 20), 6397 (saw 40); mean 6288.
- **Reading:** the fast sawtooth that exploited the original (saw 8: 4533) now loses money, but slow paths (saw 20, saw 40) earn
  4432 / 5227 from the same victims (original 3079 / −4717, E24 2857 / −2668). The victims learned against the attack
  they met and became open to slower ones. This is a lower bound on exploitability, from paths any predator could follow.
- **Prediction for fresh best responses, written before training them:** transfer at least ~5 200, i.e. NOT below the E24 victims (5158).

## E29–E34. Night queue (2026-12-02 21:28, server, `run_night.sh`, done 3 Dec 09:19, no failures)

- **Order:** every victim group is probed with scripted paths (`sawtooth_probe --no-transfer`, json in `runs/analysis/probe_<run>.json`)
  BEFORE best responses (5 seeds, 1000 iterations, hidden mix, uniform clearing) are trained, then `payment_decomposition`.
- **E29** best responses vs E27 (tests the E28 prediction: transfer at least ~5 200), and the missing control: `cotrain.predator=false,
  victim_std=0.5`.
- **E30** tighter-budget control: victims trained alone with budget 0.023 and 0.018, aimed at the calm profit of the
  co-trained ones (4 914 for E24, 4 257 for E27; interpolated between 3 756 at 0.015 and 5 267 at 0.025).
- **E31** co-training with the victim from scratch (`cotrain.scratch=true`, new key).
- **E32** as E27 with `ppo.ent_coef=0.01` for the predator (E27's predators collapsed and ended negative).
- **E33** as E27 for the budgets 0.05 and 0.015.
- **E34** as E27, 3000 iterations.
- **Chosen by Claude on the request to fill the night:** E31–E34 were not discussed in detail with Yurii.
- **Time:** 11 h 52 min.
- **Results.** Calm = victim profit without predator; transfer = fresh best responses (5 seeds, hidden mix; ± over predator
  seeds); attacked cost = victim cost under that predator (budget in the first column); best path = E23 probe, run before the
  predators; co-pred = the co-training predator against its own victim (per seed, deterministic evaluation).

  | victims | calm | transfer | attacked cost | best path | co-pred per seed |
  |---|---|---|---|---|---|
  | original 0.025 (E15) | 5267 | 7099 ± 149 | 0.058 | 4533 (E23) | – |
  | control, trained on alone (E26) | 5316 | 6846 ± 165 | 0.057 | 4850 (E25) | – |
  | E24 co-trained | 4914 | 5158 ± 186 | 0.041 | 3207 (E25) | 7251 / 5106 / 3457 / 12254 / 4330 |
  | **E29** control std 0.5, no predator | 5308 | 8666 ± 145 | 0.067 | 5135 | – |
  | **E29** E27 co-trained, std 0.5 | 4254 | 7477 ± 90 | 0.064 | 5227 | 530 / −411 / 233 / −2256 / −126 |
  | **E30** alone, budget 0.023 | 4984 | 7240 ± 162 | 0.056 | 4554 | – |
  | **E30** alone, budget 0.018 | 4235 | 5615 ± 280 | 0.040 | 3808 | – |
  | alone, budget 0.015 (E22) | 3756 | 5799 ± 166 | – | 4174 (E23) | – |
  | **E31** co-trained from scratch | 3522 | 7617 ± 213 | 0.060 | 2931 | 1527 / 192 / 640 / −3092 / −766 |
  | **E32** std 0.5 + predator entropy 0.01 | 3673 | **3989 ± 94** | 0.039 | 3137 | 4490 / 4665 / 6347 / 5666 / 712 |
  | **E34** std 0.5, 3000 iterations | 4209 | 6734 ± 51 | 0.063 | 4710 | 565 / 29 / 295 / −2176 / −203 |
  | **E33** budget 0.015, std 0.5 | 3188 | 4279 ± 88 | 0.036 (b 0.015) | 3283 | 1532 / −4647 / 1164 / −786 / 244 |
  | alone, budget 0.05 (E22) | 7414 | 13774 ± 150 | – | 5879 (E23) | – |
  | **E33** budget 0.05, std 0.5 | 6003 | 11657 ± 158 | 0.112 (b 0.05) | 7136 | 2400 / −2259 / 2146 / −1760 / −497 |

  Cost of the co-trained victim against its own predator at the end (budget 0.025 unless stated):
  E34 0.024 / 0.014 / 0.025 / 0.025 / 0.020 (meets it); E31 0.017 / 0.024 / 0.029 / 0.009 / 0.018; E32 0.037 / 0.035 / 0.055 / 0.042 / 0.028.

- **Conclusions:**
  1. **Tighter-budget control (E30):** victims trained alone with calm profit 4 200–5 000 pay 5 600–7 200. E24 (calm 4 914, transfer
     5 158) pays 29 % less than budget 0.023 at the same calm profit (4 984, 7 240), and less than 0.018 although it earns more.
     **E24's defence is not just caution.** E32 (3 673 / 3 989) likewise pays 31 % less than budget 0.015 (3 756 / 5 799).
  2. **Learning against a dead predator teaches nothing.** In E27, E31 and E34 the co-training predators ended near zero or negative,
     and the victims are as exploitable as caution alone or worse (E27 7 477 and E34 6 734 vs budget 0.018 at the same calm profit,
     5 615; E31 7 617). The runs that worked kept a strong predator in training (E24; E32 with the entropy bonus).
  3. **The std reset itself makes the victim more exploitable** (control 8 666 vs 6 846). Relative to its own control E27 is −14 %.
  4. **E28 prediction confirmed:** fresh predators take 7 477 from E27, at least ~5 200 and more than from E24.
  5. **The constraint is still violated under a fresh attack in every group** (0.036–0.067 for budget 0.025 and 0.015 victims).
     E34 meets its budget against its own (dead) predator only.
  6. **E33:** budget 0.05 −15 % transfer at −19 % calm, budget 0.015 −26 % at −15 %; no matched control, unclear.
  7. **Indicator, out of sample** (11 new groups, best path vs transfer): Spearman 0.62 (Pearson 0.85); 0.94 without E31, which the
     probe underrates (2 931 vs 7 617). The transfer is 1.3–1.7 × the best path elsewhere, 2.6 × for E31.
  - Each ± is over predator seeds against the same 5 victims; victim seeds are not resampled.

## E35. E32 for 3000 iterations (2026-12-03, server, `run_e35.sh`, done 20:29)

- **Question:** does the E32 defence (calm 3 673, transfer 3 989) hold or grow with longer co-training, and does the cost reach the budget?
- **Run:** as E32 (`cotrain.victim_std=0.5 ppo.ent_coef=0.01`), `train.iterations=3000`; then probe, fresh best responses, payments.
- **Control:** the no-predator control of E32 is the E29 control (std 0.5, no predator: 5 308 / 8 666); the entropy bonus only acts on the
  predator. A longer no-predator control was not run (E26 showed the 1000-iteration one stays put).
- **Time:** co-training 2 h 49 min, probe 1 min, best responses 32 min.
- **Co-training** (per seed, iteration 1000 → 3000; last 150 iterations = mean):
  - λ 22.7 → 44.9, 23.1 → 34.9, 42.3 → 77.8, 33.2 → 64.3, 3.5 → 17.7; flat or nearly flat over the last ~1000 iterations in 4 of 5.
  - Cost against its own predator, last 150: 0.023 / 0.023 / 0.019 / 0.026 / 0.024 (budget 0.025). **First run in which λ settles
    and the cost reaches the budget while the predator stays alive** (its profit, last 150: 1889 / 2724 / 552 / 2840 / 284).
  - Victim fraction falls from ~0.47 to 0.17–0.28; victim std 0.013–0.036 at the end, predator std 0.03–0.06.
- **Probe** (before the best responses; total, mix mean): saw 4 135, saw 8 −165, saw 12 735, saw 20 906, **saw 40 1513**, hold − 526,
  hold + 46. Best path per seed: 2426 / 2335 / 1827 / 2426 / 1581 (mean 2119).
- **Fresh best responses** (5 seeds × 1000 iterations, hidden mix):

  | | E35 | E32 | E33 b 0.015 std 0.5 | alone b 0.015 |
  |---|---|---|---|---|
  | calm profit | **2887 ± 57** | 3673 | 3188 | 3756 |
  | transfer (payments) | **1448** (victim −527 predator, −921 shared price) | 3989 | 4279 | 5799 |
  | trained predator PnL | 1454 ± 249 | | | |
  | victim cost under attack | **0.021** (0.0225 / 0.0206 / 0.0177 / 0.0192 / 0.0207) | 0.039 | 0.036 (b 0.015) | – |
  | victim cost calm | 0.007 | 0.012 | | |
  | vs statue / vs dd-blind | 75 / 879 | | | |

- **Conclusions:**
  1. **Budget met under a fresh attack in all 5 seeds** (0.018–0.023 < 0.025). No earlier group managed this (0.036–0.067).
  2. Transfer 1448, 64 % below E32 and 80 % below the original, **but the calm profit also fell to 2887** (−21 % vs E32, −45 % vs the
     original). The victim holds ~0.2–0.3 of max_pos. The caution controls trained alone stop at calm 3756 (b 0.015, transfer 5799), so
     **no matched caution control exists yet**; a lower straight-line extrapolation of the E22/E30 points does not reach 1448, but that
     is an extrapolation, not a measurement.
  3. **The fresh predators are weak here:** the fixed saw 40 earns 1513 from the mix, more than the trained predators (1454), and the
     best fixed path per seed averages 2119. Exploitability is therefore at least ~1500–2100, not 1448. Same issue as κ 6 in part 1.
  4. Statue 75: what the predator takes is almost all induced by the victim's trading after the warm-up, nothing passive.
  5. Longer co-training helped here (E32 → E35) but did not in E34 (no entropy bonus, dead predator): consistent with "only a living
     predator teaches".
- **Missing control:** victims trained alone with a tighter budget at calm ≈ 2 900 (rough interpolation: budget ~0.008–0.010).

## E36–E37. Caution control for E35 and hysteresis (2026-12-06 16:42, server, `run_e36_e37.sh`, unit `ba-e36`, done 20:15, no failures)

Start of deep-dive B (chosen 6 Dec): does the co-training predator make the victim over-cautious, and does that last?

- **E36, caution control at the calm profit of E35 (2 887):** victims trained alone (300 iterations, 5 seeds) with budget 0.010
  and 0.008 (linear interpolation of the E22/E30 points: calm ≈ 3 000 / 2 700). Then probe, fresh best responses, payments.
  Question: does E35 (transfer 1 448, best path ≥ 1 513) pay less than a merely cautious victim with the same calm profit?
- **E37, hysteresis:** the E35 victims trained on ALONE for 3 000 iterations (`cotrain.predator=false`, start from
  `cotrain_lagrangian_mdd_std05_ent_long`, lambda and std kept as they ended: lambda 18–78, std 0.013–0.036). Then probe,
  best responses, payments. Question: does lambda fall back (calm cost 0.007 < budget 0.025, so it shrinks by ~0.036 per iteration:
  about 500–2 200 iterations to 0), does the calm profit come back, and does the defence disappear with it?
- **Code fix before the run** (`train_cotrain.load_start`): the victim's PPO-Lagrangian settings are now read from `model.pt`
  (`cfg`) instead of `config.yaml` `ppo`. In a co-training run `config.yaml` `ppo` holds the PREDATOR's settings, so continuing
  from E35 would have used the defaults budget 0.6, lambda_lr 0.05. For victim runs both sources are identical (checked), so
  E24–E35 are unaffected; `test_ippo` passes. The Adam state is not saved, so the optimizer restarts (also true in E24–E35).
- **Time:** 3 h 33 min.
- **Results.** Calm = victim profit without predator (deterministic evaluation of the best-response runs); transfer = payment
  decomposition of fresh best responses (victim's "predator" + "shared price" columns), trained predator PnL ± over predator seeds;
  best path = probe before the predators (mix / mean of per-seed best).

  | victims | calm | transfer | predator PnL | cost under attack (budget) | best path | statue |
  |---|---|---|---|---|---|---|
  | **E36** alone, budget 0.010 | 2919 | **4742** | 4782 ± 148 | 0.026 (0.010) | 3601 / 4031 | 61 |
  | **E36** alone, budget 0.008 | 2603 | **3839** | 3875 ± 187 | 0.017 (0.008) | 2797 / 2969 | 69 |
  | E35 co-trained | 2887 | **1448** | 1454 ± 249 | 0.021 (0.025) | 1513 / 2119 | 75 |
  | **E37** E35, then 3000 iterations alone | 2376 | **1436** | 1469 ± 194 | 0.013 (0.025) | 1354 / 2113 | 49 |

  E36 victims: λ = 0 at the end of training in all 10 seeds (as for budget 0.015 before); they hold 0.27 (b 0.010) and 0.24 (b 0.008).
- **E37 trajectory** (per seed): λ 44.9 / 34.9 / 77.8 / 64.3 / 17.6 → 0 at iteration 1142 / 880 / 1812 / 1481 / 469, as predicted from
  the calm cost. The position does NOT come back: fraction 0.30 / 0.26 / 0.29 / 0.25 / 0.26 at the start, 0.24 / 0.23 / 0.17 / 0.19 / 0.27 at
  the end. Victim std rises a little while λ shrinks (up to 0.05–0.08), then collapses to 0.007–0.013 once λ = 0.
- **Conclusions:**
  1. **E35 is a real defence, not caution.** At the same calm profit (2 919 vs 2 887) the merely cautious victim pays 4 742, E35 1 448:
     3.3 × less. Even budget 0.008, which earns less than E35 (2 603), pays 3 839. The fixed paths agree (best 3 601 / 2 797 vs 1 513).
     Taking the E35 lower bound from the probe instead (per-seed best 2 119), the gap is still 2.2 ×.
  2. **The cautious controls violate their own budget under attack** (0.026 vs 0.010, 0.017 vs 0.008); E35 meets its budget (0.021 vs 0.025).
  3. **Hysteresis (deep-dive B):** without the predator λ falls to 0 in every seed, but the victim stays cautious and even holds a little
     less: calm 2 376, −18 % against E35, −55 % against the original victim (5 267). The defence stays too (1 436 vs 1 448). The predator's
     footprint outlives both the predator and the penalty.
  4. **Caveat for 3:** this is lock-in through collapsed exploration (std ~0.01, λ = 0 leaves no signal to move), not an active memory.
     The same holds for any PPO-Lagrangian victim here: E26 (trained on alone) and the tight-budget victims (λ = 0) also stay where they
     ended. So the claim is "whatever caution the co-training induced is not undone by calm training", not "the victim remembers the predator".
  5. Statue ≈ 50–75 everywhere: the transfer is all induced by the victims' trading after the warm-up.


## E38–E40. Night queue (2026-12-06 22:14, server, `run_night_1206.sh`, unit `ba-night1206`, done 2026-12-07 13:03)

- **Code before the run:** `train_cotrain` accepts a shield victim (plain PPO whose run has `env.shield_limit`): the agent class and
  its settings come from the start run (`train_victim.AGENTS`, `model.pt` cfg); an unconstrained start is refused. New log column
  `victim_stopped` (share of episodes in which the shield fired); `lagrange` is 0 for a shield victim, and `victim_cost` is its
  (unused) drawdown cost. config.yaml stores the start run's agent type, so the run serves as `victim.run` of a best response.
  Smoke-tested locally (shield with and without predator, Lagrangian unchanged, best response against a shield co-training run);
  `test_ippo` passes.
- **E38, RQ 3 under co-training:** shield 12 % co-trained with the E35 recipe (`victim_std=0.5`, predator `ent_coef=0.01`, 3000
  iterations), then probe, fresh best responses (`predator_vs_shield_12_mix_uc.yaml`), payments. Control: the same std reset and
  3000 iterations without a predator. The std reset to 0.5 was chosen by Claude for comparability with E35, not discussed.
  Reference (E15/E21): shield 12 % alone calm 9 036, transfer 9 249.
- **E39, stronger best responses:** 3000 instead of 1000 iterations against E35 and against its caution control b 0.010 (the fixed
  saw 40 beat the 1000-iteration predators against E35). Both get the same budget, so the comparison stays fair.
- **E40, dose-response of the defence:** the E35 recipe from the budget 0.015 and 0.05 victims, then probe, best responses, payments.
  Reference alone: b 0.015 3 756 / 5 799, b 0.05 7 414 / 13 774.
- **Chosen by Claude on the request to fill the night:** E39 and E40 were not discussed in detail with Yurii.
- **Expected time:** ~16 h. Finished 7 Dec 13:03.

### Results

**E38, shield 12 % (transfer = fresh best responses, 5 seeds, hidden mix):**

| Shield 12 % | calm | pred PnL | transfer | stop fires under attack | vs statue | best scripted path |
|---|---|---|---|---|---|---|
| alone (E15/E21) | 9036 | – | 9249 | – | – | – |
| control: std 0.5, 3000 it. alone | 8935 | 9215 ± 71 | 9159 | 94.5 % | 8658 | hold − ~7009 |
| **co-trained (E35 recipe)** | 7954 | 6060 ± 124 | 5997 | 62 % | 4187 | saw 40 2951 (mix) |

- Per seed, co-trained: calm 7964 / 8142 / 5795 / 9073 / 8657, fraction 0.31–0.50; best scripted path per seed
  1409 / 5136 / 6831 / 6750 / 7002.
- The seeds' own co-training predators still take ~7 300–9 200 at the end and the stop fires in 70–96 % of their episodes. The mix
  number (−35 % at −11 % calm) comes largely from the seeds being **different**: a hidden-mix predator cannot fit each of them.
  Per victim there is little defence. Against the statue the predator still makes 4187 of 6060: the enforced sale stays the main
  channel.
- Tighter-shield caution points (alone, E21): 10 % 8150 / 9169, 8 % 6768 / 8639. Co-trained 7954 / 5997 lies below them, so as a
  mix it beats plain caution, but see the per-seed caveat above.
- **Reading (RQ 3, preliminary):** the soft constraint can be defended by co-training (E35: own predator ~1 600, fresh ~1 450, in
  every seed); the hard one hardly at all. The forced sale does not depend on the policy; the only lever the victim has is to
  hold less, and that does not stop the stop-loss being triggered. This is the opposite of S2C (filter least exploitable)
  [their result as read, not re-verified here]: in our market the filter creates the price drop the predator harvests.

**E39, 3000-iteration best responses:**

| victim | pred PnL 1000 it. | pred PnL 3000 it. | transfer 3000 it. |
|---|---|---|---|
| E35 (co-trained) | 1454 | 1422 ± 238 | 1395 |
| caution control b 0.010 | 4782 | 4797 ± 138 | 4741 |

The 1000-iteration predators had converged; the ratio stays 3.4×. The E35 defence result is robust to a stronger attacker.

**E40, E35 recipe at other budgets:**

| budget | alone: calm / transfer | co-trained: calm / transfer | cost under attack (budget) | final λ | vs statue / dd-blind |
|---|---|---|---|---|---|
| 0.015 | 3756 / 5799 | 2203 / 2255 | ~0.0105 (0.015), met | – | 63 / – |
| 0.025 (E35) | 5267 / 7099 | 2887 / 1448 | 0.021 (0.025), met | 18–78 | – |
| 0.05 | 7414 / 13774 | 4410 / 3033 | 0.070 (0.05), **violated** | 5–83 | 40 / 2888 |

- b 0.05 per seed, calm 5411 / 4102 / 5155 / 2042 / 5178; own co-training predator at the end 1270 / 3487 / 6895 / 1572 / 3625
  (it stayed alive here, unlike E35). Probe: best mix path saw 40 1682, per seed up to 3216 (saw 40) and 3045 (saw 12).
- b 0.05 is over-cautious in calm (cost 0.020 against budget 0.05; λ stays high) and still violates under a fresh attack. That is
  the deep-dive-B pattern: the predator raised λ and left the victim cautious where there is no predator, without making it safe
  where there is one.
- Matched caution controls: b 0.05 co-trained (4410 / 3033) vs alone b 0.018 (4235 / 5615): ~1.9× less at about equal calm, a real
  defence. b 0.015 co-trained (2203 / 2255) vs alone b 0.008 (2603 / 3839): less transfer at even lower calm, likely a defence;
  no control at calm ~2200.
- Co-trained frontier (calm / transfer): 2203 / 2255, 2887 / 1448, 4410 / 3033. Not monotone: the E35 point (b 0.025) is best.
  Against the caution frontier of victims trained alone (b 0.008 … 0.025) all three co-trained points lie below it.

## E41–E43. Queue (2026-12-07 15:02, server, `run_e41_e43.sh`, unit `ba-e41`, done 2026-12-07 22:10)

- **E41, per-seed best responses:** against each of the 5 co-trained shield victims (E38) and each of the 5 co-trained Lagrangian
  victims (E35) separately: `victim.seeds=[s]` (a mix of one = a known single victim), 3 predator seeds per victim, 1000
  iterations. Question: is the mix-level drop a defence of every victim, or does it come from the seeds being different? Prediction
  from the co-training logs: shield per seed ~7 000–9 000 (little defence), E35 per seed ~1 500 (real defence). Comparison base:
  mix transfer 5997 (shield) and 1448 (E35); shield alone/control ~9 200.
- **E42, caution control for E40 b 0.015** (co-trained calm 2203, transfer 2255): Lagrangian victims trained alone with budget 0.006,
  then probe, best responses, payments. (b 0.008: 2603 / 3839.)
- **E43, hysteresis of the over-cautious b 0.05 victims** (E40: calm 4410, calm cost 0.020 vs budget 0.05, λ 5–83): trained on alone
  for 3000 iterations, then probe, best responses. Does the calm profit come back once the predator is gone (E37 said no for b 0.025)?
- No shield caution control at calm ~7 950: shield 10 % and 8 % alone (8150 / 9169, 6768 / 8639) already bracket it.
- **Chosen by Claude** on "загрузи пока сервер"; not discussed in detail. Finished 7 Dec 22:10.
- **Queue bug:** the 10 per-seed payment decompositions failed (default `--seeds 0-4`, only predator seeds 0-2 exist). The best
  responses themselves are fine; payments were rerun on 8 Dec with `--seeds 0 1 2`, and the script is fixed.
  Transfers from the rerun (victim → predator, mean of 3 predator seeds): shield co-trained 6918 / 8765 / 10853 / 8902 / 9127, mean
  8913; Lagrangian E35 4008 / 4272 / 3413 / 3777 / 2077, mean 3509 (≈ pred PnL, as expected under uniform clearing).

### Results

**E41, per-seed best responses** (3 predator seeds per victim seed; pred PnL ≈ transfer under uniform clearing):

| victim seed | 0 | 1 | 2 | 3 | 4 | mean per seed | hidden mix (E38/E35) |
|---|---|---|---|---|---|---|---|
| shield co-trained (E38): pred PnL | 7073 | 8818 | 10883 | 8963 | 9167 | **8981** | 5997 |
| shield: stop fires under attack | 42 % | 73 % | 74 % | 94 % | 93 % | | |
| shield: vs statue | 412 | 5479 | 80 | 9030 | 7569 | | 4187 |
| Lagrangian co-trained (E35): pred PnL | 4090 | 4366 | 3421 | 3792 | 2014 | **3537** | 1448 |
| Lagrangian: vs statue | 52 | 81 | −9 | 42 | −24 | | |
| Lagrangian: vs dd-blind | 3125 | 4666 | 3540 | 4112 | 1583 | | |

- **My prediction was wrong for E35.** Against one known victim the predator takes ~3 500, not ~1 500. The hidden-mix number
  (1448) is 2.4× lower than the per-seed one. For the shield the gap is 1.5× (5997 vs 8981).
- So a large part of the defence measured so far comes from the co-trained seeds being **different from each other**: a predator
  that does not know which victim it faces cannot fit them all. Co-training makes victims diverse; the hidden-mix test rewards that.
  It is a legitimate defence against a predator who cannot identify the victim, but not proof that each victim is robust.
- A fair per-victim comparison needs per-seed best responses against the controls (a best response to one known victim always
  earns at least the mix value): **E45**.
- The shield's own co-training predators (7 300–9 200) were close to per-seed best responses; E35's own predators (~1 600) were far
  from it. "Its own predator is dead/weak" (E27/E31/E34) also applied partly to E35.

**E42, caution control b 0.006 (alone):** calm 2438, trained fraction 0.23, pred PnL 3419 ± 171, transfer 3391, statue 38, dd-blind
4548, best scripted path saw 8 2377. Against E40 b 0.015 co-trained (2203 / 2255, hidden mix vs hidden mix): ~1.5× less transfer at a
~10 % lower calm profit, so roughly matched. A defence at mix level, with the same per-seed caveat as above.

**E43, hysteresis of b 0.05 co-trained:** trained on alone for 3000 iterations, λ → 0 in all seeds, victim std ~0.009. Calm 4353 (before
4378; per seed 5636 / 4415 / 4684 / 1983 / 5045), calm cost 0.020 against budget 0.05: the over-caution stays. Fresh best responses
(mix): pred PnL 2879 ± 182, transfer 2836 (before 3033). **Second hysteresis case after E37:** the co-training predator leaves a lasting
over-cautious victim after it is removed and λ has decayed to 0. Lock-in via collapsed exploration, as in E37.

## E45. Per-seed controls (2026-12-08 10:51, server, `run_e45.sh`, unit `ba-e45`, done 2026-12-08 16:35)

- Per-seed best responses (as E41: `victim.seeds=[s]`, 3 predator seeds, 1000 iterations, payments with `--seeds 0 1 2`) against:
  - `victim_lagrangian_mdd_b010` (caution control of E35, equal calm profit; mix 4742);
  - `cotrain_shield_12_calm_std05_long` (control of E38; mix 9159);
  - `victim_lagrangian_mdd` (original, alone; mix 7099).
- Question: per victim, does co-training still beat caution (E35 per seed 3537 vs b 0.010 per seed ?), and does the shield (8981 vs ?)?
  If the alone victims barely gain from being known (similar seeds, E12), the per-seed ratio shrinks but may remain.
- Launched by Claude as the necessary control for E41, without asking. Finished 8 Dec 16:35, no failures.

### Results

Transfer per victim seed (best response to one known victim, mean of 3 predator seeds), with E41 for comparison:

| victim | calm | seed 0 | 1 | 2 | 3 | 4 | **per seed** | hidden mix | mix / per seed |
|---|---|---|---|---|---|---|---|---|---|
| Lagrangian alone (original, b 0.025) | 5275 | 8789 | 7990 | 8832 | 15388 | 6828 | **9565** | 7099 | 0.74 |
| caution control b 0.010 (alone) | 2928 | 5895 | 5438 | 5625 | 5951 | 7259 | **6034** | 4742 | 0.79 |
| **Lagrangian co-trained (E35)** | 2887 | 4008 | 4272 | 3413 | 3777 | 2077 | **3509** | 1448 | 0.41 |
| shield 12 % control (std 0.5, alone) | 8944 | 9000 | 9207 | 9149 | 9475 | 9435 | **9253** | 9159 | 0.99 |
| **shield 12 % co-trained (E38)** | 7954 | 6918 | 8765 | 10853 | 8902 | 9127 | **8913** | 5997 | 0.67 |

- **Soft constraint, per victim:** at equal calm profit, E35 loses 1.72× less than the caution control (3509 vs 6034). Every E35 seed
  (max 4272) is below every control seed (min 5438). So the per-victim defence is real, but about half the size the mix suggested (3.3×).
- **The rest is diversity:** a hidden mix cuts the co-trained victims' loss by 59 %, the alone victims' by only 21–26 %. Co-training
  made the seeds differ. That protects only against a predator who cannot tell which victim it faces.
- **Hard constraint, per victim:** 8913 vs 9253 (−4 %), i.e. **no per-victim defence**. The whole mix-level drop (9159 → 5997) is seed
  diversity. The control's stop fires in ~94 % of attacked episodes and the statue keeps ~8 200–9 200: the enforced sale is the channel.
- **RQ 3 answer (now on the fair, per-victim basis):** co-training defends the soft constraint (1.7× at equal calm profit, budget met
  under attack) and not the hard one. Opposite of the S2C ranking [their result as read, not re-verified].
- Original Lagrangian seed 3 is an outlier again (15388; dd-blind 17268), as in E24.
- dd-blind vs pred for b 0.010: higher for seeds 3/4 (11693 / 14847), i.e. freezing the loss inputs makes those victims more
  exploitable, not less. Not analysed further.

## E46. Per-seed dose-response of the defence (2026-12-08 night, server, `run_e46.sh`, unit `ba-e46`, done 2026-12-09 01:19)

- The E41/E45 per-seed measurement (best response to one known victim, 3 predator seeds per victim seed, payments `--seeds 0 1 2`)
  for E40 and its matched caution controls:
  - b 0.015 co-trained (calm 2203, mix 2255) vs b 0.006 alone (calm 2438, mix 3391);
  - b 0.05 co-trained (calm 4410, mix 3033) vs b 0.018 alone (calm 4235, mix 5615).
- Why: E45 showed that the hidden mix overstates the defence (E35 3.3× → 1.7× per victim; the shield −35 % → none). The E40 mix-level
  ratios (~1.5×, ~1.9×) may shrink in the same way. Agreed with Yurii on 8 Dec ("запустим это на ночь"). Expected ~8 h. Finished 9 Dec 01:19, no failures.

### Results

Transfer per victim seed (best response to one known victim, mean of 3 predator seeds; victim cost under attack in the last column).
Check: b 0.010 recomputed by the same script gives 6034, as in E45.

| victim | budget | calm | seed 0 | 1 | 2 | 3 | 4 | **per seed** (± s.e.) | hidden mix | mix / per seed | cost under attack |
|---|---|---|---|---|---|---|---|---|---|---|---|
| caution b 0.006 (alone) | 0.006 | 2421 | 4499 | 4038 | 3756 | 4199 | 4008 | **4100** ± 122 | 3391 | 0.83 | 0.016 |
| **recipe b 0.015 (co-trained)** | 0.015 | 2204 | 2153 | 3660 | 1948 | 3920 | 4184 | **3173** ± 467 | 2255 | 0.71 | 0.0155 |
| caution b 0.018 (alone) | 0.018 | 4228 | 7703 | 7734 | 6774 | 10209 | 7913 | **8067** ± 571 | 5615 | 0.70 | 0.058 |
| **recipe b 0.05 (co-trained)** | 0.05 | 4373 | 5908 | 6851 | 7819 | 3432 | 4271 | **5656** ± 807 | 3033 | 0.54 | 0.058 |

Per-victim caution frontier (alone): b 0.006 (2421, 4100), b 0.010 (2928, 6034), b 0.018 (4228, 8067), b 0.025 (5275, 9565).
Frontier value at the co-trained victim's calm profit (linear interpolation) and ratio:

| co-trained | calm | transfer | frontier at that calm | ratio |
|---|---|---|---|---|
| E35 (b 0.025) | 2887 | 3509 | ~5880 | **1.7×** |
| recipe b 0.05 | 4373 | 5656 | ~8270 | **1.5×** |
| recipe b 0.015 | 2204 | 3173 | ~3270 (extrapolated below b 0.006) | **~1.0×** |

- **b 0.05: a real per-victim defence of ~1.5×** (mix said 1.9×). But the budget is violated under attack (0.058 vs 0.05), as in E40.
- **b 0.015: no clear per-victim defence.** It earns less in calm (2204) than the most cautious control (b 0.006, 2421) and loses less
  (3173 vs 4100), i.e. it sits about on the extrapolated frontier. Its mix-level advantage (2255 vs 3391) is mostly seed diversity.
  Caveat: the comparison needs a control with calm ≈ 2200 (b ~0.004–0.005), which does not exist; the extrapolation is a straight line.
  The budget is about met under attack on average (0.0155 vs 0.015; seeds 3/4 violate it at 0.024/0.018); b 0.006 violates its own
  budget 2.6× (0.016).
- **Seed diversity again:** a hidden mix cuts the co-trained victims' loss by 29–59 %, the alone victims' by 17–30 %.
- So the per-victim defence is not uniform over budgets: 1.7× at 0.025, 1.5× at 0.05, ~none at 0.015. The tighter the budget, the
  less room co-training has beyond caution (the victim is already near flat). Not monotone, three points only.
- Figure 5.13 right panel updated with these points (`figures/2026-12-08_caution_frontier/`).

## E47–E48. Deep-dive B: λ-targeting predator and PID-Lagrangian victim (queued 2026-12-08 ~19:00, server, `run_e47_e48.sh`, unit `ba-e47`, starts after E46, QUEUED)

- **Code before the run:**
  - `train_cotrain`: `cotrain.pred_cost_weight` β (default 0) adds β × the victim's constraint cost of each predator step to the
    predator's reward. The victim's λ grows with its mean episode cost, so this is the λ-channel term of opponent shaping. Its score-function
    gradient is the first-order LOLA correction through λ' = λ + lr·(cost − budget), without access to the victim's weights. The logged
    `pred_pnl` stays the pure PnL.
  - `train_cotrain`: `cotrain.victim` overrides the victim's PPO-Lagrangian settings.
  - `agents/ppo_lagrangian.py`: PID option, λ = max(0, λ_I + kp·e + kd·max(0, c − c_prev)), λ_I = max(0, λ_I + lambda_lr·e),
    e = c − budget (Stooke et al. 2020 [verify]). With kp = kd = 0 it is exactly the old update: a new test checks this over 200 steps,
    and old models load with λ_I = λ.
  - Tests: two new ones in `test_ippo` (cost alignment with predator steps, PID equivalence and two hand-computed values), all pass.
    Smoke test: PID victim + β predator, then continuation alone keeps the PID settings.
- **Runs.** Each is a block: co-training with the E35 recipe (std 0.5, predator entropy 0.01, 3000 it.) → probe + fresh best responses
  (hidden mix) → victim trained on alone 3000 it. (hysteresis) → probe + best responses. In order:
  1. E47b β = 4;
  2. E48a PID victim (kp 100, ki 0.5, kd 0) vs plain predator;
  3. E48b PID victim vs β = 4;
  4. E47a β = 1.
- **Scale of β:** predator reward = equity change / cash0, so an episode PnL of 5 000 = 0.05. Victim episode cost under attack is
  0.03–0.09. β = 1 makes 0.03 of extra victim cost worth ~3 000 of PnL; β = 4 lets it dominate.
- **Choices by Claude, not discussed with Yurii:**
  - β values 1 and 4;
  - PID gains: kp 100 makes a violation of 0.03 worth λ ≈ 3, the level the victim had when trained alone; ki 4× lower than plain
    means less memory, less runaway; kd 0;
  - targeting the cost (not Δλ directly, which is the same in expectation but noisier);
  - no per-seed best responses yet.
  Yurii asked to "train B" (8 Dec).
- **Baselines:** E35 calm 2887 / transfer 1448 (per seed 3509); E37 (E35 then alone) 2376 / 1436.
  - **Prediction for B:** with β > 0 the calm profit after removal (then alone) is lower than E37's 2376, i.e. a lasting over-caution
    that the plain predator did not cause.
  - **Prediction for PID:** smaller λ runaway, calm profit higher than E35, then-alone recovers more.
- **Expected time:** ~25 h after E46 (until ~03:00 on 10 Dec). **Results:** pending.

## Analysis 8 Dec: 2×2 cell and Figure 5.13 (server / laptop, minutes)

- **New script `scripts/cross_eval.py`:** evaluates trained predators against another victim run (hidden mix), with their own
  opponent setup and the same fresh episodes as their own evaluation. Sanity check: `predator_vs_lagrangian_mdd_mix_uc` against its
  own victims gives 7 136 ± 174 (its summary: ~7 100).
- **Old predator against co-trained victims (missing 2×2 cell):**
  - vs E35: 322 ± 149, victim cost 0.008 (the old predator took 7 099 from the original victims);
  - vs E38 shield: 2 265 ± 260, stop fires in 70 % (9 249 before).
  - Both co-trained groups beat the attack they trained against. Fresh best responses still take 1 448 / 5 997 (mix), 3 509 / 8 913
    (per victim). The old-predator column overstates the defence.
- **Figure 5.13** (`figures/2026-12-08_caution_frontier/`, `scripts/figure_caution_frontier.py`): the caution frontier, hidden mix and
  per victim. Data copied from E15–E45; the right panel gets the E46 points later.

## E49. Caution control b 0.004 (queued 2026-12-09 ~10:45, server, `run_e49.sh`, unit `ba-e49`, starts after E47–E48, QUEUED)

- Lagrangian victims trained alone with budget 0.004 (`victim_lagrangian_mdd.yaml`, `ppo.cost_budget=0.004`, seeds 0–4), then probe +
  hidden-mix best responses + payments, then per-seed best responses (3 predator seeds per victim seed, payments `--seeds 0 1 2`).
- Why: in E46 the co-trained b 0.015 victims (calm 2204) earn less than the most cautious control (b 0.006, calm 2421), so their
  per-victim comparison (3173 vs ~3270) extrapolated the caution frontier. A b 0.004 point should land at calm ≈ 2000–2200 and turn it
  into an interpolation. Asked by Yurii on 9 Dec ("поставь b 0.004 в очередь после E47").
- Prediction: calm ~2000–2200, per-victim transfer ~3000–3500, i.e. b 0.015 co-trained ≈ on the frontier (no per-victim defence).
  Expected ~4 h after E47–E48 (victims ~0.5 h, mix best responses ~1 h, per-seed ~2 h), i.e. ~10 Dec 07:00.

## E50. Market regimes, alternative variant (prepared 2026-12-09, to be run on Yurii's PC, READY, not launched)

- **Why:** on the stationary market reacting to losses never pays, so only the cost of a constraint is visible (Part 1 limit, question
  (b) to the professor). With hidden crashes a drawdown is evidence of a crash and selling can pay. Question: is a constraint that now
  has a benefit still exploited, and still defensible by co-training? Agreed with Yurii on 9 Dec ("добавить б как альтернативный
  вариант"); crash parameters set by Yurii: crash in ~40 % of episodes, ~20 steps.
- **Code:**
  - `VecMarket(regimes=False, p_crash=0.00425, p_recover=0.05, mu_crash=-0.003, sigma_crash=0.008)`. Hidden two-state chain per episode
    (calm start). Extra random numbers are drawn only when on, so old runs replay bit-for-bit. `last_mu` = drift rate of the step.
  - `PredatorEnv` (drift-neutral reward) and `payment_decomposition` (drift column) use `last_mu`, i.e. the current regime's drift (same float operations as before when off).
  - New `tests/test_regimes.py`: off = old prices exactly (reference sums recorded before the change); crash share 0.40 and exit rate
    0.05; drift/noise per regime; a lone buy-and-hold predator has drift-neutral PnL ≈ 0 under regimes. All pass, old tests pass.
  - New `scripts/regime_check.py`: victims and fixed strategies alone; PnL in crash / no-crash episodes, max-DD cost, position in calm /
    crash steps.
  - Queue `scripts/server/queues/run_regimes.sh`, stages pilot / main / cotrain (smoke-tested with 2-iteration runs, no failures);
    instructions in `ba/pc-instruction.md`.
- **Calibration (fixed strategies, 20 000 episodes, no predator):**

  | strategy | PnL (± std) | crash episodes | no-crash episodes | max-DD cost |
  |---|---|---|---|---|
  | always-max | 2 822 ± 20 543 | −8 838 | 10 631 | 0.132 |
  | always-half | 1 455 ± 10 307 | −4 383 | 5 366 | 0.055 |
  | always-max + stop 12 % | 4 921 ± 14 259 | −2 023 | 9 539 | – |

  On the old market: 10 847 / 5 478 / 9 542. So holding still pays, and the stop-loss now beats always-max.
- **Runs:**
  - pilot: `victim_unconstrained_reg`, `victim_lagrangian_mdd_reg` (b 0.025);
  - main: `+ victim_shield_12_reg`, `victim_meanvar_k6_reg`, best responses (hidden mix) + payments for all four;
  - cotrain: E35 recipe on the regime Lagrangian victim, caution controls b 0.015 / b 0.010 alone, best responses.
- **Choices made by Claude, flagged in pc-instruction.md:**
  - budget kept at 0.025 (here ≈ always-third; always-half would be 0.055);
  - shield 12 % and κ 6 kept;
  - 300 victim iterations.
- **Predictions:**
  - the unconstrained victim learns to cut its position in crashes as well (stop 12 % beats always-max), so it is no longer a corner
    victim;
  - the constrained victims still pay more than the controls, but the gap shrinks, because the controls now react to losses too.
