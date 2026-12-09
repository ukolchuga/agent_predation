# Next steps (written 7 Dec 2026, updated 8 Dec 11:00)

The short to-do list. Context: `../CLAUDE.md` ("Where we stopped", Handoff block); numbers: `EXPERIMENTS.md`.
Tick items off here when done and add new ones at the right place.

Milestones: implementation 30 Dec, draft 15 Jan, submission 31 Jan.

## 1. Running now

- [x] **E45 done** (8 Dec 16:35): per victim, soft co-trained 3509 vs caution 6034 (1.7×), hard co-trained 8913 vs control 9253 (none).
- [ ] With Yurii: agree the phrasing of the defence claim (per-victim 1.7× as the main number; hidden-mix 3.3× = plus seed diversity).
- [x] **E46 done** (9 Dec 01:19): per victim, co-trained vs caution frontier 1.7× (b 0.025), 1.5× (b 0.05), ~1.0× (b 0.015, extrapolated).
  Table in EXPERIMENTS, thesis Table 5.19b, Figure 5.13 right panel updated. **E49 queued** (unit `ba-e49`, after E47–E48, ~10 Dec 07:00): control b 0.004 for b 0.015; then add it to Table 5.19b and Figure 5.13.
- [x] **E41–E43 done** (7 Dec 22:10, results in EXPERIMENTS.md). E41 contradicted the prediction: E35 per seed 3537 (mix 1448),
  shield per seed 8981 (mix 5997). E42: b 0.006 2438 / 3391. E43: over-caution persists after the predator is removed. Original checks:
  - **E41** per-seed best responses: shield ~7 000–9 000 per seed (only seed diversity) vs E35 ~1 500 per seed (a real defence)?
    If confirmed, RQ 3 reads: "the soft constraint is defensible, the hard one is not".
  - **E42** b 0.006 alone: does its calm profit land near 2 200? Then compare the transfers with E40 b 0.015 (2203 / 2255).
  - **E43** b 0.05 then alone: does the calm profit come back toward 7 400? If not, that is the second hysteresis case for B (after E37).

## 2. Ready to launch

- [ ] **E44, replication on fresh victim seeds 5–9** (`scripts/server/queues/run_replicate_s5_9.sh`): Lagrangian E26/E35 and shield
  E15/E38 from scratch. Needs only the code. Run it on the second machine, or on the server after E41–E43. Add the EXPERIMENTS entry
  at launch.

- [ ] **E50 market regimes (alternative variant)**: code + tests done 9 Dec, Yurii runs it on the PC (`../pc-instruction.md`). Pilot
  first: check the table (crash share 0.40, unconstrained PnL > 0, Lagrangian loses less in crashes), then stages main / cotrain.

## 3. Deep-dive B (main remaining implementation work)

- [x] **λ-targeting predator** written (`cotrain.pred_cost_weight` β: reward + β × victim cost per step; = the first-order LOLA term
  through the λ update, no access to the victim's weights). Runs E47 (β 4, 1) queued after E46, results ~10 Dec 03:00.
- [x] **PID-Lagrangian** written (`pid_kp`, `pid_kd` in LagrangianConfig; `cotrain.victim` overrides). Runs E48 (vs plain and β 4) queued.
- [ ] Analyse E47–E48: calm profit after removal (then alone) vs E37 2376; λ trajectories; transfer. Per-seed best responses if the
  mix numbers look interesting.
- [ ] Discuss with Yurii the choices made without him: β 1/4, PID kp 100 / ki 0.5 / kd 0, targeting the cost rather than Δλ.
- [ ] Measure it against the existing B evidence:
  - the over-caution frontier (co-trained vs caution controls at equal calm profit);
  - hysteresis (E37, E43);
  - the b 0.05 pattern (cautious in calm, still violating under attack).
- [ ] LOLA predator: only if time allows.

## 4. Controls and tables still missing

- [x] **2×2 table** done 8 Dec (thesis Table 5.20): old predator vs co-trained victims 322 (Lagrangian) / 2265 (shield), `scripts/cross_eval.py`.
- [ ] Caution control at calm ~4 400 exists (b 0.018: 4235 / 5615). Check whether a shield control at calm ~7 950 is needed after E41
  (shield 10 % / 8 % alone already bracket it).
- [ ] Confidence intervals over seeds in every table (seed 3 drove E24 averages).

## 5. Thesis text

- [x] **Full draft assembled** (8 Dec): `thesis/thesis_draft_full.md` (~20 000 words) = parts 1–3 + related work merged; new chapters in
  `thesis/thesis_draft_part3.md`. Open: 17 [TODO] (E46–E48 results, 2×2 missing cell, Figure 5.13, renumbering), [verify] references.
- [ ] Yurii revises the co-training chapter (Sections 3.6–3.8, 5.15–5.25): method (IPPO, the E35 recipe: std reset 0.5 + predator entropy 0.01, and why it is needed),
  the defence vs caution controls, hard vs soft, dose-response of the defence, hysteresis. Present the fragility of co-training as a
  result, not a footnote.
- [ ] Deep-dive B chapter, after section 3.
- [ ] Revise `thesis/thesis_draft_part2.md`: S2C corrections, final E14/E15 numbers.
- [ ] Draft by 15 Jan.

## 6. Open items for Yurii

- [ ] Record the professor's answers from the 2 Dec meeting (pre-trained start, market regimes, deep-dive, indicator section).
- [ ] Fix the two wrong phrases on the 2 Dec slides.
- [ ] Decide whether `close_steps: 10` becomes the default.
- [ ] Opponent pool: deferred (the entropy recipe keeps the predator alive), only if co-training starts cycling.
- [ ] Live demo: choose the episode views (E17 event study figures + one co-training episode with λ).
