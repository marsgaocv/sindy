# M8a follow-up report (F1 re-evaluation and architecture analysis)

Date 2026-12-28. Branch `rsi/continuous`; candidate F1 on `m8a/F1-A4A5` (884956df4 = rsi/continuous
9f1a5f336 + merge of m8a/A4). Protocol `research/m8a/M8A_F1_PROTOCOL.md` (frozen bc78539a0, E0476)
before any measured run. Original M8a results and the A4 rejection (E0471) are unchanged.
No push, no controlled experiments, no sealed data. Budget $0.

## 1. F1 = A4 + A5 gates (results/m8a/F1/eval)

| Gate | Result |
|---|---|
| G1 | Full suite, contract tests, API freeze, API_v1.json, forbidden imports: all exit 0 |
| G2 | bitwise vs M7 v2 baselines: default 2180/2180, selected 2180/2180, history 180/180 |
| Complexity vs A5 | SLOC 6477→6462 (−0.23 %), cc_sum 2831→2807 (−0.85 %), cc_max 82→32 (−61 %, target rule met), funcs cc>10 63→59, exact dup 2.66→1.88 %, normalized dup 7.78→6.46 %; no protected metric up |
| Original 5-round rule vs A5 | no case faster or slower (pde_grid_X128 0.998) |
| Memory | largest peak-RSS delta 1,144 kB (≈1.4 % of ≈83 MB) in one round; no case above +5 % in every round |

## 2. Randomized multi-arm timing (results/m8a/F1/perf_{P,Q,R})

288 perf processes, 0 failures. Arms M7, A4, A5, F1 in random order per block on isolated CPU 70.
Benchmark input files: 2,104 copies, 17 distinct hashes, identical across arms (npz_inputs.sha256).

| Campaign | Cases | Blocks | Interfered blocks | Median clock |
|---|---|---|---|---|
| P | all 28 | 12 | none | 3.41 GHz |
| Q | pde_grid_X128, sweep_length_T4000 | 30 | none | 2.34 GHz |
| R | same, ASLR off per process | 30 | 3 (sensitivity: same verdicts) | 2.32 GHz |

Verdict counts in P, primary analysis (geomean of per-block ratios, bootstrap 95 % CI):

| vs M7 | faster | no change | slower |
|---|---|---|---|
| A4 | 1 (solve 0.905) | 26 | 1 (predict_one 1.060, CI 1.008–1.126, Holm p = 1) |
| A5 | 14 | 14 | 0 |
| F1 | 12 | 16 | 0 |

| vs A5 (F1's parent) | faster | no change | slower |
|---|---|---|---|
| F1 | 1 (deg5 0.935) | 26 | 1 (**fit 1.070, CI 1.002–1.165, Holm p = 1**) |
| A4 | 0 | 16 | 12 (A4 lacks A5's speedups) |

### Answers to the preregistered questions

- **Q1 (pde_grid_X128).** A4 vs M7: P 1.026 (0.958–1.109), Q 0.988 (0.951–1.025). F1 vs M7: P 1.014
  (0.976–1.066), Q 0.965 (0.925–1.006). `no_detectable_change` in both campaigns for both arms, so by the
  preregistered rule the E0471 flag is classified as a **false positive of the 5-round rule under
  process-level variance**. The A4 rejection stands as recorded (it was correct under the frozen rule).
- **Q2 (bimodality).** Per-process times are bimodal in every arm, including M7. Slow-mode share in Q:
  pde_grid_X128 M7 7/30, A4 5/30, A5 8/30, F1 5/30 (Fisher p ≥ 0.75); sweep_length_T4000 M7 8/30, A4 4/30,
  A5 2/30, F1 4/30 (p ≥ 0.08). No arm effect.
- **Q3 (ASLR).** Disabling ASLR did not remove the bimodality (R: pde_grid_X128 M7 11/30, A4 6/30, A5 5/30,
  F1 4/30). Memory-layout randomization is not the explanation. A4 stays `no_detectable_change`; A5 and F1
  are faster on both focused cases in R (0.94 and 0.91–0.94).
- **Q4 (covariates).** Sibling-core busy ≈ 0.0004, host busy ≈ 0.04: no load interference. CPU clock is
  the largest variance source: P ran at turbo clocks (median 3.41 GHz, not the 2.1 GHz I assumed in the
  protocol text), Q/R at ≈ 2.3 GHz; within P, time is strongly anti-correlated with clock in most cases
  (Spearman ρ down to −0.77, pde_grid_X256). Within Q/R the correlation is weak (|ρ| ≤ 0.26). The cause of
  the per-process bimodality remains unidentified (not load, not ASLR).
- **Q5 (all cases).** See tables above.

### F1 disposition (recommendation only)

Preregistered eligibility: G1 ✓, G2 ✓, complexity vs A5 ✓, memory ✓, **"no case `slower` vs A5 in P
primary" ✗** (fit 1.070). **F1 is therefore not eligible under its own protocol.** It is not merged.

Context, clearly labelled **exploratory, not preregistered**: the fit flag comes from two of 12 blocks
(1.567 and 1.28; the other 10 lie in 0.96–1.10). In the 1.567 block F1 ran at a 9 % lower mean clock than
A5. A post hoc regression of the per-block log-ratio on the log clock ratio gives a clock-adjusted ratio
of 1.023. The original 5-round rule gave 1.031 with no flag; F1 vs M7 on fit is 0.939 (0.859–1.038),
against A5's 0.877. My reading: probably clock noise, not code; but the frozen rule decides, and a
clean answer needs a new preregistered, fit-focused campaign with a fixed clock (cpufreq `performance`
governor, which needs root) or clock-stratified blocks.

## 3. Architecture analysis (research/m8a/ARCHITECTURE_PROPOSAL.md)

Read-only agent; no code changed. Headline: **refactoring alone reaches ≈ 5,835–6,103 shipped SLOC**
(−6 to −10 %), not 4,000–5,000. The target range is reachable only by moving `compat` (1,231 SLOC, part
of the frozen public API) into a separate package (→ 4,628–4,879). Largest items: unify `select.tune`
and `_tune_map` (−70 to −110), one shared row builder used 7–9 times (−43 to −80), a validation layer
(−43 to −70), a rollout-status helper (−40 to −65), generic params round-trip (−28 to −51). Two dead
items were verified by the lead (`_validate.time_step`; duplicate `_forced_split` in optimizers.py).
It recommends keeping the certified solve, ConstrainedSR3 checks, simulate guards, quadrature and
leakage safeguards. Seven open questions for the user (compat location, API snapshot regeneration,
bitwise vs tolerance equality, SLOC vs cc priority, error-message stability, DirectForecaster,
anchor hardening).

## 4. Costs

| Item | Tokens | Tool uses | Wall |
|---|---|---|---|
| Architecture subagent | 298,699 | 47 | 513 s |
| Timing and gates (local CPU) | – | – | gates ≈ 63 min; P 94 min, Q 5 min, R 5 min |
| Lead session | not observable from inside the session | | 16:10–19:45 including the F-0024 relaunch |

Money: $0. Process failure F-0024 (relative `--out` path; first launch crashed, evidence kept in
results/m8a/F1/failed_launch_1).
