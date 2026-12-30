# M8f Phase B preregistration — tuning improvements (protocol m8f-B-v1)

Status: **FROZEN** before any measured run (sha256 of this file and of the study script in
`research/m8f/M8F_B_FREEZE.json`, committed before the first measured run). Smoke runs only on
throwaway seeds 9901 (Q2b), 9902 (Q1), 9903 (Q2a); not evidence, not analysed. Smoke findings
used for the design: the bootstrap check (n_bootstrap 0 vs 8 gives the same chosen index for
both criteria in 24/24 Q1 smoke cases); Q3 matched pools have exactly D0's candidate count;
timings below. The secondary arm `Wd` (degree 1–3, production grid) was dropped after the
smoke to stay within budget.
Authorization: the user's M8f instruction of 2026-12-30 (Phase B: evaluate, do not adopt; no
default changes, no re-freeze, development data only, local CPU, $0). Proposal:
docs/reviews/M8f_PROPOSAL.md §5 (a)–(d). Study code: `research/m8f/m8f_b_study.py` (no change
to `src/sindy`). Results: `results/m8f/phaseB/`. Report: `research/m8f/M8F_B_REPORT.md`.

## 0. Existing evidence and what is missing
- (a) M6.5a (`results/reports/m65a_selection.md`, `m65_findings.md`, seeds 6101–6120, 480
  cases, explicit validation trajectory, 6 systems, noise 0–10 %): rollout criterion with the
  production tolerance rule (S2) vs derivative (S1), F1 +0.138 [0.115, 0.163], Holm p = 0.0004;
  untuned defaults beat S1 on noisy cells (F1 0.83 vs 0.72). **Missing:** confirmation on fresh
  seeds through the current public API (`sindy.fit(..., autotune=True)`, API v2), on the
  default single-trajectory internal split (the path users and tutorial 05 take, not the
  explicit validation trajectory of M6.5a), and on systems M6.5a did not cover (hopf,
  cubic_oscillator: degree-3 truths).
- (b) M6.5b (`results/reports/m65b_stability.md`, seeds 6201–6215): long horizons improve
  chaotic state tuning (B2 −0.076, p = 0.002) and Lorenz x-only history divergence (B1 −0.133,
  p = 0.041); van der Pol (state) did not worsen. **Missing** (errata E5, E6): a non-chaotic
  control for delay tuning whose validation block admits 500-step horizons; more non-chaotic
  state controls (linear damped oscillator, Duffing); the API v2 delay path
  (`lags="auto"`, `autotune=True`, 81-candidate pool) rather than v1 `tune_context`; failures
  counted as non-finite rollouts (E6) besides cap exceedances.
- (c) No controlled evidence. The M8c usability run (example 04, one seed) found a degree-3,
  small-threshold delay model outside the `"auto"` space that forecast far better.
- (d) Design note only (no run).

## 1. Data (development only)
Fresh development seeds **6301–6330** (30). Generator `sindy_bench.systems.generate`
(gen-v1; additive Gaussian noise of the stated fraction of the clean per-channel training std).
Splits from disjoint initial-condition streams: one training trajectory, one validation
trajectory, two test trajectories (`n_test = 2`). Nothing from `/home/mars/sindy_private`, no
`purpose: test` data, no seed ≥ 10000. Smoke: seeds 9901–9903 (not evidence, not analysed).

| part | systems (view) | noise | n_steps override | cases |
|---|---|---|---|---|
| Q1 discovery | oscillator, van_der_pol, duffing, lorenz (M6.5a systems, confirmation); hopf, cubic_oscillator (new) — full state | 0, 1, 5, 10 % | none | 720 |
| Q2a state forecasting | chaotic: lorenz, rossler; non-chaotic: oscillator (linear, damped), van_der_pol (limit cycle), duffing (damped nonlinear) — full state | 0, 1, 5 % | none | 450 |
| Q2b/Q3 delay | x only (channel 0). chaotic: lorenz, rossler; non-chaotic: van_der_pol, lotka_volterra (periodic), oscillator | 0, 1, 5 % | van_der_pol, lotka_volterra 4000; oscillator 3000 (so the internal validation block holds ≥ 500 + L samples) | 450 |

## 2. Arms (all selection uses training/validation observations only)
`O = sindy.select.Options`. Fit data: Q1 the observed training trajectory alone (internal block
split, valid fraction 0.25); Q2a training trajectory + `validation=` the observed validation
trajectory; Q2b/Q3 the observed training trajectory's channel 0 (internal chronological split).
`n_bootstrap=0` in Q1/Q2a: stability enters neither criterion nor tie-break, so picks are the
production picks (checked in the smoke: identical chosen index with 8); fit counts are reported
for both settings (production adds 8 refits per candidate to every arm equally).

- **Q1** — `D`: `sindy.fit(x, dt, autotune=True, tuning=O(n_bootstrap=0))` (derivative
  criterion, current default); `R`: same with `criterion="rollout"`; `U`: `sindy.fit(x, dt)`
  (untuned defaults). Same pool (121 candidates) and split for D and R.
- **Q2a** — `Fs`: `sindy.fit(x, dt, autotune=True, objective="forecasting", validation=v,
  tuning=O(n_bootstrap=0))` (horizons 10, 25, 50); `Fl`: same with `horizons=(100, 250, 500)`.
- **Q2b** — `Hs` = `D0`: `sindy.fit(y, dt, lags="auto", autotune=True)` (L ∈ {1,2,4,8},
  degree {1,2}, production data-scaled grid of 10 thresholds per (L, degree), ≤ 81 candidates,
  horizons 10/25/50); `Hl`: same with `tuning=O(horizons=(100, 250, 500))`. Secondary pair
  `Ls`/`Ll`: `sindy.fit(y, dt, lags="auto")` (L only; the tutorial-04 default path) at the two
  horizon sets.
- **Q3** (short horizons, everything else as D0) — `Wf` (wide, natural budget): degrees
  {1,2,3} (`Polynomial(degree=[1,2,3])`) and the **wide grid** of 10 thresholds per (L,
  degree); `Wm` (wide, matched budget): degrees {1,2,3}, wide grid of 7 thresholds per pair,
  pool thinned by the production rule (base kept, evenly spaced entries) to exactly D0's
  candidate count in that case.
  **Wide grid** of a (L, degree) pair: `geomspace(min(lo, 1e-6·hi), hi, n)` with hi and lo the
  production values (hi = max |ξ_LS|, lo = max(5th percentile, 1e-4·hi) of the
  unregularized one-step least-squares coefficients on the training block) — i.e. the grid is
  extended down to 1e-6·hi and the 5th-percentile floor is dropped. Lag spacing is **not**
  evaluated (the `lag_step` option is Phase A work, not on this branch).
  Implementation (study script only, disclosed): the wide grid and the matched budget are
  injected by temporarily replacing `sindy.select._grid` and `sindy.select.DEFAULT_BUDGET`
  around the public `sindy.fit` call (restored in `finally`); the production code path is
  otherwise unchanged. Matched budget = **equal number of candidate fits** (pool size); wall
  time is reported, not matched.
- **Controls (descriptive):** `P0` persistence; `AR` `LinearAR(order=8)` (Q2b/Q3).

## 3. Test forecasts and metrics (evaluator only)
Origins: 8 evenly spaced per test trajectory in [32, T − H − 1] (16 forecasts per case).
State models start from the observed (noisy) test state, delay models from the observed window
of the last L samples; truth = the clean future. Horizon H = 500 steps, scoring horizons (1,
10, 100, 500); lorenz and rossler H = 2500, (1, 50, 500, 2500) (M6.5 convention). Continuous
models: `model.simulate(..., method="LSODA", rtol=atol=1e-8)`; delay models: `model.forecast`.
- e(h) = sqrt(mean_j ((x̂_j − x_j)/s_j)²), s = per-channel std of the clean data over all splits
  (evaluator only; fixes the lobe-dependence of the training scale noted in errata E6).
- **score** = mean over scoring horizons of the mean over forecasts of min(e(h), 10); a forecast
  is charged 10 from its first non-finite step on. **divergence rate** = fraction of forecasts
  that fail (status not ok or a non-finite value); **cap rate** = fraction with e > 10 at any
  step or failed; **VPT** = first time e > 0.5 (censored at H); completed-forecast score.
- Q1 also: support precision, recall, F1, exact recovery, coefficient error (relative Frobenius
  over the union of terms, `sindy_bench.metrics.support_metrics`), active terms.
- All parts: chosen configuration (L, degree, threshold, differentiation), active terms,
  candidate count, fit count, `horizons_used`, tuning wall time (single-threaded worker; the host
  is shared, so times are indicative), warnings/checks raised.
- **Failure accounting:** an arm whose fit raises is recorded failed: F1 = recall = precision =
  exact = 0, coefficient error missing (counted separately), score 10, divergence 1. A case whose
  data generation fails is recorded and reported. Nothing is dropped.

## 4. Primary contrasts (Holm over 7, α = 0.05)
Paired by case; estimate = mean difference with equal weight per system; 95 % CI by a
cell-stratified bootstrap over seeds (2000 resamples, seed 20261230); two-sided sign-flip test
(10000 flips, seed 20261230) on the per-case differences with the same weighting.
- **C1** F1 R − D, Q1, noisy cells (1, 5, 10 %).
- **C2** score Fl − Fs, Q2a, chaotic cells (lorenz, rossler; 0, 1, 5 %).
- **C3** score Fl − Fs, Q2a, non-chaotic cells (oscillator, van_der_pol, duffing).
- **C4** score Hl − Hs, Q2b, chaotic x-only cells.
- **C5** score Hl − Hs, Q2b, non-chaotic x-only cells.
- **C6** score Wm − D0, Q3, all x-only cells (matched budget).
- **C7** score Wf − D0, Q3, all x-only cells (natural budget).
Secondary (descriptive, no multiplicity claim): every arm per cell; Q1 R − U and D − U;
clean-cell F1/exact; per-system contrasts; divergence/cap rates; VPT; completed scores;
Ls/Ll; P0/AR; chosen L and degree distributions; costs. Relative effect = Δ / mean of the
reference arm, with the same bootstrap.

## 5. Decision rule (mechanical; no default changes here, the user decides)
- **(a) Discovery criterion = rollout.** *Adopt* if C1 > 0 and Holm-significant and all guards
  hold: G1 clean cells mean F1(R) ≥ F1(D) − 0.02; G2 no system's clean exact-recovery rate
  drops by > 10 pp; G3 pooled divergence rate (all cells) R ≤ D + 0.02; G4 pooled score R ≤
  1.05 · D. *Adopt conditionally* if C1 qualifies and every guard failure is confined to one
  system (named in the condition). *Do not adopt* otherwise.
- **(b) Long horizons**, decided separately for continuous forecasting tuning (C2, C3) and for
  delay tuning (C4, C5). *Adopt* if the chaotic contrast is negative and Holm-significant AND
  the non-chaotic control is non-inferior: upper 95 % CI bound of the relative score change ≤
  +5 %, no non-chaotic system's mean score worse by > 5 % (point estimate), pooled divergence
  not higher by > 2 pp, and median extra tuning time ≤ 30 s per fit on these data. *Adopt
  conditionally* if the chaotic contrast qualifies but exactly one of the non-chaotic/cost
  conditions fails (documented condition, or opt-in). *Do not adopt* otherwise.
- **(c) Wider delay search.** *Adopt* if C6 is negative and Holm-significant, no view's mean
  score is worse than D0's by > 5 %, and pooled divergence is not higher by > 2 pp. *Adopt
  conditionally* if C6 does not qualify but C7 does under the same guards (the gain needs the
  larger budget; cost stated), or C6 qualifies with one view failing a guard. *Do not adopt*
  otherwise.
- **(d)** design recommendation from the note (no statistics).

## 6. Budget and records
CPU only, ≤ 16 worker processes, `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`,
`PYTHONHASHSEED=0`. Expected ≈ 6.5 CPU-hours (smoke timings at 15–16 workers: Q1 ≈ 7 s, Q2a ≈ 13 s, Q2b/Q3 ≈ 30 s
per case); cap 9 CPU-hours — if exceeded, the run is stopped and reported, not extended.
Each run writes `manifest.json` (commit, protocol sha256, argv, seeds, versions, start/end, wall
and CPU time) and gzipped per-case JSON lines; sha256 of every output file is recorded. Failed
or interrupted runs are kept. Deviations are added as dated amendments below, never as silent
edits.

## 7. Amendments
(none)
