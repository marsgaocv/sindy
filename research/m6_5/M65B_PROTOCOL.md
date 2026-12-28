# M6.5b preregistration — forecast stability (protocol m65b-stability-v1)

Status: written before any measured run. Frozen together with `experiments/m65b-stability-v1.yaml`
(`frozen: true`); the freeze commit and the SHA-256 of the yaml, adapter
(`sindy-bench/adapters/m65b_stability.py`), scorer (`sindy-bench/sindy_bench/evaluate.py`,
`score_m65b`) and analysis (`sindy-bench/tools/m65b_analysis.py`) are logged as a `decision`
event before the run. Plan: docs/plans/M6.5.md §M6.5b (D-0029). Only plumbing smoke runs exist
(draft v0, seeds 9303–9304, R20261228-013550; not evidence).

## 1. Questions
- Q1 (b1). Do longer validation rollout horizons reduce divergence and forecast error for chaotic
  systems, holding the candidate pool, split, rule and refit fixed? In particular, does the 67 %
  divergence of the tuned history model on clean Lorenz x-only (M6c) fall?
- Q2 (b2). Is the history length L genuinely tuned, and which L is chosen?
- Q3 (b3). At matched tuning budgets, is direct multi-step forecasting better or worse than
  recursive rollout of a delay model?

## 2. Data
Fresh development seeds 6201–6215 (15). Generator splits: train = 1 trajectory, validation = 1
trajectory, test = 4 trajectories (the forecast set; observed only, `observed_test: true`; clean
futures evaluator-only). Noise 0, 1, 5 % of the clean per-channel training scale. Views:
- state family, full observation: lorenz, rossler, van_der_pol;
- history family, x only (channel 0): lorenz, rossler, oscillator.
270 cases (6 views × 3 noise × 15 seeds). Final and hidden tiers untouched.

## 3. Arms
- **b1 state** (S_short, S_long): one production pool (`tune`, objective="forecasting"), the same
  candidate fits evaluated with horizons (10, 25, 50) and (100, 250, 500) — coefficients asserted
  identical; production tolerance rule; refit on train + validation. `n_bootstrap = 0` (stability
  does not enter the rollout criterion or the tie-break, so picks are unaffected; reported fit
  counts are therefore 122, not production's 1,090).
- **b1 history** (HT_short, HT_long): `select.tune_context` (lags {1, 2, 4, 8}) on the training
  trajectory with its internal chronological split, `horizons=` short vs long (the passthrough
  added in M6.5b, default unchanged and bitwise tested). Long horizons are truncated to the
  validation block where needed; `horizons_used` records this (oscillator: [100]).
- **b3** (R3 recursive HistoryModel, D3 DirectForecaster): the same grid lags {1, 2, 4, 8} ×
  degree {1, 2} × 6 thresholds from `select._grid` on the one-step delay least-squares fit of the
  training trajectory (identical values for both arms); a (L, degree) pair is dropped for both arms
  if the direct map at the largest horizon would have fewer than 2P training windows. Selection by
  the same validation criterion: pointwise capped error e_h at the test scoring horizons V on 20
  common validation origins (pointwise because a direct model predicts only at its fitted
  horizons), failures/out-of-bound (> 1e3·max|x_train|) charged 10 from that step on; production
  tolerance rule (D3 "fewest terms" = active coefficients summed over its horizon maps); refit on
  train + validation. Candidate counts are equal; regressions counted (R3: 1, D3: |V| per
  candidate). Controls: persistence P0; LinearAR (AR) with order from {1, 2, 4, 8, 16, 32} chosen
  on validation (ties → fewest parameters). Views: lorenz, rossler, oscillator x-only; lorenz full.
- Test origins {32, T/8, T/4} per forecast-set trajectory (32 so that a 32-sample window exists for
  every arm); horizon H = 500 steps (lorenz, rossler: 2500); scoring horizons (1, 10, 100, 500)
  and (1, 50, 500, 2500); LSODA rtol = atol = 1e-8 for continuous rollouts.

## 4. Metrics (evaluator only)
Per arm: per-horizon capped NRMSE (normalised by the observed training scale, cap 10), score =
mean over scoring horizons, VPT (first step with error > 0.5, censored at H), failure rate
(non-finite), divergence rate (failure or error above the cap at any saved step) — over all
eligible forecasts; completed-forecast errors reported separately; chosen L and configuration;
cost (fits/regressions, wall time).

## 5. Primary contrasts (Holm over 3, α = 0.05)
Paired by case; estimate = mean difference with per-system equal weight; 95 % CI from a cell-
stratified bootstrap over seeds; two-sided sign-flip test; failed cases charged (score 10,
rates 1, VPT 0).
- **B1** divergence rate HT_long − HT_short, history family, lorenz x-only cells (3 noise levels).
- **B2** score S_long − S_short, state family, chaotic cells (lorenz, rossler full; 3 noise levels).
- **B3** score D3 − R3, pooled over the four b3 views and three noise levels.
Secondary (descriptive, no multiplicity claim): per-cell tables of every arm; VPT; L
distributions (b2); D3/R3 vs AR and P0; van_der_pol (non-chaotic control) in b1.

## 6. Decision use
No production default changes automatically. A recommendation to lengthen the default validation
horizons for `objective="forecasting"` (or for history/context tuning) is made only if B1 or B2
rejects in favour of the long horizons AND the non-chaotic control (van_der_pol, oscillator) does
not worsen by more than 5 % in score. Direct forecasting stays experimental unless B3 rejects in
its favour; the user decides any change at M7.

## 7. Checks (built in; a failure is reported, never hidden)
State replay identical coefficients; history same pool; equal b3 candidate counts; adapters read
only x_train, x_valid, t and observed forecast data (poisoned clean data → identical picks,
tested). The M6.5c evaluator (no clean query states under `observed_test`) is used if merged
before the run; the freeze commit records which.
