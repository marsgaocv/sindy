# M6c scientific pilot: discovery-selected vs forecasting-selected models (preregistration)

Status: **DRAFT, not yet frozen.** The protocol yaml `experiments/m6c-pilot-v1.yaml` and this
file are frozen together, before any result-producing run, once the selection API of stream B
(`sindy.select`) and the forecasting API of stream A are merged. Smoke runs before freezing use
only the draft protocol `m6c-pilot-draft-v0` on seeds outside 6001–6010, and they are not evidence.

Task: user message 8 (M6c) and `docs/plans/M6.md` §C. MASTER_PLAN §7 (forecasting and
selection) and §8.3 (default / validation-selected / oracle settings).

## 1. Questions

- **Q1 (primary):** is the model selected for equation discovery also the best model for
  forecasting? Operationally, on equal candidate pools: does the `objective="forecasting"`
  selection have lower test forecast error than the `objective="discovery"` selection? And does
  the discovery selection have higher support F1 than the forecasting selection?
- **Q2 (primary):** does validation-based selection improve on the frozen defaults, for each
  objective, on that objective's own metric?
- **Q3 (secondary, descriptive):** results for every forecasting mode (state, history, context,
  direct multi-step), against persistence and linear autoregression baselines.
- **Q4 (exploratory):** how do the individual criteria compare on equal pools: derivative
  error, one-step error, rollout error, support stability, AIC/BIC, and the sparsity frontier?

## 2. Data (development tier only)

- Generator `gen-v1` (`sindy-bench/sindy_bench/systems.py`). Fresh development seeds
  **6001–6010**, never used before (checked with `grep` over `experiments/` at drafting time).
  For each seed the generator gives disjoint initial-condition splits train (1 trajectory),
  valid (1) and test (2).
- Only the observed `obs_train` and `obs_valid` reach fitting and selection. `obs_test` gives
  the forecast origins and context windows. Clean test trajectories and true coefficients are
  read **only by the analysis script**, after the run. The adapter never receives truth.
- The M9 final test and the hidden tier stay sealed: no `purpose: test` protocol and no private
  data.

| cell | system | observed | family | notes |
|---|---|---|---|---|
| S1 | oscillator (linear) | x, y | state | exact analytic data |
| S2 | van_der_pol | x, y | state | |
| S3 | duffing | x, y | state | cubic term needs degree 3 |
| S4 | lorenz (chaotic) | x, y, z | state | VPT is the headline forecast metric |
| S5 | oscillator, partial | x only | history | an exact linear delay recursion exists (lag 2) |
| S6 | lorenz, partial | x only | history | no finite closed form; forecasting only |

Noise: 0, 1 % and 5 % of the per-channel training standard deviation (additive Gaussian, as in
`observe`). That gives 6 × 3 × 10 = 180 cases.

## 3. Arms (identical data within a case)

Full observation (S1–S4):

| arm | definition |
|---|---|
| D0 default | `sindy.fit(obs_train, dt)` with package defaults (frozen, D-0017) |
| SD discovery-selected | `sindy.fit(obs_train, dt, objective="discovery", tune=True, validation=obs_valid)` |
| SF forecasting-selected | the same call with `objective="forecasting"` |
| OR oracle (post hoc) | best pool member by the evaluator's truth metric (support F1 for discovery, test forecast score for forecasting). Diagnostic only, never a selector |
| B0 persistence | `sindy.baselines.Persistence` |
| B1 linear AR | `sindy.baselines.LinearAR(order=L)`, with L ∈ {1, 2, 4, 8} chosen on obs_valid by the same rollout criterion and budget rule as SF |

SD and SF receive **the same candidate pool**, built from training data only, with the same
budget (number of fits). They differ only in the criterion and rule (§4). The pool, every
candidate's coefficients, and every candidate's test predictions are saved, so that the
oracle and the Q4 criterion comparisons are computed on exactly the same pool.

Partial observation (S5, S6): the families are `HistoryModel` (lags in the pool) and
`DirectForecaster` (experimental, horizons 1..H, the same lags and pool). They are compared
with B0 and B1. The discovery arm is reported for S5 only, where the delay-coordinate recursion
has a known support; S6 has none.

Context forecasting (Q3), on the test trajectories of S1–S6: the context is the first 60 % of
a test trajectory, and the forecast covers the rest. Arms: `sindy.forecast(context, ...)` with
frozen defaults, and with `tune=True` (context-internal chronological validation), plus B0 and
B1 fitted on the context alone. Latency counts fitting, tuning and rollout.

## 4. Selection (as implemented in `sindy.select`, stream B; definitions copied here at freezing)

To be completed at freezing from the merged code. The criteria definitions, the 1-SE /
tolerance rule, the purge, the pool axes and grid sizes, and the budget are copied verbatim with
the commit hash. They may not change after freezing.

## 5. Metrics (computed by `sindy-bench/tools/m6c_analysis.py`)

- **Discovery:** support precision, recall, F1 and exact recovery against the registry truth in
  the canonical basis. Coefficient error ‖Ξ − Ξ*‖_F / ‖Ξ*‖_F, on the union of supports.
- **Forecasting:** from each test trajectory, origins at k₀ ∈ {L_max, T/4, T/2}, giving 2 × 3 = 6
  forecasts per case. NRMSE(h) = RMS over channels of (x̂ − x_clean)/σ_c at horizons
  h ∈ {1, 10, 100, 500} steps, where σ_c is the per-channel training scale. The forecast
  score is the mean over horizons of min(NRMSE(h), 10), with failed or non-finite rollouts charged 10.
  VPT is the first time NRMSE exceeds 0.4, in model time units (reported for every system;
  headline for Lorenz).
- **Failure rate** is the fraction of rollouts with status ≠ success.
- **Cost:** number of fits, tuning wall time, total latency (fit + tune + rollout), single-threaded.

## 6. Analysis

- The statistical unit is the seed (paired across arms within a case).
- Estimates are reported per system × noise cell first: medians and paired differences with
  95 % bootstrap CIs over seeds (10,000 resamples, percentile method).
- **Primary contrasts**, pooled over the full-observation cells S1–S4 with a cell-stratified
  bootstrap and sign-flip permutation p-values, Holm-adjusted over the family of four:
  - P1: forecast score SD − SF (H1: > 0);
  - P2: support F1 SD − SF (H1: > 0);
  - P3a: F1 SD − D0;
  - P3b: forecast score D0 − SF.
- **Same-model rate:** the fraction of cases where SD and SF choose the identical candidate.
- Q3 and Q4 are descriptive, with no inferential claims.
- **Interpretation, fixed in advance:** "the discovery-selected model is also optimal for
  forecasting" is supported in a cell when the P1 CI includes 0, or the same-model rate is ≥ 80 %.
  It is rejected when the CI lies entirely above 0 with a median relative difference ≥ 5 %.

## 7. Failure handling

Every case is recorded. Failed and timed-out cases are final; the harness never retries them.
A selection that falls back to frozen defaults is recorded as a fallback and analysed in its arm.
Adapter bugs found after freezing are handled by a written addendum before any rerun, under a
new protocol id (v2). Results from v1 are kept.
