# M6c scientific pilot: discovery-selected vs forecasting-selected models (preregistration)

Status: **preregistered, frozen before any result-producing run of `m6c-pilot-v1`.**
Protocol: `experiments/m6c-pilot-v1.yaml` (`frozen: true`). Adapter:
`sindy-bench/adapters/m6c_pilot.py` (registered as `m6c_pilot`, env `sindy-dev`). Scoring:
`sindy-bench/sindy_bench/evaluate.py: score_m6c` (evaluator process only). Analysis:
`sindy-bench/tools/m6c_analysis.py`. All are committed together with this file, before the run.
The only earlier executions were smoke tests on non-pilot seeds: scratch runs on seed 9001, and
the harness run `R20261227-225154-m6c-pilot-draft-v0-m6c_pilot-3455` of
`experiments/m6c-pilot-draft-v0.yaml` on seeds 9101–9102. They checked the plumbing and are not
evidence. Changes made after the smoke runs and before freezing are listed in §8.

Task: user message 8 (M6c) and `docs/plans/M6.md` §C. MASTER_PLAN §7 (forecasting and
selection) and §8.3 (default / validation-selected / oracle settings).

## 1. Questions

- **Q1 (primary).** Is the model selected for equation discovery also the best model for
  forecasting? On equal candidate pools: does the `objective="forecasting"` selection (SF) have
  lower test forecast error than the `objective="discovery"` selection (SD)? And does SD have
  higher support F1 than SF?
- **Q2 (primary).** Does validation-based selection improve on the frozen defaults (D0), for each
  objective, on that objective's own metric?
- **Q3 (secondary, descriptive).** Results for every forecasting mode (state, history, context,
  direct multi-step) against the persistence and linear-autoregression baselines, with tuning
  cost and latency.
- **Q4 (exploratory).** How do the individual criteria compare on equal pools: derivative,
  one-step, rollout, stability and AIC/BIC? And how far is each pick from the post hoc oracle?

## 2. Data (development tier only)

- **Generator** `gen-v1` (`sindy-bench/sindy_bench/systems.py`).
- **Seeds:** fresh development seeds **6001–6010**. No protocol under `experiments/` used them
  before (checked with grep before freezing).
- **Splits per seed:** disjoint initial-condition splits train (1 trajectory), valid (1) and
  test (4, set by `n_test: 4`). The evaluator splits test into a derivative-query set (indices
  0, 2; unused here) and a forecast set (indices 1, 3) (F-0004).
- **Noise:** additive Gaussian, σ = noise × per-channel training std. Applied to every split.
- **What the adapter sees:**
  - observed `x_train` and `x_valid` (`fit.npz`);
  - the **observed (noisy)** forecast-set test trajectories `obs_forecast` (`query.npz`, opt-in
    key `observed_test: true`), from which forecast origins, history windows and contexts are
    taken.
- **Evaluator only:** clean test futures, the per-channel training scale, generator parameters
  and the true coefficients. They never reach the adapter.
- **Sealed:** the M9 final test and the hidden tier. No `purpose: test` protocol, no private data.

| view | systems | observed | family |
|---|---|---|---|
| full | oscillator (linear, exact expm data), van_der_pol, duffing (nonlinear), lorenz (chaotic) | all | state (SINDy) |
| partial | oscillator, lorenz | x only (channel 0) | history (delay coordinates) |

Noise is 0, 1 % or 5 %. That gives (4 + 2) × 3 noise levels × 10 seeds = **180 cases**.

## 3. Arms (identical data within a case)

**State family (view full)**
- **D0 (default):** `sindy.fit([x_train, x_valid], dt)` with the package defaults: FD(2),
  Polynomial(2), STLSQ(0.1, α 0.05) (D-0017). It is fitted on the same data as the selected arms'
  refits, so the contrast isolates the configuration.
- **SD:** `sindy.fit(x_train, dt, objective="discovery", tune=True, validation=x_valid)`.
- **SF:** the same call with `objective="forecasting"`.
- **pool:** every candidate of SD's pool, refitted on train + validation exactly like the
  `refit=True` selection refit. It is used for the oracle and the Q4 picks.
- **Checks recorded per case:** SD's and SF's pools are identical; their score tables are
  identical; the refits of the chosen candidates equal the tuned models bitwise.
- **DF (experimental direct multi-step):** `DirectForecaster(horizons=1..H, lags=1)` with
  frozen defaults, fitted on train + validation.

**History family (view partial)**
- **H0:** `HistoryModel(lags=4)` with the package defaults, fitted on train + validation.
- **HT:** `sindy.select.tune_context(x_train, kind="history", lags=None)`. This selects L in
  {1, 2, 4, 8}, degree in {1, 2} and the threshold on a chronological split of the training
  trajectory. The chosen configuration is then refitted on train + validation.
- **DF:** `DirectForecaster(horizons=1..H, lags=L_HT)` with frozen defaults otherwise.

**Both families**
- **B0:** `sindy.baselines.Persistence`.
- **B1:** `sindy.baselines.LinearAR(order=L)`, refitted on train + validation. L in {1, 2, 4, 8}
  is chosen on the validation trajectory by the package rollout criterion: horizons 10/25/50,
  ≤ 20 origins, training-scale normalization, capped at 10, failures charged 10. The rule is
  tolerance 5 % with the fewest parameters among ties.

**Context forecasting (Q3), both families, on each forecast-set test trajectory**
- The context is the first 60 % (Tc samples); the forecast is the remaining min(H, T − Tc)
  samples.
- **CX0:** `sindy.forecast(context, horizon, dt, kind, tune=False)` with frozen defaults.
- **CXT:** the same with `tune=True` (context-internal chronological split with purge, then a
  refit on the whole context; `sindy.select.tune_context`).
- **CB0 / CB1:** persistence and LinearAR (the B1 order), fitted on the context alone.
- Latency counts fit + tune + rollout per context.

## 4. Selection, as implemented at the frozen commit (`src/sindy/select.py`)

- **Split:** explicit validation trajectory; one validation unit; no purge between separate
  trajectories.
- **Pool** (built from the training trajectory only; entry 0 is the base/default):
  - Differentiation in {FD(2) (base), FD(4), SmoothedFD(window 7), SmoothedFD(window 15)}.
  - Polynomial degree in {1, 2, 3}.
  - STLSQ (α of the base) with n = 10 thresholds on `geomspace(max(p5, 1e-4·max), max)` of
    |ξ_LS|, the unregularized least-squares coefficients on the training rows for that
    (differentiation, library) pair.
  - Budget 200 candidate fits. With 121 candidates the default pool is not truncated.
- **Criteria** (validation only; s_x and s_d are training-scale standard deviations):
  - derivative = mean(((Θ(x̃)ξ − ẋ_ref)/s_d)²), where ẋ_ref is a fixed reference
    `SavitzkyGolay(4, 4, order 3)` applied to the validation trajectory alone. It is the same
    target for every candidate.
  - one-step = mean(((x̂_{k+1} − x_{k+1})/s_x)²) after one RK4 step from each sample.
  - rollout = mean over horizons h ∈ {10, 25, 50} of e_h = sqrt(mean over k ≤ h and channels
    of ((x̂ − x)/s_x)²), from ≤ 20 origins with vectorized RK4 on the sample grid. Each e_h is
    capped at 10, and a non-finite rollout or one above 1e3·max|x_train| is charged 10.
  - stability = the fraction of 8 block-bootstrap refits reproducing the support.
  - AIC/BIC on thinned derivative residuals, only when the lag-1 autocorrelation is ≤ 0.3.
- **Rules:**
  - With one validation unit the rule is `tolerance`: eligible if L ≤ L_best + max(0.05·|L_best|, 1e-8).
  - Tie-break: fewest active terms, then the largest sparsity parameter, then pool order.
  - Discovery uses the derivative criterion; forecasting uses rollout.
  - Refit on train + validation.
  - The report flags `refit.support_changed` when the refit changes the selected support (§8).

## 5. Metrics (`score_m6c`, evaluator only)

- **Forecast origins:** k₀ ∈ {8, ⌊T/8⌋, ⌊T/4⌋} on each of the 2 forecast-set trajectories, so 6
  forecasts per case. State models start from the observed (noisy) state at k₀. History and
  window models start from the observed window ending at k₀. Only future samples are scored.
- **Horizon:** H = 500 steps for oscillator, van_der_pol and duffing (dt 0.01, 5 time units),
  with scoring horizons h ∈ {1, 10, 100, 500}. For Lorenz (dt 0.002, 5 time units ≈ 4.5 Lyapunov
  times), H = 2500 with h ∈ {1, 50, 500, 2500}.
- **Integration:** LSODA, rtol = atol = 1e-8, max_abs 1e10.
- **Error and score:**
  - e(h) = sqrt(mean over channels of ((x̂ − x_clean)/σ_c)²), pointwise at step h, where σ_c is
    the training clean scale of the observed channel.
  - **Forecast score** = mean over horizons of the mean over the 6 forecasts of min(e(h), 10),
    with every step from the first non-finite one onward charged 10.
  - **VPT** = the first step with e > 0.5 (`metrics.VPT_THRESHOLD`) times dt, censored at H·dt.
  - **Failure rate** = the fraction of forecasts with any non-finite step.
- **Pool candidates** are scored on the saved grid: the scoring horizons plus 50 evenly spaced
  steps. Their VPT therefore has resolution H/50.
- **Discovery:** support precision, recall, F1 and exact recovery, against the registry truth in
  the canonical exponent basis (activity |c| > 1e-8). Coefficient error is ‖Ξ − Ξ*‖_F / ‖Ξ*‖_F.
  For oscillator/partial, the truth is the exact Cayley–Hamilton delay recursion
  y[k+1] = 2e^{−a dt}cos(ω dt) y[k] − e^{−2a dt} y[k−1]. Lorenz/partial has no truth and gets
  forecasting metrics only.
- **Context arms** are scored on the clean continuation of each context. The horizons are those
  ≤ the context horizon.
- **Cost:** number of fits and tuning wall time from the selection report; latency per context;
  arm wall times. Everything is single-threaded on CPU.

## 6. Analysis (`m6c_analysis.py`)

- **Statistical unit:** the seed. Cell = system × view × noise.
- **Failure charges:** a failed case or arm is charged score 10 and F1 0.
- **Primary contrasts**, pooled over the 12 full-observation cells:
  - Method: equal-weight mean of per-cell mean paired differences, a cell-stratified bootstrap
    over seeds (95 % percentile CI), and two-sided sign-flip p-values, Holm over the 4
    contrasts at 0.05.
  - **P1:** score(SD) − score(SF); > 0 means the forecasting pick forecasts better.
  - **P2:** F1(SD) − F1(SF); > 0 means the discovery pick recovers support better.
  - **P3a:** F1(SD) − F1(D0).
  - **P3b:** score(D0) − score(SF).
- **Per-cell Q1 verdict:**
  - **supported** if the same-model rate (SD and SF choose the same pool index) is ≥ 80 %, or the
    P1 95 % CI lies within ±5 % of the cell's mean SF score (equivalence);
  - **rejected** if the CI lies entirely above 0 and the median relative difference is ≥ 5 %;
  - **reversed** if the CI lies entirely below 0;
  - **inconclusive** otherwise.
- **Q3 and Q4** are descriptive only: per-cell means of every arm, the equal-pool criterion picks
  and the post hoc oracles (the best pool F1 and the best pool test score, which use truth and
  are diagnostics only, never selectors).
- **Reported checks:** pool and table identity, and the refit identity.

## 7. Failure handling

- Every case and every arm is recorded. Arm errors are captured and charged as above.
- Failed and timed-out cases are final; the only resumption is the harness resume of
  interrupted cases.
- A selection that falls back to frozen defaults is reported as a fallback within its arm.
- Adapter or scoring bugs found after freezing are handled by a written addendum before any
  rerun, under a new protocol id (v2). The v1 results are kept.

## 8. Changes after the smoke runs, before freezing (not driven by pilot data)

1. **Evaluator (`score_m6c`):** the generator parameters are now passed to it. The
   oscillator/partial delay truth needs them, and the first smoke run crashed without them.
2. **Package (`sindy.select`):** the report now flags `refit.support_changed`.
   - On seed 9001 (oscillator, 1 % noise), the base configuration had the true 4-term support on
     the training trajectory. Its refit on train + validation dropped the two damping terms, whose
     true value −0.1 sits exactly at the default threshold 0.1.
   - Selection itself is unchanged. This is a diagnostic plus a warning, with a regression test.
   - The tie-break ("largest sparsity parameter") prefers such borderline candidates. It is
     recorded here as a known property of the preregistered rule and is **not** changed for this
     pilot.
3. **Analysis:** the per-cell verdict is now an equivalence test, not "CI includes 0".
   Absence of a significant difference is no longer read as support. The VPT threshold is the
   repository's `metrics.VPT_THRESHOLD = 0.5` (the draft said 0.4). Forecast origins are
   {8, T/8, T/4}, so the longest horizon fits inside every test trajectory.
4. **Scoring (`_m6c_forecast`):** every step from a forecast's first non-finite step onward is
   charged the cap. Before this change, an isolated non-finite step was charged only
   pointwise. The scoring unit test `tests/bench/test_m6c_scoring.py` found this; the package
   already sets every later step of a failed rollout to NaN.

## Addendum A (after the run, from the independent review M6-R9; no effect on results)

The prose of §2 understated what the adapter process *can read*.

- **What `query.npz` holds.** Besides `obs_forecast`, it holds the clean `x_query` (the
  derivative-query test trajectories) and `x0` (the clean initial states of the forecast set).
  The evaluator writes both for every ODE protocol (`evaluate.prepare`).
- **Other reachable information.** The adapter also has the `sindy-bench` sources on its path,
  and the case seed in its input file.
- **What the adapter actually reads.** The reviewer grepped `sindy-bench/adapters/m6c_pilot.py`,
  and the lead confirmed it. The adapter reads only `x_train`, `x_valid` and `t` from `fit.npz`,
  and `obs_forecast` from `query.npz`. Forecast windows end at their origin, and contexts end at
  Tc. Selection (SD, SF, HT) sees only the training and validation trajectories. No clean or
  future data entered any fit or selection.
- **Status of v1.** The yaml stays frozen and v1 results are unchanged.
- **For future protocols.** When `observed_test` is set, the evaluator should not also write
  `x_query`/`x0` (or should drop them). This is recorded as an M7 freeze item.

## Addendum B (after the run; code change from review M6-R3; no effect on v1 results)

At the frozen commit, `sindy.forecast(kind="history", tune=True)` resolved `lags=None` to L = 4
before tuning. In v1, the context-tuned history arm (CXT, partial view) therefore tuned degree
and threshold only, with L = 4 fixed. The HT arm called `sindy.select.tune_context(lags=None)`
directly and did tune L over 1, 2, 4, 8.

After the review, `sindy.forecast(kind="history", tune=True, lags=None)` also tunes L. A rerun of
this protocol on the current code would therefore produce a different CXT partial-view arm. The
v1 results describe the code at the frozen commit.

## Addendum C (after the run; analysis-rule disclosure from re-review N-5; no effect on v1 results)

After the review fix n-7, `cell_p1` charges a failed case M6C_CAP = 10 in both arms. Such a case
adds 0 to the per-cell difference, but it raises the cell's mean SF score and so widens the ±5 %
equivalence margin of §6, which makes "supported" easier to reach. Example from the re-review
probe: marking one duffing/full/0 case as failed moves that cell's margin from about 4e-9 to 0.05.
v1 has 0 failed cases, so its verdicts are unaffected. Future protocols should compute the margin
over completed cases only (M7 freeze item).

## Addendum D (M6.5c, 2026-12-28): replication under the corrected evaluator

The Addendum A item is implemented (M6.5c, commit f7b5a4d5): under `observed_test` the
adapter-visible query file holds only the observed forecast data; no clean state (`x_query`,
`x0`) is written, and a test checks every adapter-visible array against the clean data. The v1
protocol is replicated unchanged as `m6c-pilot-v1r-v1` (same 180 cases and seeds, frozen before
its run) and compared case by case with R20261227-230132 using `sindy-bench/tools/compare_runs.py`;
v1 results stand unless the comparison finds an adapter-output difference, which would be
reported here.

## Addendum D result (M7 review M7-R14, 2026-12-28)

The comparison of R20261227-230132 (v1) with R20261228-020113 (v1r) is committed as
`results/reports/m6c_v1r_compare.json` (the default ignore list, `timings`) and
`results/reports/m6c_v1r_compare_ignore_metadata.json` (`--ignore-metadata`, which also ignores
`latency`, `tune_wall_s`, `wall_time` and `settings`). Under the default list, 0/180 cases match,
because every `m6c_json` record differs in wall-clock fields and in the configuration echo. With
`--ignore-metadata`, 122/180 cases match. The other 58 are x-only cases (oscillator 30 of 30,
lorenz 28 of 30) that differ in `pred_CXT`; 6 of them also differ in `arms/CXT/ok[]`. That is the
Addendum B change to the CXT arm. Every other prediction array is byte-identical, so no other
adapter output differs. The v1 primary contrasts (P1, P2, P3a, P3b) stand. The earlier summary in
`m65_findings.md` overstated this as "bitwise identical in every saved array"
(`results/reports/m65_errata.md` E4).
