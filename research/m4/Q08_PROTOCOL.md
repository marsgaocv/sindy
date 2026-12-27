# Q-08 study (M4 S2): STLSQ threshold units under column normalization — preregistration

Status: **preregistered, frozen before any result-producing run of `m4-q08-v1`.**
Protocol: `experiments/m4-q08-v1.yaml` (`frozen: true`). Adapter:
`sindy-bench/adapters/q08_study.py` (registered as `q08_study`, env `sindy-dev`). Evaluator hooks
(additive): `sindy_bench.evaluate` (`transform`, `generator_cache`, `scale_states`,
`scale_truth`, `score_q08`) and `sindy_bench.systems.generate(cache=...)`.
Decision context: D-0014 (both `threshold_units` implemented; default stays `"normalized"` until
this study), FEATURE_MATRIX OPT-03 and Q-08, docs/plans/M4.md (S2).
The study changes nothing under `src/`; compat (`sindy.compat.pysindy`) keeps upstream semantics
whatever the outcome.

## 1. Question and motivation

At M3 the preset `stlsq_norm` of `m3-differential-v1` (STLSQ, `normalize_columns=True`,
threshold 0.1 or 0.05, α = 0.05, FD2, polynomial libraries) recovered the exact support in
0/36 candidate cases (and matched PySINDy 2.1.0 on them). All failures were false positives
(0 false negatives; e.g. Lorenz 30/30 terms active). We ask which of the following causes this
and whether the default `threshold_units` should change:

* **(a) threshold semantics**: with unit-L2-norm columns the threshold acts on c_j·‖θ_j‖₂, so a
  fixed threshold is a different physical cutoff τ/‖θ_j‖₂ per column, and ‖θ_j‖₂ grows as √N;
* **(b) the ridge acting in normalized units**: α is added to a Gram matrix with unit diagonal
  (instead of ‖θ_j‖₂², typically 10²–10⁹), so α = 0.05 is a strong, column-weighted ridge;
* **(c) the default value** being inappropriate for the unit system (a tuned normalized threshold
  could work);
* **(d) something else**, e.g. a bug (checked against the M3 numbers, §7).

## 2. Arms and factors (all crossed; paired on identical data)

| factor | levels |
|---|---|
| arm | `none` (normalize_columns=False; threshold in physical units) · `norm_normalized` (normalize_columns=True, threshold_units="normalized", upstream) · `norm_physical` (normalize_columns=True, threshold_units="physical") |
| ridge α | 0 · 0.05 (package and PySINDy default). With normalization α acts on normalized coefficients (both normalized arms). |
| parameter setting | **default**: the M3 per-system threshold (0.05 oscillator, 0.1 otherwise), in the arm's own units · **validation-selected**: §4 |
| system | oscillator, lorenz, van_der_pol, duffing, lotka_volterra, hopf, rossler (registered in `sindy-bench/sindy_bench/systems.py`; libraries as in M3: polynomial degree 2 for oscillator/lorenz/lotka_volterra/rossler, 3 for van_der_pol/duffing/hopf; all truths representable) |
| noise | 0, 0.001, 0.01, 0.05 × per-channel clean std (registered observation model, applied to train/valid/test) |
| sample size | n_steps × {0.25, 1, 4} of the system default at fixed dt (shorter/longer duration, same spacing); applies to every split |
| feature scaling | state channel j multiplied by s_j = base^j, base ∈ {1, 10, 0.1} (2-D: (1, base); 3-D: (1, base, base²)) |
| seed | 11, 29, 37, 41, 53, 61, 73, 89 (11 and 29 are the M3 seeds) |

7 × 4 × 3 × 3 × 8 = **2016 cases (datasets)**. Per case: 3 arms × 2 α × (1 default + K
candidates) STLSQ fits, K = P·D (12 for oscillator and lotka_volterra, 20 for van_der_pol,
duffing and hopf, 30 for lorenz and rossler) → 6·(K+1) = 78 to 186 fits per case.
Fixed for every fit: FD order 2 (one-sided boundary), max_iter 20, unbias=True.
The `alpha × arm` crossing separates the effects: `norm_physical, α=0` vs `norm_normalized, α=0`
is the pure threshold-unit effect; `α=0.05` vs `α=0` within an arm is the ridge effect in that
arm's units; `none` vs `norm_physical` at α = 0 is a pure conditioning comparison (identical
mathematics), at α = 0.05 the difference between a physical-units and a normalized-units ridge.

### Feature-scaling transform (evaluator side, `evaluate.scale_states`/`scale_truth`)
z = S x with S = diag(s). Every state array (train/valid/test observations and clean states,
true derivatives) is multiplied by s along the channel axis, and the per-channel scale too
(noise is std-proportional per channel, so scaling after observation equals observing the
scaled system). For a polynomial system x_i' = Σ c_{i,e} x^e, the scaled system is
z_i' = Σ c_{i,e} · s_i / Π_j s_j^{e_j} · z^e, so each true coefficient becomes
c · s_i / Π_j s_j^{e_j}. Scoring (support, coefficient error, derivative and forecast errors)
is done in z coordinates. The adapter never sees s or the truth.

## 3. Hypotheses (stated before running)

* **H1 (threshold semantics, default value)**: `norm_normalized` at the default threshold has
  near-zero exact recovery (replicating M3), dominated by false positives, **also at α = 0**;
  the cause is that τ is compared with c_j·‖θ_j‖₂ (true normalized coefficients are O(10²–10⁴)
  here), so spurious coefficients from FD error or noise survive. Prediction: C3 > 0 and the
  first-iterate diagnostic shows many false terms with |c_j|·‖θ_j‖₂ ≥ τ.
* **H2 (equivalence up to conditioning)**: `norm_physical, α=0` and `none, α=0` produce identical
  supports in ≥ 99 % of all fitted variants (default and every candidate); any difference is a
  near-threshold or conditioning case.
* **H3 (ridge in normalized units)**: α = 0.05 lowers exact recovery under both normalized arms
  (C4 > 0, C5 > 0) and adds false positives (ridge bias leaks into correlated false terms), while
  in `none` α = 0.05 is nearly inert.
* **H4 (tuning)**: under validation selection the arm differences shrink relative to default
  parameters, because thresholds are a reparametrization; remaining differences come from the
  ridge (α = 0.05 with normalization) and from pool coverage.
* **H5 (scaling)**: physical-unit defaults (`none`, `norm_physical`) lose recovery under feature
  scaling base 10 / 0.1 (true magnitudes move by up to 10^±3); `norm_normalized` is invariant to
  input scaling but not output scaling.

## 4. Tuning budget and selection rule (validation split only)

* **Budget**: the same number of candidates for every arm × α in a case: K = P·D.
* **Candidate rule (arm-symmetric, "first-iterate path")**: fit STLSQ with threshold 0, the
  arm's α and `unbias=False` (one ridge solve on the full library, the first STLSQ iterate);
  express the coefficients in the arm's threshold units (physical coefficients for `none` and
  `norm_physical`, c_j·‖θ_j‖₂ for `norm_normalized`); sort the P·D magnitudes a_(1) ≤ … ≤ a_(PD);
  candidates are a_(1)/2 and the geometric midpoints √(a_(k) a_(k+1)), k = 1..PD−1. Every
  first-iterate support that a single threshold can produce is thus reachable in every arm.
* **Validation loss**: on the observed validation trajectory (own IC seed; noisy at noise > 0),
  ŷ = Θ(x_valid)·Ξ vs the FD2 derivative of x_valid; per-sample loss = mean over channels of
  squared error / variance of that channel's FD derivative; split into 10 contiguous blocks.
* **Selection (one-standard-error rule, plan §7.2)**: b = candidate with the lowest mean block
  loss; eligible = candidates with mean ≤ mean_b + SE_b (SE_b = sample std of b's block losses /
  √10); choose the fewest active terms, then the larger threshold, then the lower index.
  Candidates whose fit fails or is non-finite have loss +∞ and are never selected; if all fail,
  the selection is recorded as failed (counts as no recovery).
* The test split is never used for selection. α is not tuned (it is a design factor). The
  oracle (best exact recovery in the pool, from evaluator truth) is a post hoc diagnostic only.

## 5. Metrics

* **Primary**: exact support recovery (score-v1: active = |c| > 1e-8 after mapping to the
  canonical basis; exact = estimated active set equals the true set), per dataset × arm × α ×
  setting.
* **Secondary**: support F1, false positives / negatives, number of active terms, coefficient
  relative Frobenius error (in z coordinates), validation loss of the selected model, test
  derivative NRMSE (clean test states, ≤ 1000 evenly strided points, true derivatives), rollout
  error from the forecast-test IC over the test window (LSODA rtol = atol = 1e-8, max 1e5 steps,
  ≤ 1000 strided output points): `forecast_nrmse_h0.1` and rollout failure rate.
* **Diagnostics**: (i) first-iterate counts at the default threshold — true terms kept / false
  terms kept by the unthresholded ridge and LS (α = 0) coefficients in each arm's units;
  (ii) true terms whose |c| (physical) or |c|·‖θ_j‖₂ (normalized) is below τ; (iii) column-norm
  range; (iv) pool coverage (oracle) and selection gap; (v) support agreement `none` vs
  `norm_physical` at α = 0 over every variant; (vi) pipeline check: each headline variant
  refitted through `sindy.SINDy` must reproduce the direct-optimizer coefficients.

## 6. Statistical analysis (fixed before the run)

* Unit: dataset; independence unit (cluster): (system, seed) — the 36 datasets of a cluster share
  initial conditions. 56 clusters, 8 per system.
* Aggregation: per-system rates first (mean over that system's datasets), then the equal-weight
  mean over the 7 systems. Breakdowns by noise, sample size and scaling use the same
  equal-weight-over-systems rule within the level.
* Intervals: 95 % percentile CIs from a stratified cluster bootstrap (resample the 8 seeds with
  replacement within each system; 10 000 replicates; seed 20261227). Paired differences use the
  same resampled clusters for both arms.
* Primary contrasts (difference in equal-weight exact-recovery rate; family of 8, Holm–Bonferroni
  at 0.05 on two-sided sign-flip permutation p-values of the per-cluster paired mean differences,
  stratified equal-weight statistic, 20 000 sign-flip draws):
  * C1 default, α=0.05: `norm_normalized` − `none`
  * C2 default, α=0.05: `norm_physical` − `norm_normalized`
  * C3 default, α=0: `norm_physical` − `norm_normalized` (threshold units without ridge)
  * C4 default, `norm_normalized`: α=0 − α=0.05 (ridge effect, normalized thresholds)
  * C5 default, `norm_physical`: α=0 − α=0.05 (ridge effect, physical thresholds)
  * C6 selected, α=0.05: `norm_physical` − `norm_normalized`
  * C7 selected, α=0: `norm_physical` − `norm_normalized`
  * C8 selected, α=0.05: `none` − `norm_normalized`
* Everything else (breakdowns, secondary metrics, other contrasts) is exploratory and reported
  with CIs but without significance claims.
* Equivalence (H2): fraction of variants (default + all candidates, α = 0) whose support from
  `none` and `norm_physical` is identical; H2 holds if ≥ 0.99 overall.

## 7. Bug check against M3

The study's standard-scorer output (`coef` = `norm_normalized`, default threshold, α = 0.05) on
the datasets with n_steps_factor = 1, state_scale_base = 1, noise ∈ {0, 0.01}, seeds {11, 29}
is the M3 preset `stlsq_norm` configuration on the same generated data. Its coefficients must
equal the M3 candidate run R20261227-033152-m3-differential-v1-candidate-57de output to
round-off (max |Δ| ≤ 1e-10 relative), and its support metrics must match exactly. A mismatch is
investigated as a possible bug before any conclusion is drawn.

## 8. Recommendation rule (fixed now; the user decides)

Recommend changing the default `threshold_units` to `"physical"` only if (i) C2 is positive and
significant after Holm, and (ii) under validation selection `norm_physical` is not worse than
`norm_normalized` by more than 5 percentage points at either α (lower 95 % CI bound of C6 and C7
> −0.05). Otherwise recommend keeping `"normalized"` as the default and documenting its units.
Independently, report whether the default α = 0.05 is appropriate in normalized units (C4/C5).

## 9. Exclusions, stopping and deviations

* No exclusions: every case and variant is reported; failed cases are listed and count as no
  recovery for all arms (paired, so they do not bias differences).
* The frozen protocol is run once on a committed clean tree. An interrupted run is resumed with
  `./h resume`; nothing is rerun because of its results. If an adapter or evaluator bug is found
  after the run, the run is kept, the bug documented, and a corrected protocol `m4-q08-v2` is
  frozen and run; both are reported.
* Draft/smoke runs use `experiments/m4-q08-draft-v0.yaml` (purpose `development`, not frozen),
  are kept under `results/runs/*m4-q08-draft-v0*` and are never evidence. Two draft runs were made
  before this freeze to debug the adapter and estimate cost (24 cases: lorenz and duffing, seed 11,
  noise {0, 0.01}, three sizes, scaling {1, 10}); their outputs were inspected for debugging,
  which led to one design change before freezing: the validation tie tolerance was changed from a
  fixed 5 % relative tolerance (which selected models missing true terms at 1 % noise and dense
  models on clean data) to the one-standard-error block rule above.
* Cost estimate (from the drafts): 2–22 s per case on one core (largest: 3-D systems at 4× size),
  ≈ 2016 cases / 16 concurrent jobs ≈ 20–30 min wall. Bulky per-case arrays (`work/*/artifacts/*.npz`,
  ~1 MB per case) stay on disk and are not committed; the case JSONs, run config, events and
  manifest are committed. The data are regenerable deterministically (spec `data_hash`).
