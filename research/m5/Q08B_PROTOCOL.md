# Q-08b study (M5, separate follow-up): ridge penalty coordinates under column normalization — preregistration

Status: **preregistered, frozen before any result-producing run of `m5-q08b-v1`.**
Protocol: `experiments/m5-q08b-v1.yaml` (`frozen: true`). Adapter:
`sindy-bench/adapters/q08b_study.py` (registered as `q08b_study`, env `sindy-dev`). R2 helper:
`sindy-bench/sindy_bench/q08b_ridge.py`. Analysis: `sindy-bench/tools/q08b_analysis.py`
(written and committed with this file; it reuses the M4 bootstrap, sign-flip and Holm code of
`sindy-bench/tools/q08_analysis.py`). Unit tests: `tests/bench/test_q08b_ridge.py`.
Task: `M5_DISPATCH.md` §5. Context: D-0017 (Q-08 default unchanged, `threshold_units="normalized"`),
M4 study `research/m4/Q08_PROTOCOL.md` and `results/reports/m4_q08_study.md`, D-0019 (this
follow-up approved, separate from M5 acceptance).

**Nothing in `src/sindy` changes.** D-0017, the package defaults (STLSQ threshold 0.1, α 0.05,
`normalize_columns=False`, `threshold_units="normalized"`) and the compat semantics
(`sindy.compat.pysindy`, upstream PySINDy) are unchanged whatever the outcome; any change the
study suggests is a class-3 change (plan §6.4) that needs its own decision record and the user's
decision.

## 1. Question and motivation

The M4 study found that with `normalize_columns=True` the ridge α acts on the coefficients of the
unit-norm columns, and that this normalized-units ridge (α = 0.05) was the largest single cause of
the M3 0 % exact recovery (C4 +23.6 pp), while the same α in physical units (no normalization)
was nearly inert. α was crossed at {0, 0.05} but not tuned. We now ask, **with α and the
threshold tuned jointly on validation data at equal budgets**: does it matter in which
coordinates the ridge penalty is expressed when the design is normalized?

Notation per fit: Θ (N, P) the training library, D = diag(‖θ_j‖₂) its column L2 norms (all
nonzero; the package refuses zero columns under normalization), X = Θ D⁻¹ the normalized design,
z = D c the coefficients on X (c: original coefficients).

## 2. Arms (paired on identical data; everything else held fixed)

Held fixed in every arm: normalized design X; threshold units "normalized" (term j kept while
|z_j| ≥ τ, the D-0017 default); FD2 derivatives (one-sided boundary); the data splits of the
registered generator (train / validation / test from disjoint IC seeds); the STLSQ solver
(max_iter 20, unbias=True, support iteration and convergence rule, certified Gram-Cholesky with
one corrected semi-normal step and SVD fallback, as `sindy.optimizers._stlsq`); polynomial
libraries as M3/M4.

| arm | penalty | α | implementation |
|---|---|---|---|
| **A0** (shared negative control) | none (α = 0; R1 and R2 coincide) | 0 | `sindy.STLSQ(normalize_columns=True)` |
| **R1** (current behaviour) | α‖z‖² | α = λ | `sindy.STLSQ(normalize_columns=True)` |
| **R2** | α‖D⁻¹z‖² (= α‖c‖², ridge on the original coefficients) | α = λ·g | `q08b_ridge.RidgeUnitsSTLSQ(penalty="original")` |

R2 is solved on X (same conditioning as R1): the ridge matrix αI becomes α·diag(1/‖θ_j‖₂²); the
helper mirrors `_stlsq` line by line and, for the R1 penalty or α = 0, performs bitwise the same
operations as the package (unit-tested; also checked per case, §5).

**Scale-appropriate ranges.** R1's penalty acts on a Gram matrix with unit diagonal. R2's
effective per-coefficient penalty on X is α/‖θ_j‖₂², so α is anchored at
g = geometric mean over columns of ‖θ_j‖₂² (training design only, computed per fit), which makes
the geometric mean of R2's effective penalties equal λ, as in R1. Both arms search the same
grid **λ ∈ {1e-8, 1e-7, …, 1e-1, 1}** (9 values, one per decade): from negligible (below the
smallest normalized Gram eigenvalues seen at M4, ~1e-5) to dominant. α = 0 is not in the R1/R2
pools; it is the separate A0 arm.

## 3. Design (factors crossed; one case = one dataset)

| factor | levels |
|---|---|
| system | oscillator, lorenz, van_der_pol, duffing, lotka_volterra, hopf, rossler (libraries: polynomial degree 2 for oscillator/lorenz/lotka_volterra/rossler, 3 for van_der_pol/duffing/hopf; as M4) |
| noise | 0, 0.001, 0.01, 0.05 × per-channel clean std (as M4) |
| sample size | n_steps × {0.25, 1, 4} at fixed dt (as M4) |
| feature scaling | state channel j × base^j, base ∈ {1, 10, 0.1}; truth transformed by the evaluator (as M4) |
| seed | **101, 103, 107, 109, 113, 127, 131, 137** |

7 × 4 × 3 × 3 × 8 = **2016 cases**. M4 evaluator hooks are reused unchanged (`generator_cache`,
`transform.n_steps_factor`, `transform.state_scale_base`, `score_q08`).

**Seed policy.** Development data only (`purpose: development`; plan data tiers in
`research/PROJECT.md`: development seeds < 10 000). The 8 evaluation seeds are fresh: not used
by `m4-q08-v1` (11, 29, 37, 41, 53, 61, 73, 89) or by any other protocol in `experiments/`.
Draft/smoke runs use only seed 97, which is not an evaluation seed. Final-test and hidden data
stay sealed: no `purpose: test` protocol, nothing from `/home/mars/sindy_private`.

## 4. Search budget and selection (validation split only)

* **Threshold candidates per (arm, λ)**: the M4 arm-symmetric first-iterate path rule on that
  arm's own unthresholded ridge fit (threshold 0, `unbias=False`) in normalized units |z|:
  sorted magnitudes a_(1) ≤ … ≤ a_(PD); candidates a_(1)/2 and √(a_(k)a_(k+1)), K = P·D values.
* **Budget**: R1 and R2 each have 9 × K candidates (λ, τ); A0 has K. Equal for R1 and R2 in
  every case (K = 12 to 30, so 108 to 270 per arm).
* **Validation loss** (as M4): ŷ = Θ(x_valid)Ξ vs the FD2 derivative of the observed validation
  trajectory, per-sample mean over channels of squared error / channel variance, 10 contiguous
  blocks.
* **Joint selection (one-SE rule)**: over the arm's whole pool, b = lowest mean block loss;
  eligible = mean ≤ mean_b + SE_b; choose the fewest active terms, then the larger λ, then the
  larger τ, then the lower index. Non-finite fits have loss +∞; if all fail the selection is a
  failure (no recovery, forecast score 1). A0 uses the same rule over its K candidates.
* The test split is never used for selection; truth is never seen by the adapter. The oracle
  (exact support anywhere in the pool) is a post hoc diagnostic.
* Reference row (not part of any contrast): **R1_default**, the package configuration at the M3
  per-system threshold (0.05 oscillator, 0.1 otherwise) and α = 0.05; this is the standard-scorer
  `coef`.

## 5. Identity check (R2 ≡ ridge in original coordinates)

Every R2 candidate fit (9 × K per case, ≈ 3.7 × 10⁵ fits in total) is compared with an
independent STLSQ in original coordinates (`q08b_ridge.orig_coords_reference`): ridge
min ‖y − Θ_S c‖² + α‖c‖² by augmented least squares (`numpy.linalg.lstsq`), per-column
thresholds τ/‖θ_j‖₂ (the normalized threshold transformed to original units), same convergence
rule, unbiased LS refit. Recorded per case: number of fits with differing supports (and their
threshold margin), max relative coefficient difference max_i ‖Δc_i‖_∞/‖c_ref,i‖_∞ over fits with
equal supports, max |D Δc| in normalized units. Also per case: the helper with the R1 penalty vs
`sindy.STLSQ` at each per-λ R1 selection (bitwise), the helper with R2 at α = 0 vs A0 (bitwise,
3 thresholds), and every headline variant refitted through `sindy.SINDy` (duck-typed optimizer
for R2) must reproduce the direct coefficients.
**Pass criterion (H5)**: support mismatches in ≤ 0.1 % of R2 fits, each with threshold margin
< 1e-6 (i.e. a round-off tie), and max relative coefficient difference ≤ 1e-6; bitwise checks
exactly 0. A failure is investigated as a bug before any conclusion (§9).

## 6. Hypotheses (stated before running)

* **H1 (coordinates)**: under joint tuning, R2 − R1 in exact recovery is small (|P1| < 3 pp),
  because both arms can choose a negligible λ; any difference is concentrated at high noise.
  Two-sided test.
* **H2 (ridge value)**: tuned ridge in either coordinate system does not beat α = 0 by more than
  a few pp in exact recovery (P4, P5 ≤ ~3 pp); R1 mostly selects λ ≤ 1e-4.
* **H3 (scale sensitivity)**: R1 is invariant to input feature scaling at fixed λ (X does not
  depend on it), R2 is not (its effective penalties α/‖θ_j‖₂² move with the scaling); R2's
  selected λ therefore varies more with `state_scale_base` than R1's.
* **H4 (forecast)**: forecast error differences between R1 and R2 track support differences.
* **H5 (identity)**: §5 criterion holds.

## 7. Metrics and statistical analysis (fixed now)

* **Per dataset × headline arm** (A0, R1, R2 selected; R1_default): exact support recovery
  (score-v1), support F1, false positives/negatives, n active, coefficient relative error,
  test derivative NRMSE (clean test states, ≤ 1000 strided points), and the forecast from the
  forecast-test ICs over the test window (LSODA rtol = atol = 1e-8, max 1e5 steps).
* **Forecast score** (primary forecast metric, lower is better, failure-aware):
  (1 − f)·log10(clip(e, 1e-8, 10)) + f·1, with e = `forecast_nrmse_h0.1` over the finite
  forecasts and f the fraction of non-finite forecasts; 1 if every forecast failed or the
  selection failed.
* **Aggregation** (as M4): per-system means first, then the equal-weight mean over 7 systems.
* **Bootstrap unit: (system, seed)** — the 36 datasets of a cluster share initial conditions;
  56 clusters, 8 per system. 95 % percentile CIs from a stratified cluster bootstrap (seeds
  resampled within system, 10 000 replicates, RNG seed 20261228); paired differences use the same
  resampled clusters.
* **Primary contrasts** (family of 5; two-sided sign-flip permutation p-values on per-cluster
  paired mean differences with the stratified equal-weight statistic, 20 000 draws;
  Holm–Bonferroni at 0.05):

  | id | metric | contrast |
  |---|---|---|
  | P1 | exact recovery | R2 − R1 |
  | P2 | support F1 | R2 − R1 |
  | P3 | forecast score | R2 − R1 (negative favours R2) |
  | P4 | exact recovery | R2 − A0 |
  | P5 | exact recovery | R1 − A0 |

* Exploratory (CIs, no significance claims): breakdowns by system, noise, sample size and
  scaling; per-λ curves (τ tuned at fixed λ); selected-λ distributions overall and by scaling;
  oracle pool coverage; R1_default; secondary metrics; identity and pipeline summaries.

## 8. Decision and recommendation rule (fixed now; the user decides)

* **Recommend R2** (ridge in original coordinates) as the preferred ridge semantics with
  `normalize_columns=True` only if P1 > 0 and Holm-significant, **and** the lower 95 % CI bound of
  P2 > −0.02, **and** P3 is not significantly positive (Holm).
* **Recommend R1** (keep) if P1 < 0 and Holm-significant, the upper CI bound of P2 < +0.02, and
  P3 is not significantly negative.
* Otherwise: **no change of ridge coordinates is supported**; R1 (= upstream) stays.
* Independently, report whether tuned ridge beats α = 0 under normalization: "ridge helps in
  coordinates X" iff the corresponding P4 (R2) / P5 (R1) is positive and Holm-significant. If
  neither, the evidence favours documenting α = 0 (or tuning α) with normalization rather than
  either ridge form; any default change is a separate class-3 decision.
* Whatever the outcome, no default changes in this study, D-0017 stands, and the compat layer
  keeps upstream semantics. If R2 were adopted later it would be an opt-in option (e.g. a
  `ridge_units` parameter) with its own decision record.

## 9. Exclusions, stopping, deviations, cost

* No exclusions; failed cases count as no recovery and forecast score 1 for every arm (paired).
* The frozen protocol is run once on a committed clean tree; an interrupted run is resumed with
  `./h resume`; nothing is rerun because of its results. If a bug is found after the run, the run
  is kept and documented and a corrected `m5-q08b-v2` is frozen and run; both are reported.
* Drafts: `experiments/m5-q08b-draft-v0.yaml` (not frozen, seed 97 only, 84 cases: 7 systems ×
  noise {0, 0.01} × 3 sizes × scaling {1, 10}), runs kept under `results/runs/*m5-q08b-draft-v0*`
  and never evidence. One draft run was made before this freeze
  (`R20261227-165113-m5-q08b-draft-v0-q08b_study-eaa7`); it was inspected for mechanics only
  (identity counters: 15 552 R2 fits, 0 support mismatches, max relative difference 3.7e-9;
  R1 helper vs package and α = 0 checks exactly 0; pipeline check exactly 0; no variant errors;
  timings, artifact sizes). No recovery, F1 or forecast numbers of the draft were computed or
  looked at; the analysis script was executed on it only to check that it runs (output
  discarded). No design change resulted.
* **Cost estimate** (from the draft): 0.8–26 s per case on one core (largest: 3-D systems at
  n_steps × 4), mean 4.8 s → ≈ 2016 × 5 s ≈ 2.8 CPU-hours ≈ 11–20 min wall at 16 concurrent
  single-thread jobs (the harness budget caps concurrency at 16; the dispatch allows ≤ 24).
  Disk: ≈ 0.8 MB of `.npz` per case (≈ 1.7 GB, gitignored, sha256 recorded in
  `results/reports/m5_q08b_artifact_sha256.txt`); committed case/result JSONs ≈ 70 KB per case
  (≈ 140 MB, comparable to M4's run).
