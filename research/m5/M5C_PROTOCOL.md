# M5c variants — preregistration

Status: **preregistered and frozen before any result-producing run of `m5c-variants-v1`.**
Protocol: `experiments/m5c-variants-v1.yaml` (`frozen: true`). Adapters: `candidate`
(`sindy-bench/adapters/sindy_candidate.py`, ODE `run_case` with the M5c optimizer and library
specs) and `reference` (`sindy-bench/adapters/pysindy_ref.py`, `run_variant_ref`, PySINDy 2.1.0
in `sindy-ref`). Shared term-addressed specs: `sindy-bench/sindy_bench/variants.py`. New system:
`hopf_mu` (`sindy_bench/systems.py`, additive; generator version unchanged). Report tool:
`sindy-bench/tools/m5c_report.py`. Dispatch: `M5_DISPATCH.md` §4; plan §6.4 (labels), §8.3,
§8.4.

## 1. Questions

1. Does the native equality-constrained SR3 (OPT-17) reproduce PySINDy's `ConstrainedSR3`
   equality path when asked for the same output (the sparse iterate w), in both constraint
   orders (UTL-11)?
2. Does the native default output (KKT projection on the selected support,
   `project_output=True`) satisfy the constraints where PySINDy's returned `coef_` does not
   (OP-B-12a), and how does it change accuracy?
3. Do weighted SR3 regularizers (OPT-13, l0/l1/l2) match PySINDy on matched problems?
4. Does STLSQ `sparse_ind` (OPT-10) match PySINDy (with and without ridge; with unbiasing,
   where PySINDy is known to raise)?
5. Do ensembles (ENS-01..03: bagging with and without replacement, library ensemble, median and
   mean aggregators) produce the same distribution of models as `EnsembleOptimizer`? Seeds
   cannot be matched (PySINDy draws from the global `np.random`; the package from its own
   `default_rng(seed)`), so the comparison is distributional.
6. Does the parameterized library (LIB-17, `sindy.parameterized`) give the same terms, names
   and fitted model as `ParameterizedLibrary` (SINDy-CP on a Hopf family)?

## 2. Systems and data (generator `gen-v1` conventions; evaluator holds truth and test targets)

| system | equation | sampling | members |
|---|---|---|---|
| lorenz | Lorenz-63 (10, 28, 8/3) | dt 0.002, 5000 samples (registry defaults) | 1 train (3 for `ens_bag_multi`) |
| hopf_mu | x' = μx − y − x r², y' = x + μy − y r² | dt 0.01, 1000 samples | 3 train, μ = −0.25, 0.25, 0.5 (member k: μ_{k mod 3}) |

ICs from `_ic_rng(seed, split, k)`; train, validation and test from disjoint streams; the test
split is divided into disjoint derivative-query and forecast sets (as M4). Noise: additive
Gaussian, std = noise × per-channel std of the clean training states, 0 and 1 %; the parameter
μ of `hopf_mu` is passed noise-free as a constant control column. Seeds 29, 37, 41.
Truth in canonical exponents over (x, y[, z | μ]) as registered.

## 3. Methods (identical on both sides unless stated)

Common: float64; FiniteDifference order 2 on the time axis; `Polynomial(2)` (10 terms) for
lorenz; for hopf_mu `parameterized(Polynomial(3), Polynomial(1), 2, 1)` /
`ParameterizedLibrary(feature_library=PolynomialLibrary(3), parameter_library=
PolynomialLibrary(1), num_features=2, num_parameters=1)` (20 terms); forecasts LSODA
rtol = atol = 1e-10 with the matched cubic control interpolant; shared mode only.
Constraints, weights and sparse columns are written by canonical term and built from each
side's own term list (`variants.py`), never by assumed column positions.

| preset | optimizer (package / PySINDy) |
|---|---|
| csr3_raw | ConstrainedSR3, l0, λ = 0.005 (threshold √(2λν) = 0.1), ν = 1, tol 1e-5, max_iter 200, constraints ξ_x^{x'} + ξ_y^{x'} = 0 and ξ_{xz}^{y'} + ξ_{xy}^{z'} = 0 in **target** order; package `project_output=False` |
| csr3_raw_feature | as csr3_raw, constraints in **feature** order |
| csr3_projected | as csr3_raw; package default `project_output=True` (PySINDy unchanged) |
| csr3_pin_raw | as csr3_raw with constraints ξ_{xz}^{y'} + ξ_{xy}^{z'} = 0 and ξ_1^{z'} = 0.05 (a coefficient pinned below the l0 threshold) |
| csr3_pin_projected | as csr3_pin_raw, package `project_output=True` |
| wsr3_l0 / l1 / l2 | SR3 weighted_l0 / l1 / l2, λ = 0.005 / 0.05 / 0.01, weights = total degree of the term (bias 0, linear 1, quadratic 2), ν = 1, max_iter 200; PySINDy `reg_weight_lam = λ·Wᵀ` |
| sparse_a0 | STLSQ threshold 0.1, α = 0, unbias False, `sparse_ind` = terms of degree ≥ 2 |
| sparse_ridge | as sparse_a0, α = 0.05 |
| sparse_ridge_unbias | as sparse_ridge, unbias True |
| ens_bag | Ensemble / EnsembleOptimizer of STLSQ(0.1, α 0.05), bagging, 100 models, with replacement, n_subset default (N), median |
| ens_bag_norep_mean | as ens_bag without replacement (n_subset default int(0.6 N)), mean aggregator |
| ens_lib | library ensemble, drop 1 column, no bagging, 100 models, median |
| ens_bag_multi | as ens_bag on 3 training trajectories (package: stratified within trajectories; PySINDy: pooled rows) |
| param_lib | hopf_mu only: STLSQ threshold 0.05, α 0.05, unbias True |

Package ensemble seed 20261228 (fixed); PySINDy: `np.random.seed(20261228)` before each fit (the
two streams are unrelated). Timing: fit wall time, 1 warm-up + 3 repeats, median, one thread
per job, ≤ 8 concurrent jobs, adapters run one after the other. Memory: tracemalloc peak of
one extra untimed fit and worker peak RSS (RSS includes the interpreter and imports, so it is
not an algorithm comparison). Design: lorenz 15 presets × 2 noise × 3 seeds = 90; hopf_mu
1 × 2 × 3 = 6: **96 cases** per adapter.

Disclosure: λ values, thresholds, weights and constraints were fixed after the development
smoke runs `R20261227-180524-…-candidate-9582` / `R20261227-180619-…-reference-1841` and
`R20261227-181013-…-candidate-7bd3` / `R20261227-181110-…-reference-2546` (protocol
`m5c-variants-draft-v0`, seed 11; the measured seeds 29, 37, 41 are disjoint from it). The second smoke pair added
the two pinned presets after the first showed that the Lorenz constraints involve only large
coefficients, where PySINDy's iterate happens to satisfy them. No criterion below was changed
after seeing smoke results except adding those presets; no parameter was tuned for parity.

## 4. Change labels (MASTER_PLAN §6.4), stated before running

| presets | class | what differs |
|---|---|---|
| param_lib | 1 | implementation only: the same tensor-product term set built from `Tensor` and `Subset` |
| ens_bag, ens_bag_norep_mean, ens_lib | 1 | implementation; random streams differ, so only distributions are comparable |
| csr3_raw, csr3_raw_feature, csr3_pin_raw | 2 | same objective and iterate; relaxed step from the SVD of Θ and a KKT solve on an orthonormal constraint basis (eigh of the Schur complement) instead of explicit `inv` of H and C H⁻¹Cᵀ |
| wsr3_* | 2 | relaxed step from the SVD of Θ instead of a Cholesky factor of ΘᵀΘ + I/ν |
| sparse_* | 2 | per-column ridge as least squares on an augmented design through the D-0016 gated solve, instead of sklearn `LinearRegression` on an augmented design |
| csr3_projected, csr3_pin_projected | 3 | output definition: KKT projection of the relaxed step on the selected support (constraints hold), versus the sparse iterate |
| ens_bag_multi | 3 | resampling rule: rows drawn within each trajectory in proportion to its length, versus pooled rows |

## 5. Criteria (stated before running; evaluated by `m5c_report.py`)

* **C1 (class 1/2 deterministic parity)** for param_lib, csr3_raw, csr3_raw_feature,
  csr3_pin_raw, wsr3_*, sparse_*: identical support and relative Frobenius coefficient
  difference ≤ 1e-6; a support difference is accepted only if each differing coefficient is
  within 1 % of its (effective) threshold, and then the common-support coefficients must agree
  to 1e-6 × max(1, max |Ξ|). Every difference is listed with its margin.
* **C2 (ensembles, class 1)**: for ens_bag, ens_bag_norep_mean, ens_lib, per case
  max over (term, output) of |inclusion_cand − inclusion_ref| ≤ 0.25 (binomial standard error
  ≤ 0.05 per side with 100 models; 0.25 ≈ 3.5 σ of the difference), and for every entry active
  in ≥ 50 % of the models on both sides, |median_cand − median_ref| / SE ≤ 4 with
  SE² = Σ_sides (1.2533 σ_side)² / M_side. Reported, not gated: two-sample KS statistics and
  rejections at α = 0.001, support and coefficient difference of the aggregated models.
  ens_bag_multi is evaluated the same way but is informative (class 3).
* **C3 (constraints)**: for csr3_projected and csr3_pin_projected the package's returned
  coefficients satisfy max |C·vec(Ξ) − d| ≤ 1e-10 × max(1, max |Ξ|) in every case; the same
  residual is reported for PySINDy's `coef_` (expected ≈ 0.05 on the pinned presets,
  OP-B-12a). Package order invariance: csr3_raw_feature bitwise equal to csr3_raw.
* **C4 (reference failures)**: PySINDy `STLSQ(sparse_ind, unbias=True)` is expected to raise
  `IndexError` once a term is removed (OP-B-5); such cases are recorded as reference failures,
  not as candidate failures, and are not retried.
* Accuracy (exact recovery, support F1, coefficient error, derivative nRMSE, forecast nRMSE at
  0.25 of the horizon, VPT) and cost (fit time, allocation peak, RSS) are descriptive: medians
  over seeds per cell, both sides. With 3 seeds no significance test is claimed.

Any failed criterion is reported with a minimal reproducer and classified (candidate bug,
reference bug, convention mismatch, numerical ambiguity, unresolved) before any fix; a fix
gets a regression test and the affected cells are rerun under a new protocol id.
Outputs: `results/reports/m5c_variants.md` and `.json`; the run artifacts (`output.npz`) stay
local (git-ignored), with their sha256 in `results/reports/m5c_artifact_sha256.txt`.

## Addendum A (written after the v1 runs, before any v2 run)

**v1 outcome.** `R20261227-181546-m5c-variants-v1-candidate-9727`: 95/96 completed, 1 failed
(lorenz seed 37, csr3_projected, 0 % noise: `FloatingPointError`, Schur-complement eigenvalues
3.28e-10 and 0.0347). `R20261227-181842-m5c-variants-v1-reference-7fab`: 94/96 completed, 2 failed
(sparse_ridge_unbias seed 37, both noise levels: `IndexError`, the expected OP-B-5 failure,
C4). Both v1 runs are kept and reported.

**Classification (before the fix).** Candidate bug. With orthonormal constraint rows the
Schur complement S = A(H⁻¹⊗I)Aᵀ has eigenvalues in [1/(s_max² + 1/ν), ν]; here the bound is
3.24e-10, so the computed 3.28e-10 is correct and S is no worse conditioned than the SR3 step
itself. The fixed guard λmin > 1e-8·λmax was inconsistent with that bound (Lorenz quadratic
features give ν·s_max² ≈ 3e9). Minimal reproducer: the case's `fit.npz`; regression test
`test_wide_curvature_range_is_not_reported_singular` (fails on 38889cd7, passes on the fix).

**Fix.** λmin(S) is certified against floor/2, floor = 1/(s_max² + 1/ν) (commit "M5c fix:
certify the constraint Schur complement …"). It changes only when an error is raised, so
every case that passed the v1 guard has unchanged arithmetic.

**Rerun.** `experiments/m5c-variants-v2.yaml` is v1 with a new id: same cases, methods and
criteria (§5 unchanged), both adapters. Added checks, stated now: (A1) the 95 candidate cases
completed in v1 give bitwise identical coefficients (and coef_list) in v2; (A2) the reference
is deterministic: its v2 coefficients (and coef_list, seeded global RNG) equal v1's bitwise
for all cases completed in both. The report is generated from the v2 pair; v1 results are
listed alongside.

## Addendum B (erratum, written after the v2 runs)

Addendum A misreports the v1 reference outcome. `R20261227-181842-m5c-variants-v1-reference-7fab`
completed 90/96. Its 6 failures are all sparse_ridge_unbias cases (seeds 29, 37 and 41 at both
noise levels), each the expected OP-B-5 `IndexError` under C4. Addendum A gave 94/96 with 2
failures. The v2 reference run has the same 6 failures. The error affects only the description;
no criterion, case or method changes. A2 therefore covers the 90 cases completed in both reference
runs. Results: A1 95/95 and A2 90/90 bitwise identical. Addendum A is left as written.
