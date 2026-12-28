# Replay reconciliation, M4 -> M5 (PDE compatibility, then the M5c variants)

Test accounting for the M5 PDE compatibility work, 2026-12-27. Machine-readable records:
`replay_reconciliation_m5.jsonl` (one object per test: every outcome change, every remaining
`failure` and `pending implementation`, every link change). Link validation:
`test_link_validation_m5.jsonl` and `link_validation_m5.py` (the manual verdicts and the
precision/recall computation).

The document has two stages. Sections 1-6 are the M5-PDE stage (M4 -> M5 PDE compat). Sections
7-12 are stage M5c (M5-PDE -> the M5c variant wrappers and the M5c flip). After stage M5c no
upstream test is pending implementation; section 8 has the final accounting.

## Runs

- M4 baseline: `results/replay/20261227-131315` (the latest M4 replay).
- M5: `results/replay/20261227-180708`. Re-run on the same tree: `results/replay/20261227-180737`,
  identical test by test in replay outcome and raw outcome.
- `20261227-180459` and `20261227-180542` are development iterations on the same candidate and
  links, kept as required. They have the same outcomes as 180708 test by test. 180459 lacks the
  `pde-spectral-scale` control, and both predate three `diagnoses.py` labels.
- Command: `~/anaconda3/envs/sindy-dev/bin/python sindy-bench/replay/run_replay.py`. The test
  processes run in `~/anaconda3/envs/sindy-replay`. There is no PySINDy in either environment.
  The upstream tree hash is unchanged before and after every suite (provenance in `summary.json`).

What changed between the M4 and M5 runs:
- Candidate: `sindy.compat.pysindy` gains thin PDE wrappers over the native M5b API (fdbe12a4):
  - `PDELibrary`, `WeakPDELibrary` and `SpectralDerivative`;
  - periodic `FiniteDifference`;
  - differentiation along any array axis;
  - SINDy fit, predict and score on PySINDy fields (*spatial, time, coord);
  - the DAT-10 pooled pointwise mode.
  Native numerics are unchanged.
- Bridge: `PDELibrary`, `WeakPDELibrary` and `SpectralDerivative` resolve to compat instead of
  placeholders.
- Classification: M5 is milestone-aware per capability. The M5b capabilities in `M5_MERGED`
  count as implemented. The M5c variants in `M5_NOT_MERGED` (OPT-10, OPT-13, OPT-17,
  ENS-01..03, LIB-17, UTL-11, PR-29) stay pending, and each flips by moving its ID between the
  two sets.
- Links: there are 17 M5 link corrections (section 4), applied in `test_link_validation_m5.jsonl`
  and in `test_link_overrides.jsonl`. The inventory was regenerated with the existing command:
  `tests.jsonl`, `capabilities.jsonl`, `ACCOUNTING.md` and `reference.lock.json` changed, and
  `FEATURE_MATRIX.md` did not.

## Accounting: all 671 upstream tests by outcome

| outcome | M4 (131315) | M5 (180708) | change |
|---|---:|---:|---:|
| unchanged pass | 213 | 250 | +37 |
| adapted pass | 0 | 0 | 0 |
| failure | 10 | 12 | +2 |
| intentional exclusion | 289 | 289 | 0 |
| pending implementation | 120 | 81 | -39 |
| missing environment | 17 | 17 | 0 |
| upstream failure | 22 | 22 | 0 |
| collection error | 0 | 0 | 0 |
| total | 671 | 671 | |

Transitions:
- 37 tests went from pending implementation to unchanged pass.
- 2 tests went from pending implementation to failure.
- No other outcome changed, and nothing regressed from pass to non-pass.

Raw changes: 31 failed -> passed, 5 error -> passed, 6 failed -> error, 3 error -> failed. The
6 failed -> error are the `sindypi_library` fixture tests (`test_feature_library.py` with
`[sindypi_library]` / `LazyFixture4` parameters). They stay `intentional exclusion` (IMP-04
benchmark-adapter-only): the fixture now raises the compat IMP-04 NotImplementedError at
construction instead of failing later at a PDE-01 placeholder. The 3 error -> failed are the two
new failures (`test_generalized_library_pde`, `test_generalized_library_weak_pde`) and the pending
`test_parameterized_library`, which now stops at the compat ParameterizedLibrary refusal (LIB-17, still pending).
No raw pass became a non-pass.

Adapted assertions are never counted as passes. The compat behaviour that differs from
upstream is tested separately in `tests/sindy/test_compat_pde.py`.

## The three pending M4 tests

| test | M4 | M5 | evidence |
|---|---|---|---|
| `test_differentiation.py::test_centered_difference_noaxis_vs_axis` | pending (raw error: DAT-09) | unchanged pass | genuine: FD(axis=-2) on (8, 8, 1000, 2) equals per-slice FD to 1e-10 for dt and t; bitwise equal in the compat tests |
| `test_differentiation.py::test_nd_differentiation[FiniteDifference-kwargs1]` | pending (raw failed; axis=-2 on 3-D taken as time axis 0) | unchanged pass | genuine (weak): derivative of the constant slice is 0 |
| `test_differentiation.py::test_nd_differentiation[SmoothedFiniteDifference-kwargs2]` | pending (raw failed; same) | unchanged pass | genuine (weak): same, with the savgol(2, 1) smoother along axis -2 |

## Per-test reconciliation counts

| set | n | result |
|---|---:|---|
| outcome changed M4 -> M5 | 39 | 37 pass (25 genuine, 8 genuine (weak), 2 genuine (self-consistency), 2 genuine (smoke)); 2 defect open |
| remaining failures in M5 PDE scope | 2 | 2 defect open: composite field libraries (both also in the row above) |
| remaining pending in M5 PDE scope | 1 | `test_parameterized_library`: pending on LIB-17 (M5c) |
| remaining failures outside PDE scope (carried over from M4) | 10 | 8 deliberate convention, 2 upstream internals (labels in `diagnoses.py`) |
| remaining pending outside PDE scope | 80 | all M5c: OPT-17 48, OPT-13 11, ENS-01 7, LIB-17 4, OPT-13+OPT-17 4, OPT-10 4, UTL-11 2 |
| spurious passes among the changes | 0 | no changed pass touches a placeholder, stub or compat NotImplementedError |

The pass evidence labels are those of the M4 review:
- "genuine (weak)" passes for the right reason but asserts little.
- "self-consistency" compares two paths of the candidate with each other, not with a reference.
- "smoke" has no assertion.

## 1. Outcome changes (39)

| # | test | M4 | M5 (180708 / 180737) (raw) | evidence | justification |
|---|---|---|---|---|---|
| 1 | `test_differentiation.py::test_centered_difference_hot` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine (self-consistency) | FD(order 1/2, d=1..5) and SpectralDerivative(d=1..5): scalar dt vs the equivalent uniform t array agree to 1e-8; no reference values (spectral on non-periodic linear data is only compared with itself) |
| 2 | `test_differentiation.py::test_centered_difference_hot_axis` | pending implementation (error) | unchanged pass / unchanged pass (passed) | genuine (self-consistency) | same as test_centered_difference_hot along axis=-2 of (8, 8, 1000, 2) |
| 3 | `test_differentiation.py::test_centered_difference_noaxis_vs_axis` | pending implementation (error) | unchanged pass / unchanged pass (passed) | genuine | one of the three pending M4 tests: FD(axis=-2, d=1..5) on (8, 8, 1000, 2) equals FD on each (1000, 2) slice to 1e-10, for scalar dt and t array (checked bitwise equal in tests/sindy/test_compat_pde.py) |
| 4 | `test_differentiation.py::test_centered_difference_xy_yx` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | FD along spatial axes 0 and 1 commute (u_xy == u_yx) for order 2 and 1 on a (100, 50, 2) field |
| 5 | `test_differentiation.py::test_methods_store_smoothed_x_[method3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine (weak) | SpectralDerivative sets smoothed_x_ with x's shape; asserts only the attribute |
| 6 | `test_differentiation.py::test_nd_differentiation[FiniteDifference-kwargs1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine (weak) | one of the three pending M4 tests: FD(axis=-2) on (2, 3, 2) with t=arange(3); the constant slice x[1, :, 1] has derivative 0 (asserts that slice only) |
| 7 | `test_differentiation.py::test_nd_differentiation[SmoothedFiniteDifference-kwargs2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine (weak) | one of the three pending M4 tests: SmoothedFD(axis=-2, savgol window 2, polyorder 1) on (2, 3, 2); constant slice has derivative 0 (asserts that slice only) |
| 8 | `test_differentiation.py::test_nd_differentiation[SpectralDerivative-kwargs3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine (weak) | SpectralDerivative(axis=-2) on (2, 3, 2); constant slice has derivative 0 |
| 9 | `test_differentiation.py::test_spectral_derivative_1d` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | spectral derivative of 2 sin t matches 2 cos t to atol 1e-12 (max error 4e-13); periodic FD endpoints agree to rtol 1e-4. Detected by the pde-spectral-scale control |
| 10 | `test_differentiation.py::test_spectral_derivative_2d` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | same on (1000, 2) [2 sin t, 2 cos 2t]. Detected by the pde-spectral-scale control |
| 11 | `test_feature_library.py::test_1D_pdes` | pending implementation (error) | unchanged pass / unchanged pass (passed) | genuine (weak) | PDELibrary(Poly2, order 4, bias) on a random (100, 100, 1) field: STLSQ(threshold=0) returns some nonzero coefficient; no value checked |
| 12 | `test_feature_library.py::test_1D_weak_pdes` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine (weak) | WeakPDELibrary(order 4, H_xt=2 -> 5-point windows, p=4) on a random (10, 10, 1) field: some nonzero coefficient |
| 13 | `test_feature_library.py::test_change_in_data_shape[ode_library]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | transform of a narrower x raises ValueError (width check) |
| 14 | `test_feature_library.py::test_change_in_data_shape[pde_library]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | transform of a narrower x raises ValueError (width check before the layout check) |
| 15 | `test_feature_library.py::test_fit_transform[LazyFixture3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine (weak) | ode_library fit_transform on Lorenz, then check_is_fitted |
| 16 | `test_feature_library.py::test_form_pde_library` | pending implementation (passed) | unchanged pass / unchanged pass (passed) | genuine (smoke) | PDELibrary(function_library=Poly3) constructs. At M4 this was a raw pass that touched the placeholder (counted pending) |
| 17 | `test_feature_library.py::test_generalized_library_pde` | pending implementation (error) | failure / failure (failed) | (b) compat gap that needs a native capability (composite field libraries) | native has no composite field library: sindy.pde.fit_fields takes one PDE library (strong or weak) or one pointwise library; GeneralizedLibrary[Poly, Fourier, PDELibrary] on a field needs a native capability (concatenating pointwi |
| 18 | `test_feature_library.py::test_generalized_library_weak_pde` | pending implementation (error) | failure / failure (failed) | (b) compat gap that needs a native capability (composite field libraries) | same as test_generalized_library_pde for two weak libraries (the weak path would also need shared windows across the parts) |
| 19 | `test_feature_library.py::test_get_feature_names[ode_library]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | NotFittedError before fit; names are str lists for default and given input features |
| 20 | `test_feature_library.py::test_not_fitted[ode_library]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | transform before fit raises (sklearn) NotFittedError |
| 21 | `test_feature_library.py::test_not_fitted[pde_library]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | transform before fit raises NotFittedError |
| 22 | `test_feature_library.py::test_output_shape[ode_library-9]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | fit_transform on Lorenz gives (T, 9) (Poly2 of 3 inputs, no bias); size > 0 |
| 23 | `test_feature_library.py::test_pde_library_bad_parameters[params0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from upstream's own check (checked message by message: 'Spatial grid and the derivative order must be defined at the same time' for params 0,1,2,4,5; 'The derivative order must be >0' for params3) |
| 24 | `test_feature_library.py::test_pde_library_bad_parameters[params1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from upstream's own check (checked message by message: 'Spatial grid and the derivative order must be defined at the same time' for params 0,1,2,4,5; 'The derivative order must be >0' for params3) |
| 25 | `test_feature_library.py::test_pde_library_bad_parameters[params2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from upstream's own check (checked message by message: 'Spatial grid and the derivative order must be defined at the same time' for params 0,1,2,4,5; 'The derivative order must be >0' for params3) |
| 26 | `test_feature_library.py::test_pde_library_bad_parameters[params3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from upstream's own check (checked message by message: 'Spatial grid and the derivative order must be defined at the same time' for params 0,1,2,4,5; 'The derivative order must be >0' for params3) |
| 27 | `test_feature_library.py::test_pde_library_bad_parameters[params4]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from upstream's own check (checked message by message: 'Spatial grid and the derivative order must be defined at the same time' for params 0,1,2,4,5; 'The derivative order must be >0' for params3) |
| 28 | `test_feature_library.py::test_pde_library_bad_parameters[params5]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from upstream's own check (checked message by message: 'Spatial grid and the derivative order must be defined at the same time' for params 0,1,2,4,5; 'The derivative order must be >0' for params3) |
| 29 | `test_feature_library.py::test_weak_pde_library_bad_parameters[params0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from the intended upstream check (p < 0; message checked) |
| 30 | `test_feature_library.py::test_weak_pde_library_bad_parameters[params1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from the intended upstream check (H_xt <= 0; message checked) |
| 31 | `test_feature_library.py::test_weak_pde_library_bad_parameters[params2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from the intended upstream check (2 H_xt >= L; message checked) |
| 32 | `test_feature_library.py::test_weak_pde_library_bad_parameters[params3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from the intended upstream check (K <= 0; message checked) |
| 33 | `test_feature_library.py::test_weak_pde_library_bad_parameters[params4]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from the intended upstream check (no grid; message checked) |
| 34 | `test_feature_library.py::test_weak_pde_library_bad_parameters[params5]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from the intended upstream check (H_xt <= 0 (2-D grid); message checked) |
| 35 | `test_feature_library.py::test_weak_pde_library_bad_parameters[params6]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from the intended upstream check (H_xt <= 0 (3-D grid); message checked) |
| 36 | `test_feature_library.py::test_weak_pde_library_bad_parameters[params7]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine | raises ValueError from the intended upstream check (2 H_xt >= L (3-D grid); message checked) |
| 37 | `test_pysindy.py::test_data_shapes` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | genuine (smoke) | SINDy().fit(ones, t=1) for ndim 1..5 runs; no assertion. >= 3-D arrays are (*space, t, coord) fields fitted pointwise |
| 38 | `test_pysindy.py::test_diffusion_pde` | pending implementation (error) | unchanged pass / unchanged pass (passed) | genuine | u_t = u u_xx recovered with PDELibrary and WeakPDELibrary(K=100): |coef(x0x0_11) - 1| < 0.1 and all other coefficients exactly 0 (native default window for H_xt=None) |
| 39 | `test_pysindy.py::test_score_pde` | pending implementation (error) | unchanged pass / unchanged pass (passed) | genuine (weak) | score <= 1 for the strong model (with and without x_dot) and the weak model; the weak score is the pointwise field R^2 (documented difference) |

Code locations of each fix are in the jsonl `what_changed` field.

## 2. Remaining failures (12)

| test | scope | classification | status |
|---|---|---|---|
| `test_differentiation.py::test_derivative_output_shape[data_derivative_1d-derivative_kws8]` | outside | (c) SavitzkyGolay refuses windows with fewer than order + 1 points | carried over from M4 |
| `test_differentiation.py::test_derivative_output_shape[data_derivative_2d-derivative_kws9]` | outside | (c) SavitzkyGolay refuses windows with fewer than order + 1 points | carried over from M4 |
| `test_feature_library.py::test_generalized_library_pde` | M5 PDE | (b) compat gap that needs a native capability (composite field libraries) | defect open |
| `test_feature_library.py::test_generalized_library_weak_pde` | M5 PDE | (b) compat gap that needs a native capability (composite field libraries) | defect open |
| `test_feature_library.py::test_polynomial_combinations[False-False-False-expected1]` | outside | (d) PolynomialLibrary._combinations (private static) used by the test | carried over from M4 |
| `test_feature_library.py::test_polynomial_combinations[True-True-True-expected0]` | outside | (d) PolynomialLibrary._combinations (private static) used by the test | carried over from M4 |
| `test_optimizers/test_optimizers.py::test_fit_warn[optimizer0]` | outside | (c) max_iter = 0 assigned after construction is rejected | carried over from M4 |
| `test_optimizers/test_optimizers.py::test_fit_warn[optimizer1]` | outside | (c) max_iter = 0 assigned after construction is rejected | carried over from M4 |
| `test_pysindy.py::test_bad_t[data_1d]` | outside | (c) a Python list of sample times is accepted (deliberate, DAT-03) | carried over from M4 |
| `test_pysindy.py::test_bad_t[data_lorenz]` | outside | (c) a Python list of sample times is accepted (deliberate, DAT-03) | carried over from M4 |
| `test_sindyc.py::test_bad_t[data_lorenz_c_1d]` | outside | (c) a Python list of sample times is accepted (deliberate, DAT-03) | carried over from M4 |
| `test_sindyc.py::test_bad_t[data_lorenz_c_2d]` | outside | (c) a Python list of sample times is accepted (deliberate, DAT-03) | carried over from M4 |

The two PDE-scope failures share one cause:
- `GeneralizedLibrary([poly, fourier, PDELibrary(...)])` and `GeneralizedLibrary([weak1, weak2])`
  on a field need a composite field library.
- `sindy.pde.fit_fields` evaluates exactly one PDE library (strong or weak) or one pointwise
  library.
- Concatenating pointwise and derivative terms on one grid, or two weak libraries on shared
  windows, is native behaviour that does not exist, and a compat-side implementation would be
  new numerics.
- So compat raises `NotImplementedError` naming PDE-01. That is an implemented capability, so
  the replay counts both tests as `failure`, not as pending.
- Status: defect open. Fixing it needs a native capability, not a compat change.

The carried-over failures are unchanged from M4. At M5 their causes were confirmed and labelled:
- `test_bad_t[*]`: the failing assertion is `model.fit(x, list(t))`, with and without `u`. A list
  of sample times is accepted on purpose (DAT-03), and `t='1'`, `t=-1` and a short `t` all raise.
- `test_fit_warn[optimizer0/1]`: `max_iter = 0` assigned after construction raises ValueError, a
  documented compat convention.
- `test_derivative_output_shape[*kws8/9]`: SavitzkyGolay refuses windows with fewer than
  order + 1 points (M4 CI-6).
- `test_polynomial_combinations[*]`: the test uses the private upstream helper `_combinations`.

## 3. Remaining pending implementation (81)

All 81 depend on M5c capabilities that are not merged:
- OPT-17: 48
- OPT-13: 11
- ENS-01: 7
- LIB-17: 5
- OPT-13 + OPT-17: 4
- OPT-10: 4
- UTL-11: 2

Only `test_feature_library.py::test_parameterized_library` is in PDE scope. It wraps PDELibrary and
WeakPDELibrary in a ParameterizedLibrary (LIB-17) and passes controls `u` with fields. After LIB-17
lands it will still fail, because the native field path refuses controls (docs/pde.md). It should
then be reclassified as a failure with that cause, or the native capability should be added.

None of the 81 has a non-NotImplemented failure hidden under its pending status that touches the
PDE path. The `needs_review` list in REPLAY.md has 11 entries, all `intentional exclusion` rows
outside PDE scope. M4 had 13. The two that dropped out are
`test_nd_differentiation[FiniteDifference-kwargs1]` and `[SmoothedFiniteDifference-kwargs2]`,
which now pass. No entry was added.

## 4. Test -> capability links for the M5 PDE capabilities

Scope: the M5 PDE capabilities are DAT-09, DAT-10, DIF-08, DIF-10, PDE-01..04, PDE-06..09, PDE-11,
PDE-M1, PDE-M2 and PDE-M4. The sample has 68 tests:
- every non-notebook test whose effective replay link, or whose inventory link, names one of them;
- every test that a source scan of the v2.1.0 test bodies flags: PDE classes, `spatial_grid`,
  `spatiotemporal_grid`, `periodic`, `axis=`, and the PDE fixtures.

Each test body was read, and the M5 PDE capabilities it actually exercises were recorded with
line ranges (`m5_truth` and `reason` in `test_link_validation_m5.jsonl`). 40 of the 68 exercise an
M5 PDE capability. The other 28 are scan hits with no PDE content, for example `axis=` in
`np.concatenate`, and are confirmed unlinked. The 12 notebook tests are left out: their outcomes
are upstream failure or missing environment, so their links do not affect the replay.

Precision and recall of the M4-run links (`results/replay/20261227-131315`) on this sample:

| link source | links | correct | wrong | missing | precision | recall |
|---|---:|---:|---:|---:|---:|---:|
| heuristic | 29 | 17 | 12 | 3 | 0.59 | 0.85 |
| validated | 34 | 34 | 0 | 10 | 1.00 | 0.77 |
| all effective links | 63 | 51 | 12 | 13 | 0.81 | 0.80 |

After the corrections, the M5 run's links give 64 links, 64 correct, 0 wrong and 0 missing on the
same sample. That 1.00 holds by construction, because the same verdicts produced the corrections;
it is not an independent measurement.

Per capability (correct / wrong / missing): DAT-09 7/0/7, DAT-10 1/0/0, DIF-08 2/0/0,
DIF-10 6/0/0, PDE-01 19/0/0, PDE-02 3/5/0, PDE-03 0/5/0, PDE-07 0/0/1, PDE-08 13/0/0,
PDE-09 0/2/0, PDE-11 0/0/5.

Error patterns:
- PDE-02 (include_bias / include_interaction) and PDE-03 (multiindices) are matched by symbol
  overlap on every `test_pde_library_bad_parameters` case, where no such argument is passed
  (10 wrong).
- PDE-09 appears on `test_weak_pde_library_bad_parameters` cases without the PDE-09 options
  (2 wrong).
- PDE-11 (the weak target −∫u ∂_t φ) is never linked, although every weak fit through SINDy
  regresses on it (5 missing).
- DAT-09 (the (*spatial, time, coord) layout) is missing wherever fields are fitted through SINDy,
  and on `test_nd_differentiation[SpectralDerivative]` (7 missing).
- PDE-07 (grid-shaped prediction) is missing on `test_score_pde`, whose score predicts on fields.
- Non-M5 false positives fixed along the way:
  - IMP-04 on the PDELibrary bad-parameter cases (no `temporal_grid` or `implicit_terms`);
  - IMP-05 and PDE-10 on the weak cases;
  - UTL-01 on the 3-D weak cases.

  These excluded rows would have turned any future failure of those tests into
  `intentional exclusion`.

Link corrections (17 tests with a changed capability set; 5 more differ only in order):

| test | added | removed |
|---|---|---|
| `test_differentiation.py::test_nd_differentiation[SpectralDerivative-kwargs3]` | DAT-09 | - |
| `test_feature_library.py::test_1D_pdes` | DAT-09 | - |
| `test_feature_library.py::test_1D_weak_pdes` | DAT-09, PDE-11 | - |
| `test_feature_library.py::test_generalized_library_weak_pde` | DAT-09, PDE-11 | - |
| `test_feature_library.py::test_parameterized_library` | DAT-09, PDE-11 | - |
| `test_feature_library.py::test_pde_library_bad_parameters[params0]` | - | IMP-04, PDE-02, PDE-03 |
| `test_feature_library.py::test_pde_library_bad_parameters[params1]` | - | IMP-04, PDE-02, PDE-03 |
| `test_feature_library.py::test_pde_library_bad_parameters[params2]` | - | IMP-04, PDE-02, PDE-03 |
| `test_feature_library.py::test_pde_library_bad_parameters[params4]` | - | IMP-04, PDE-02, PDE-03 |
| `test_feature_library.py::test_pde_library_bad_parameters[params5]` | - | IMP-04, PDE-02, PDE-03 |
| `test_feature_library.py::test_weak_pde_library_bad_parameters[params0]` | - | IMP-05, PDE-09, PDE-10 |
| `test_feature_library.py::test_weak_pde_library_bad_parameters[params4]` | - | IMP-05, PDE-09, PDE-10 |
| `test_feature_library.py::test_weak_pde_library_bad_parameters[params6]` | - | UTL-01 |
| `test_feature_library.py::test_weak_pde_library_bad_parameters[params7]` | - | UTL-01 |
| `test_pysindy.py::test_data_shapes` | DAT-09 | - |
| `test_pysindy.py::test_diffusion_pde` | DAT-09, PDE-11 | - |
| `test_pysindy.py::test_score_pde` | PDE-07, PDE-11 | - |

Applying them:
- `test_link_overrides.jsonl` has 11 new exact-match lines. 6 lines replaced the earlier override
  for the same id; their add/remove lists and earlier reason are merged into the new line, because
  `inventory._override_for` applies one override per id and the first exact match wins.
- `test_link_validation_m5.jsonl` has 40 records (17 `corrected-M5`, 23 `confirmed-M5`). The
  replay reads it after the M3 and M4 validation files.
- Inventory regenerated (`python research/upstream/inventory.py --upstream
  /home/mars/sindy_upstream/pysindy --ref v2.1.0 --out research/upstream/`):
  - `tests.jsonl`: 17 records;
  - `capabilities.jsonl`: test counts per capability;
  - `ACCOUNTING.md`: replay strategy counts (adapted assertion 30 -> 27, module shim 331 -> 335,
    reference-only 203 -> 202), the override count and the unlinked rows (PDE-07 is now linked);
  - `reference.lock.json`: hashes.

  `FEATURE_MATRIX.md` is unchanged.

## 5. Negative controls (M5 run 180708)

Each break is applied to a temporary copy of `src/sindy`, and the whole replay is rerun.

| break | where | unchanged pass 250 -> | detected | tests that stop passing |
|---|---|---:|---|---|
| coef-scale | model coefficients ×1.01 | 249 | yes | 1 |
| fd-scale | time-axis finite differences ×1.01 (also compat FD along any array axis) | 237 | yes | 13 |
| stlsq-threshold-x2 | STLSQ threshold doubled | 249 | yes | 1 |
| pde-spectral-scale (new) | spectral spatial derivative ×1.01 (`pde.derivative_along`) | 248 | yes | `test_spectral_derivative_1d`, `test_spectral_derivative_2d` |
| pde-dx-scale (new) | finite-difference spatial derivative on non-periodic axes ×1.01 | 250 | **no** | none |

`pde-dx-scale` is a blind spot of the upstream suite as replayed:
- The PDE-library tests assert only a nonzero coefficient, `score <= 1`, a feature count, or a
  coefficient within 0.1 of 1 (`test_diffusion_pde`), which a 1 % derivative scale does not
  violate.
- Spatial FD along an array axis in the differentiation tests uses the time-axis kernel, which
  `fd-scale` covers.
- The break is kept, as the README requires. The native M5b tests (`tests/sindy/test_m5b_*.py`)
  and `tests/sindy/test_compat_pde.py`, which compares compat with native bitwise, are where this
  path is checked.

## 6. Compat differences

The compat module docstring (`src/sindy/compat/pysindy.py`) lists the documented differences.
These are the M5 additions:
- Axis handling: never rewritten, and `is_uniform` is ignored.
- Periodic FD: needs uniform t and an even order; it has no effect with `drop_endpoints`.
- Spectral: periodic and uniform; non-uniform t raises, there is no complex input, and the result
  is float64.
- Periodic and spectral time differentiation in SINDy are refused (DIF-08, DIF-10).
- Fields are differentiated along time only (DAT-09).
- Field models have no controls, `sample_weight`, `simulate` or saving.
- Grids must be rectilinear.
- PDELibrary `differentiation_method` and `diff_kwargs` are limited (PDE-04);
  `implicit_terms` is refused (IMP-04, IMP-05).
- No PDE library inside composite libraries (PDE-01), and no weak ODE (PDE-08).
- Feature names follow upstream in `get_feature_names` and the native spelling in equations.
- Weak windows:
  - seed drawn from the global RNG;
  - `H_xt` mapped to points;
  - the native default window when `H_xt=None`;
  - no wrapping;
  - `p` raised as upstream, with p >= 1;
  - trapezoid quadrature;
  - conservative u^a u_x;
  - grid times used for the target.
- Weak `predict` and `score` are pointwise strong-form, not weak rows.
- DAT-10 `predict` keeps the input layout.

## Stage M5c: variant compat wrappers and the M5c flip

Second stage of the M5 reconciliation, 2026-12-27, after the M5c variants merged into `work/m5`
(74a147c7). The stage-M5c records are appended to `replay_reconciliation_m5.jsonl` with
`"stage": "M5c"`; the earlier records are kept unchanged and carry `"stage": "M5-PDE"`. Link
validation: `test_link_validation_m5c.jsonl` and `link_validation_m5c.py`.

### 7. Runs and what changed

- Baseline: `results/replay/20261227-182240` (the M5-PDE replay reproduced on the merged tree;
  same outcomes as 180708).
- M5c: `results/replay/20261227-185534` (primary, five negative controls, diagnostic). Re-run
  `results/replay/20261227-185550` (no controls): identical test by test in replay and raw outcome.
- `20261227-184749` (with controls) and `20261227-184823` are earlier M5c runs on the same
  candidate, kept as required. They differ from the official run in one link only:
  `test_remove_and_decrement` was first linked to UTL-05 alone; the final link keeps OPT-10 as
  primary (review M1 m-1) and adds UTL-05. Outcomes and control counts are identical.
- `20261227-184725` is an aborted attempt (empty directory, not tracked by git): the
  `stlsq-threshold-x2` break pattern no longer matched `optimizers.py` after the M5c rewrite of
  the STLSQ threshold line, and the runner stops before running anything. The pattern was
  updated to the new line (same single-problem threshold test).
- Candidate: `sindy.compat.pysindy` gains thin wrappers over the native M5c API:
  `ConstrainedSR3`, weighted `SR3` / `ConstrainedSR3`, `STLSQ(sparse_ind)`,
  `EnsembleOptimizer`, `ParameterizedLibrary` and `reorder_constraints` (compat docstring,
  section 12). Native numerics are unchanged. Two behaviour fixes come with it: an optimizer's
  `predict` before `fit` raises NotFittedError, and SINDy / DiscreteSINDy refuse an
  unsupported `WrappedOptimizer` (they used to fit the native default STLSQ silently).
- Bridge: `ConstrainedSR3`, `EnsembleOptimizer`, `ParameterizedLibrary` and
  `reorder_constraints` resolve to compat instead of placeholders.
- Classification: OPT-10, OPT-13, OPT-17, ENS-01..03, LIB-17 and UTL-11 moved from
  `M5_NOT_MERGED` to `M5_MERGED` in `run_replay.py`. PR-29 (plan-only, no upstream test) stays
  in `M5_NOT_MERGED`.
- Links: 41 M5c link corrections (section 10), in `test_link_validation_m5c.jsonl` (read after
  the m3/m4/m5 files) and `test_link_overrides.jsonl` (36 new lines, 5 replaced). Inventory
  regenerated with the existing command: `tests.jsonl`, `capabilities.jsonl`, `ACCOUNTING.md`
  and `reference.lock.json` changed; `FEATURE_MATRIX.md` did not.

### 8. Accounting: all 671 upstream tests by outcome

| outcome | M4 (131315) | M5-PDE (182240) | M5c (185534) | M5-PDE -> M5c |
|---|---:|---:|---:|---:|
| unchanged pass | 213 | 250 | 323 | +73 |
| adapted pass | 0 | 0 | 0 | +0 |
| failure | 10 | 12 | 14 | +2 |
| intentional exclusion | 289 | 289 | 295 | +6 |
| pending implementation | 120 | 81 | 0 | -81 |
| missing environment | 17 | 17 | 17 | +0 |
| upstream failure | 22 | 22 | 22 | +0 |
| collection error | 0 | 0 | 0 | +0 |
| total | 671 | 671 | 671 | |

Transitions M5-PDE -> M5c:
- 70: pending implementation -> unchanged pass
- 9: pending implementation -> intentional exclusion
- 5: intentional exclusion -> unchanged pass
- 2: pending implementation -> failure
- 2: unchanged pass -> intentional exclusion

No raw outcome changed without an outcome change. No pending implementation remains. The
two pass -> exclusion transitions are a removed spurious pass (section 9.1, rows marked
*defect fixed*), not a regression of a mapped capability.

### 9. Per-test reconciliation (stage M5c)

| set | n | result |
|---|---:|---|
| outcome changed M5-PDE -> M5c | 88 | 75 fixed; 9 intentional exclusion; 2 defect fixed (spurious pass removed); 1 defect open; 1 deliberate convention (passes: 54 genuine, 17 genuine (smoke), 4 genuine (weak)) |
| remaining failures in M5c scope | 2 | `test_parameterized_library`: defect open; `test_fit_warn[optimizer2]`: deliberate convention |
| remaining failures outside M5c scope | 12 | 8 deliberate convention, 2 upstream internals (carried over from M4), 2 composite field libraries (defect open, M5-PDE) |
| remaining pending | 0 | |
| link corrected, outcome unchanged | 4 | `test_constrained_sr3_penalty_term[l1-lam0-20]` (missing environment), `test_constrained_sr3_penalty_term[l2-lam2-76]` (missing environment), `test_constrained_sr3_penalty_term[weighted_l1-lam1-14.5]` (missing environment), `test_constrained_sr3_penalty_term[weighted_l2-lam3-42.5]` (missing environment) |
| spurious passes among the changes | 0 | no changed pass touches a placeholder, stub or compat NotImplementedError |

Pass evidence labels as in section 1. Every ValueError / NotImplementedError pass was checked
to come from the intended check (message by message).

`needs_review` in REPLAY.md: 11 entries at M5-PDE, 10 at M5c. `test_not_fitted[optimizer0]` and
`[optimizer4]` left it (they pass now); `test_sr3_enable_trimming[ConstrainedSR3]` joined it
(an intentional exclusion on OPT-14 that fails with AttributeError, because compat has no
`enable_trimming`, exactly as `test_sr3_enable_trimming[SR3]`).

#### 9.1 Outcome changes

| # | test | M5-PDE (raw) | M5c 185534 / 185550 (raw) | status | evidence | justification |
|---|---|---|---|---|---|---|
| 1 | `test_feature_library.py::test_parameterized_library` | pending implementation (failed) | failure / failure (failed) | defect open |  | ParameterizedLibrary over PDELibrary / WeakPDELibrary on fields with u needs a composite field library (PDE-01 with LIB-17) and controls with fields, neither native (docs/pde.md); same gap as test_generalized_library_pde |
| 2 | `test_feature_library.py::test_parameterized_library_bad_parameters[params0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError at construction (num_parameters=0; upstream's message for 0, a None check for the libraries) |
| 3 | `test_feature_library.py::test_parameterized_library_bad_parameters[params1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError at construction (num_features=0; upstream's message for 0, a None check for the libraries) |
| 4 | `test_feature_library.py::test_parameterized_library_bad_parameters[params2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError at construction (feature_library=None; upstream's message for 0, a None check for the libraries) |
| 5 | `test_feature_library.py::test_parameterized_library_bad_parameters[params3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError at construction (parameter_library=None; upstream's message for 0, a None check for the libraries) |
| 6 | `test_optimizers/test_optimizers.py::test_bad_ensemble_params[params0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended upstream check (no ensembling: 'use another optimizer'; message checked) |
| 7 | `test_optimizers/test_optimizers.py::test_bad_ensemble_params[params1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended upstream check (n_models=0; message checked) |
| 8 | `test_optimizers/test_optimizers.py::test_bad_ensemble_params[params2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended upstream check (n_subset=0; message checked) |
| 9 | `test_optimizers/test_optimizers.py::test_bad_ensemble_params[params3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended upstream check (n_candidates_to_drop=0; message checked) |
| 10 | `test_optimizers/test_optimizers.py::test_constrained_inequality_constraints[params1]` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | inequality constraints need cvxpy (OPT-18, benchmark-adapter-only); the weighted regularizer (OPT-13) is available |
| 11 | `test_optimizers/test_optimizers.py::test_constrained_inequality_constraints[params3]` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | inequality constraints need cvxpy (OPT-18, benchmark-adapter-only); the weighted regularizer (OPT-13) is available |
| 12 | `test_optimizers/test_optimizers.py::test_constrained_sr3_prox_functions[L0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | ConstrainedSR3(regularizer) fits 1-D data without constraints; asserts check_is_fitted only |
| 13 | `test_optimizers/test_optimizers.py::test_constrained_sr3_prox_functions[l1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | ConstrainedSR3(regularizer) fits 1-D data without constraints; asserts check_is_fitted only |
| 14 | `test_optimizers/test_optimizers.py::test_constrained_sr3_quadratic_library[params0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | fit without constraints, then identity equality constraints Ξ[:p] = 0: the first p coefficients are allclose to 0 (the sparse iterate w, as upstream) |
| 15 | `test_optimizers/test_optimizers.py::test_constrained_sr3_quadratic_library[params1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | fit without constraints, then identity equality constraints Ξ[:p] = 0: the first p coefficients are allclose to 0 (the sparse iterate w, as upstream) |
| 16 | `test_optimizers/test_optimizers.py::test_constrained_sr3_quadratic_library[params2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | fit without constraints, then identity equality constraints Ξ[:p] = 0: the first p coefficients are allclose to 0 (the sparse iterate w, as upstream) |
| 17 | `test_optimizers/test_optimizers.py::test_constrained_sr3_quadratic_library[params3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | fit without constraints, then identity equality constraints Ξ[:p] = 0: the first p coefficients are allclose to 0 (the sparse iterate w, as upstream) |
| 18 | `test_optimizers/test_optimizers.py::test_constrained_sr3_quadratic_library[params4]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | fit without constraints, then identity equality constraints Ξ[:p] = 0: the first p coefficients are allclose to 0 (the sparse iterate w, as upstream) |
| 19 | `test_optimizers/test_optimizers.py::test_constrained_sr3_quadratic_library[params5]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | fit without constraints, then identity equality constraints Ξ[:p] = 0: the first p coefficients are allclose to 0 (the sparse iterate w, as upstream) |
| 20 | `test_optimizers/test_optimizers.py::test_constrained_sr3_quadratic_library[params6]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | fit without constraints, then identity equality constraints Ξ[:p] = 0: the first p coefficients are allclose to 0 (the sparse iterate w, as upstream) |
| 21 | `test_optimizers/test_optimizers.py::test_constrained_sr3_quadratic_library[params7]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | fit without constraints, then identity equality constraints Ξ[:p] = 0: the first p coefficients are allclose to 0 (the sparse iterate w, as upstream) |
| 22 | `test_optimizers/test_optimizers.py::test_ensemble_optimizer[optimizer_params0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (weak) | EnsembleOptimizer(STLSQ(), library_ensemble, n_models=2).fit(x, x): coef_ shape (3, 3) and len(coef_list) == 2 |
| 23 | `test_optimizers/test_optimizers.py::test_ensemble_optimizer[optimizer_params1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (weak) | EnsembleOptimizer(STLSQ(), bagging with n_subset=2, n_models=2).fit(x, x): coef_ shape (3, 3) and len(coef_list) == 2 |
| 24 | `test_optimizers/test_optimizers.py::test_ensemble_optimizer[optimizer_params2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (weak) | EnsembleOptimizer(STLSQ(), both, n_models=2).fit(x, x): coef_ shape (3, 3) and len(coef_list) == 2 |
| 25 | `test_optimizers/test_optimizers.py::test_feature_format_constraints[-1-ConstrainedSR3 max_iter]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | two coefficients forced to -1 in 'feature' order, atol 1e-7 |
| 26 | `test_optimizers/test_optimizers.py::test_feature_format_constraints[0-ConstrainedSR3 max_iter]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | two coefficients forced to 0 in 'feature' order, atol 1e-7 |
| 27 | `test_optimizers/test_optimizers.py::test_feature_format_constraints[3-ConstrainedSR3 max_iter]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | two coefficients forced to 3 in 'feature' order, atol 1e-7 |
| 28 | `test_optimizers/test_optimizers.py::test_fit[ConstrainedSR3]` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | intentional exclusion as test_fit[SR3]: the wrapper around a pysindy optimizer is OPT-27/OPT-29 (not native); OPT-17 itself is available |
| 29 | `test_optimizers/test_optimizers.py::test_fit_warn[optimizer2]` | pending implementation (failed) | failure / failure (failed) | deliberate convention |  | ConstrainedSR3(max_iter=1) with max_iter = 0 assigned after construction raises ValueError at fit; upstream only warns. Same deliberate convention as test_fit_warn[optimizer0/1] (STLSQ, SR3; OPT-02 / OP-B-7, compat docstring) |
| 30 | `test_optimizers/test_optimizers.py::test_general_bad_parameters[params0-ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (reg_weight_lam=-1: 'reg_weight_lam cannot contain negative entries') |
| 31 | `test_optimizers/test_optimizers.py::test_general_bad_parameters[params1-ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (max_iter=0: native 'max_iter must be a positive integer') |
| 32 | `test_optimizers/test_optimizers.py::test_illegal_unbias[ConstrainedSR3-opt_args1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ConstrainedSR3(unbias=True, constraint_lhs=[1], constraint_rhs=[1]) raises upstream's 'Constraints are incompatible with an unbiasing step' |
| 33 | `test_optimizers/test_optimizers.py::test_illegal_unbias[ConstrainedSR3-opt_args2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ConstrainedSR3(unbias=True, trimming_fraction=0.1) raises upstream's trimming/unbias ValueError |
| 34 | `test_optimizers/test_optimizers.py::test_illegal_unbias[SR3-opt_args0]` | intentional exclusion (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | SR3(unbias=True, trimming_fraction=0.1) raises upstream's trimming/unbias ValueError before the OPT-14 refusal; was an intentional exclusion |
| 35 | `test_optimizers/test_optimizers.py::test_initial_guess_sr3[ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (weak) | max_iter=1 fits with and without a random initial_guess give different coef_ (asserts any difference) |
| 36 | `test_optimizers/test_optimizers.py::test_not_fitted[optimizer0]` | intentional exclusion (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | STLSQ().predict before fit raises NotFittedError (was AttributeError on coef_; INT-05 is deferred, so the M5 outcome was an intentional exclusion) |
| 37 | `test_optimizers/test_optimizers.py::test_not_fitted[optimizer4]` | intentional exclusion (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | SR3().predict before fit raises NotFittedError (was AttributeError on coef_; INT-05 is deferred, so the M5 outcome was an intentional exclusion) |
| 38 | `test_optimizers/test_optimizers.py::test_optimizers_verbose[ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | verbose=True warns that per-iteration printing is not provided (OPT-11, documented); check_is_fitted only |
| 39 | `test_optimizers/test_optimizers.py::test_optimizers_verbose_cvxpy[ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | verbose_cvxpy=True is accepted and unused (documented); check_is_fitted only |
| 40 | `test_optimizers/test_optimizers.py::test_prox_functions[L0-ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | same, check_is_fitted only |
| 41 | `test_optimizers/test_optimizers.py::test_prox_functions[l1-ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | same, check_is_fitted only |
| 42 | `test_optimizers/test_optimizers.py::test_remove_and_decrement` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | imports the private helper stlsq._remove_and_decrement, which the bridge provides only as a placeholder (UTL-05 unexported internals, omit-with-reason); the sparse_ind capability itself (OPT-10) is mapped and passes test_sparse_subset_* |
| 43 | `test_optimizers/test_optimizers.py::test_sample_weight_optimizers[ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | fit with zero weights on every other row; check_is_fitted only |
| 44 | `test_optimizers/test_optimizers.py::test_sindypi_bad_parameters[params5]` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | SINDyPI (IMP-02, not provided); the weighted regularizer belongs to the SINDyPI parameter check, not to SR3 |
| 45 | `test_optimizers/test_optimizers.py::test_sparse_subset_multitarget` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | coef_ / optvar_non_sparse_ values on eye(4): zero and shrunk entries, unpenalized columns exactly 1. Detected by the stlsq-threshold-x2 control |
| 46 | `test_optimizers/test_optimizers.py::test_sparse_subset_off_diagonal` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | unpenalized column shrinks less than the penalized one, bounds checked |
| 47 | `test_optimizers/test_optimizers.py::test_sparse_subset_unbias` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | unbias=True: optvar_non_sparse_ = 0 and coef_ = 1 to 2e-16 |
| 48 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[NotImplementedError-ConstrainedSR3-params6]` | pending implementation (passed) | unchanged pass / unchanged pass (passed) | fixed | genuine | NotImplementedError from the intended check (regularizer='l3': upstream's 'Please use a valid thresholder'; message checked) |
| 49 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-ConstrainedSR3-params15]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (weighted_l0 with reg_weight_lam=None: 'requires the reg_weight_lam parameter to be a 2d array'; message checked) |
| 50 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-ConstrainedSR3-params16]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (weighted_l1, same; message checked) |
| 51 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-ConstrainedSR3-params17]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (weighted_l2, same; message checked) |
| 52 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-ConstrainedSR3-params18]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (reg_weight_lam=-ones((5, 5)): 'cannot contain negative entries'; message checked) |
| 53 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-ConstrainedSR3-params19]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (initial_guess zeros(3): native 'initial_guess must have shape (P, D)' at fit; message checked) |
| 54 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-ConstrainedSR3-params20]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (constraint_order='None': 'must be either feature or target'; message checked) |
| 55 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-ConstrainedSR3-params8]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (inequality + l0: 'requires a convex regularizer'; message checked) |
| 56 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-ConstrainedSR3-params9]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (inequality without constraints: 'requires constraint_lhs and constraint_rhs'; message checked) |
| 57 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-SR3-params10]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | SR3(weighted_l0, reg_weight_lam=None) raises upstream's 2d-array ValueError (was NotImplementedError OPT-13) |
| 58 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-SR3-params11]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | SR3(weighted_l1, reg_weight_lam=None) raises upstream's 2d-array ValueError (was NotImplementedError OPT-13) |
| 59 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-SR3-params12]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | SR3(weighted_l2, reg_weight_lam=None) raises upstream's 2d-array ValueError (was NotImplementedError OPT-13) |
| 60 | `test_optimizers/test_optimizers.py::test_specific_bad_parameters[ValueError-SR3-params13]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | SR3(reg_weight_lam=-ones((5, 5))) raises 'cannot contain negative entries' (was NotImplementedError OPT-13) |
| 61 | `test_optimizers/test_optimizers.py::test_sr3_bad_parameters[params0-ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (relax_coeff_nu=0; message checked) |
| 62 | `test_optimizers/test_optimizers.py::test_sr3_bad_parameters[params1-ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (tol=0; message checked) |
| 63 | `test_optimizers/test_optimizers.py::test_sr3_bad_parameters[params2-ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (trimming_fraction=-1; message checked) |
| 64 | `test_optimizers/test_optimizers.py::test_sr3_bad_parameters[params2-SR3]` | intentional exclusion (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | SR3(trimming_fraction=-1) now raises upstream's ValueError ('trimming fraction must be between 0 and 1') before the OPT-14 refusal; was an intentional exclusion (compat raised NotImplementedError for any trimming) |
| 65 | `test_optimizers/test_optimizers.py::test_sr3_bad_parameters[params3-ConstrainedSR3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | ValueError from the intended check (trimming_fraction=2; message checked) |
| 66 | `test_optimizers/test_optimizers.py::test_sr3_bad_parameters[params3-SR3]` | intentional exclusion (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | SR3(trimming_fraction=2) now raises upstream's ValueError ('trimming fraction must be between 0 and 1') before the OPT-14 refusal; was an intentional exclusion (compat raised NotImplementedError for any trimming) |
| 67 | `test_optimizers/test_optimizers.py::test_sr3_disable_trimming[ConstrainedSR3]` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | ConstrainedSR3(trimming_fraction=0.5): trimming is OPT-14 (benchmark-adapter-only), as for SR3 |
| 68 | `test_optimizers/test_optimizers.py::test_sr3_enable_trimming[ConstrainedSR3]` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | enable_trimming() is not provided (AttributeError, as test_sr3_enable_trimming[SR3] since M3): OPT-14 trimming (benchmark-adapter-only). Flagged needs_review by the runner because the error is not a NotImplementedError |
| 69 | `test_optimizers/test_optimizers.py::test_sr3_quadratic_library[params2]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | weighted SR3 in SINDy on a CustomLibrary; check_is_fitted only |
| 70 | `test_optimizers/test_optimizers.py::test_sr3_quadratic_library[params3]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | weighted SR3 in SINDy on a CustomLibrary; check_is_fitted only |
| 71 | `test_optimizers/test_optimizers.py::test_sr3_quadratic_library[params6]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | weighted SR3 in SINDy on a CustomLibrary; check_is_fitted only |
| 72 | `test_optimizers/test_optimizers.py::test_sr3_quadratic_library[params7]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | weighted SR3 in SINDy on a CustomLibrary; check_is_fitted only |
| 73 | `test_optimizers/test_optimizers.py::test_sr3_trimming[ConstrainedSR3]` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | ConstrainedSR3(trimming_fraction=0.15): trimming is OPT-14 (benchmark-adapter-only), as for SR3 |
| 74 | `test_optimizers/test_optimizers.py::test_supports_multiple_targets[ConstrainedSR3-True]` | pending implementation (failed) | intentional exclusion / intentional exclusion (failed) | intentional exclusion |  | supports_multiple_targets is a bridge placeholder (UTL-12, omit-with-reason); ConstrainedSR3() constructs |
| 75 | `test_optimizers/test_optimizers.py::test_target_format_constraints[-1-ConstrainedSR3 max_iter]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | two coefficients forced to -1 in 'target' order (upstream's default; passed explicitly to the native solver), atol 1e-7 |
| 76 | `test_optimizers/test_optimizers.py::test_target_format_constraints[0-ConstrainedSR3 max_iter]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | two coefficients forced to 0 in 'target' order (upstream's default; passed explicitly to the native solver), atol 1e-7 |
| 77 | `test_optimizers/test_optimizers.py::test_target_format_constraints[3-ConstrainedSR3 max_iter]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | two coefficients forced to 3 in 'target' order (upstream's default; passed explicitly to the native solver), atol 1e-7 |
| 78 | `test_optimizers/test_optimizers.py::test_weighted_prox_functions[data_derivative_1d-weighted_l0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | ConstrainedSR3 with a weighted regularizer and ones weights; check_is_fitted only |
| 79 | `test_optimizers/test_optimizers.py::test_weighted_prox_functions[data_derivative_1d-weighted_l1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | ConstrainedSR3 with a weighted regularizer and ones weights; check_is_fitted only |
| 80 | `test_optimizers/test_optimizers.py::test_weighted_prox_functions[data_derivative_2d-weighted_l0]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | ConstrainedSR3 with a weighted regularizer and ones weights; check_is_fitted only |
| 81 | `test_optimizers/test_optimizers.py::test_weighted_prox_functions[data_derivative_2d-weighted_l1]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | ConstrainedSR3 with a weighted regularizer and ones weights; check_is_fitted only |
| 82 | `test_pysindy.py::test_linear_constraints` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | two equality constraints in the default 'target' order: coefficients equal 1/1 and 1/3 (assert_allclose). Detected by the coef-scale control |
| 83 | `test_pysindy.py::test_predict[optimizer2-data_1d]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | SINDy(ConstrainedSR3()).predict has x's shape |
| 84 | `test_pysindy.py::test_predict[optimizer2-data_lorenz]` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine (smoke) | SINDy(ConstrainedSR3()).predict has x's shape |
| 85 | `test_pysindy.py::test_predict[optimizer4-data_1d]` | unchanged pass (passed) | intentional exclusion / intentional exclusion (failed) | defect fixed (spurious pass removed) |  | defect fixed: WrappedOptimizer(ElasticNet) has no native optimizer, and SINDy used to pass None to the native SINDy, which then fitted its default STLSQ silently. The M3-M5 'unchanged pass' was spurious (ElasticNet was never fitted); now NotImplementedError OPT-29 and an intentional exclusion (OPT-29 not provided) |
| 86 | `test_pysindy.py::test_predict[optimizer4-data_lorenz]` | unchanged pass (passed) | intentional exclusion / intentional exclusion (failed) | defect fixed (spurious pass removed) |  | defect fixed: WrappedOptimizer(ElasticNet) has no native optimizer, and SINDy used to pass None to the native SINDy, which then fitted its default STLSQ silently. The M3-M5 'unchanged pass' was spurious (ElasticNet was never fitted); now NotImplementedError OPT-29 and an intentional exclusion (OPT-29 not provided) |
| 87 | `utils/test_utils.py::test_reorder_constraints_1D` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | string arrays in target and feature order convert both ways exactly (assert_array_equal) |
| 88 | `utils/test_utils.py::test_reorder_constraints_2D` | pending implementation (failed) | unchanged pass / unchanged pass (passed) | fixed | genuine | string arrays in target and feature order convert both ways exactly (assert_array_equal) |

#### 9.2 Remaining failures (14)

| test | scope | classification | status |
|---|---|---|---|
| `test_differentiation.py::test_derivative_output_shape[data_derivative_1d-derivative_kws8]` | outside | (c) SavitzkyGolay refuses windows with fewer than order + 1 points | carried over from M5 |
| `test_differentiation.py::test_derivative_output_shape[data_derivative_2d-derivative_kws9]` | outside | (c) SavitzkyGolay refuses windows with fewer than order + 1 points | carried over from M5 |
| `test_feature_library.py::test_generalized_library_pde` | outside | (b) PDELibrary / WeakPDELibrary inside a GeneralizedLibrary (composite field libraries) | carried over from M5 |
| `test_feature_library.py::test_generalized_library_weak_pde` | outside | (b) PDELibrary / WeakPDELibrary inside a GeneralizedLibrary (composite field libraries) | carried over from M5 |
| `test_feature_library.py::test_parameterized_library` | M5c | (b) compat gap that needs a native capability (composite field libraries, controls with fields) | defect open |
| `test_feature_library.py::test_polynomial_combinations[False-False-False-expected1]` | outside | (d) PolynomialLibrary._combinations (private static) used by the test | carried over from M5 |
| `test_feature_library.py::test_polynomial_combinations[True-True-True-expected0]` | outside | (d) PolynomialLibrary._combinations (private static) used by the test | carried over from M5 |
| `test_optimizers/test_optimizers.py::test_fit_warn[optimizer0]` | outside | (c) max_iter = 0 assigned after construction is rejected | carried over from M5 |
| `test_optimizers/test_optimizers.py::test_fit_warn[optimizer1]` | outside | (c) max_iter = 0 assigned after construction is rejected | carried over from M5 |
| `test_optimizers/test_optimizers.py::test_fit_warn[optimizer2]` | M5c | (c) max_iter = 0 assigned after construction is rejected | deliberate convention |
| `test_pysindy.py::test_bad_t[data_1d]` | outside | (c) a Python list of sample times is accepted (deliberate, DAT-03) | carried over from M5 |
| `test_pysindy.py::test_bad_t[data_lorenz]` | outside | (c) a Python list of sample times is accepted (deliberate, DAT-03) | carried over from M5 |
| `test_sindyc.py::test_bad_t[data_lorenz_c_1d]` | outside | (c) a Python list of sample times is accepted (deliberate, DAT-03) | carried over from M5 |
| `test_sindyc.py::test_bad_t[data_lorenz_c_2d]` | outside | (c) a Python list of sample times is accepted (deliberate, DAT-03) | carried over from M5 |

### 10. Test -> capability links for the M5c capabilities

Scope: OPT-10, OPT-13, OPT-17, ENS-01, ENS-02, ENS-03, LIB-17 and UTL-11. The sample is 87
non-notebook tests: every test whose effective (M5-PDE run 182240) or inventory link names one of
these capabilities, plus the source-scan hits (`ConstrainedSR3`, `EnsembleOptimizer`,
`ParameterizedLibrary`, `sparse_ind`, `weighted_*`, `reorder_constraints`, `coef_list`). 80 of
them exercise an M5c capability. Each verdict was made by reading the v2.1.0 test body (lines
cited in `link_validation_m5c.py`). Notebook tests stay out of the sample, as in section 4.

Effective links of the M5-PDE run (182240), counted over M5c capability links only:

| link source | links | correct | wrong | missing | precision | recall |
|---|---:|---:|---:|---:|---:|---:|
| heuristic | 58 | 52 | 6 | 13 | 0.90 | 0.80 |
| validated | 31 | 30 | 1 | 0 | 0.97 | 1.00 |
| all effective links | 89 | 82 | 7 | 13 | 0.92 | 0.86 |

| capability | correct | wrong | missing |
|---|---:|---:|---:|
| OPT-10 | 4 | 0 | 0 |
| OPT-13 | 14 | 1 | 10 |
| OPT-17 | 50 | 6 | 0 |
| ENS-01 | 7 | 0 | 0 |
| ENS-02 | 0 | 0 | 3 |
| LIB-17 | 5 | 0 | 0 |
| UTL-11 | 2 | 0 | 0 |

The errors:
- OPT-17 wrong (6): the four `test_constrained_sr3_penalty_term` cases (cvxpy internals of the
  inequality path) and `test_specific_bad_parameters[ValueError-ConstrainedSR3-params8/9]`
  (inequality-path validation only).
- OPT-13 wrong (1): `test_sindypi_bad_parameters[params5]` is a SINDyPI parameter check.
- OPT-13 missing (10): ConstrainedSR3 with weighted regularizers or array `reg_weight_lam`
  (`test_weighted_prox_functions` x4, `test_specific_bad_parameters[...ConstrainedSR3-params15..18]`,
  the two weighted `test_constrained_sr3_penalty_term` cases).
- ENS-02 missing (3): the library-ensemble cases of `test_ensemble_optimizer` and
  `test_bad_ensemble_params[params3]`.

Non-M5c wrong links found on the way and removed by the same correction: OPT-18 on 25
ConstrainedSR3 tests that never take the inequality path, UTL-01 on 10 tests that use no
AxesArray. Missing non-M5c links added: OPT-14 (trimming, 6 tests; the trimming tests are now
excluded as their SR3 counterparts), OPT-04 (2), OPT-06 (2), OPT-11 (2), UTL-09 (2), UTL-05 (1)
and OPT-02 (1). `test_remove_and_decrement` keeps OPT-10 as its primary (the sparse_ind index
helper, review M1 m-1) and gains UTL-05: the test imports that private helper, which the bridge
provides only as a placeholder, so the test stays an intentional exclusion.

41 tests were corrected (`corrected-M5c`) and 44 confirmed (`confirmed-M5c`); 21 of the
confirmed records only reorder the ids (primary capability first), which is why 62 tests show a
link change between runs 182240 and 185534. After the correction the M5c run scores 1.00
precision and 1.00 recall on this sample, by construction (the same verdicts produced the
corrections). The M5-PDE sample of section 4 still scores 1.00 / 1.00 on run 185534: no PDE
link was disturbed.

### 11. Negative controls (M5c run 185534)

| break | unchanged pass (primary 323) | detected | detecting tests |
|---|---:|---|---|
| `coef-scale` | 321 | yes | `test_linear_constraints` (ConstrainedSR3, new), `test_simulate_discrete_time` |
| `fd-scale` | 310 | yes | 13 finite-difference tests (as at M5-PDE) |
| `stlsq-threshold-x2` | 321 | yes | `test_sparse_subset_multitarget` (sparse_ind, new), `test_unbias` |
| `pde-spectral-scale` | 321 | yes | `test_spectral_derivative_1d`, `test_spectral_derivative_2d` |
| `pde-dx-scale` | 323 | no | blind spot (as at M5-PDE) |

`stlsq-threshold-x2` now patches the line `big = np.abs(raws[k] / units[k]) >= cfg.threshold`
(the M5c rewrite of the STLSQ loop moved the threshold test into this assignment). Two of the
new M5c passes are among the detecting tests. The ensemble, weighted-SR3 and parameterized
passes are not covered by any control: their upstream assertions are shapes, `ValueError`s and
smoke checks (section 9.1 evidence column).

### 12. Compat differences (stage M5c)

The compat module docstring lists them; the M5c additions:
- Mappings: thin wrappers over the native `ConstrainedSR3`, `SR3` (weights),
  `STLSQ(sparse_ind)`, `Ensemble`, `parameterized` and `reorder_constraints`.
- ConstrainedSR3:
  - reg_weight_lam -> lam, relax_coeff_nu -> nu;
  - constraint_order passed explicitly (upstream default "target");
  - project_output=False, so `coef_` is upstream's sparse iterate w;
  - without constraints it is the native SR3;
  - constraints act in physical units also with normalize_columns=True;
  - inequality constraints raise NotImplementedError naming the reference adapter (after
    upstream's ValueError checks);
  - verbose_cvxpy and constraint_separation_index are accepted and unused;
  - native feasibility checks (inconsistent constraints raise, redundant rows warn);
  - the constraint matrix is never modified in place.
- Weighted SR3: array reg_weight_lam (D, P) -> lam=1, weights=reg_weight_lam.T; a plain
  regularizer with an array weight is the weighted form; the attribute keeps the array as passed.
- SR3 / ConstrainedSR3 check parameters in upstream order (trimming ValueErrors as upstream,
  other trimming NotImplementedError OPT-14).
- STLSQ sparse_ind: `coef_` / `ind_` and `optvar_non_sparse_` / `ind_non_sparse_` as upstream;
  `predict` and SINDy coefficients use the full matrix.
- EnsembleOptimizer:
  - replace -> with_replacement;
  - `ensemble_aggregator` receives the list of (D, P) models;
  - native seed drawn from NumPy's global RNG at every fit (np.random.seed reproduces a fit; the
    draws differ from upstream's);
  - `coef_list` holds the last fit only;
  - n_subset > rows without replacement and n_candidates_to_drop >= columns raise ValueError;
  - in SINDy, rows are resampled within each trajectory.
- ParameterizedLibrary: parameters as controls `u`; PDE or weak libraries inside raise
  NotImplementedError (PDE-01); no `calc_trajectory`.
- reorder_constraints: any dtype, 2-D result, no deprecation warning.
- WrappedOptimizer with a regressor other than Lasso is refused (OPT-29) also through SINDy and
  DiscreteSINDy.
- An optimizer's `predict` before `fit` raises NotFittedError.
