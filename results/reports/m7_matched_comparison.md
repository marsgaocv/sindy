# M7 matched-functionality comparison with PySINDy v2.1.0

Commit `1714708733` (src dirty: False), upstream v2.1.0 (/home/mars/sindy_upstream/pysindy-v2.1.0); generated 2026-12-28T03:49:19-08:00 by `sindy-bench/tools/matched_comparison.py`. Method: research/m3/complexity_matched.py extended to M4-M6 (see module docstring); counting rules sindy-bench/tools/code_counts.py.

**Counting rule (identical on both sides; M7 review M7-R8).** A capability is in the matched subset only if both sides' counted code implements it, and its implementation is then counted on both sides. Where the PySINDy side counts the implementation of a compat-shim capability (LIB-05 `GeneralizedLibrary`, LIB-13 `IdentityLibrary`, OPT-27/OPT-29 `WrappedOptimizer`), our implementation in `compat/pysindy.py` is counted too (groups B and D); the rest of `compat/` is unmatched. The report at 034dca0f counted these upstream units but listed our compat units as unmatched (matched SLOC ratio 0.94, group B 340 vs 786). The rule change adds 114 SLOC on our side (B +44, D +70), which gives (3421 + 114) / 3645 = 0.97 for the 034dca0f code; later commits add the M7-R5 constraint check (optimizers.py 708 → 767 SLOC).

Both sides are counted with the same function (`code_counts.sloc` / `cc`). Upstream units are whole files or named top-level classes/functions; matched units keep their unmatched branches (stated per group, not subtracted). Externally delegated computation is listed: those lines are not in either count.

## Matched subset by feature group

| group | side | sloc | physical | logical | ast_nodes | functions | cc_sum | cc_mean | cc_max | funcs_cc_gt_10 |
|---|---|---|---|---|---|---|---|---|---|---|
| A. Model API | PySINDy | 600 | 1369 | 484 | 4369 | 40 | 185 | 4.62 | 19 | 7 |
| A. Model API | sindy | 1258 | 1656 | 1119 | 15404 | 107 | 575 | 5.37 | 39 | 14 |
| B. Feature libraries | PySINDy | 786 | 1580 | 563 | 5112 | 57 | 220 | 3.86 | 18 | 4 |
| B. Feature libraries | sindy | 384 | 517 | 359 | 4361 | 55 | 201 | 3.65 | 23 | 1 |
| C. Differentiation, PDE and weak form | PySINDy | 1185 | 1988 | 764 | 10738 | 41 | 230 | 5.61 | 31 | 7 |
| C. Differentiation, PDE and weak form | sindy | 911 | 1256 | 831 | 11930 | 78 | 419 | 5.37 | 26 | 10 |
| D. Sparse regression | PySINDy | 969 | 1589 | 615 | 6701 | 49 | 176 | 3.59 | 20 | 4 |
| D. Sparse regression | sindy | 837 | 1204 | 777 | 11426 | 60 | 312 | 5.2 | 47 | 7 |
| E. Ensembles (bagging, library ensembling, aggregation) | PySINDy | 105 | 178 | 61 | 672 | 3 | 25 | 8.33 | 13 | 2 |
| E. Ensembles (bagging, library ensembling, aggregation) | sindy | 204 | 274 | 159 | 2618 | 12 | 100 | 8.33 | 19 | 4 |
| **matched total** | PySINDy | 3645 | 6704 | 2487 | 27592 | 190 | 836 | 4.4 | 31 | 24 |
| **matched total** | sindy | 3594 | 4907 | 3245 | 45739 | 312 | 1607 | 5.15 | 47 | 36 |

Matched SLOC ratio sindy / PySINDy = 0.99; cc_sum ratio = 1.92. Upstream's matched code additionally runs on the AxesArray infrastructure, reported separately: AxesArray infrastructure (UTL-01, omit-with-reason): 705 SLOC, cc_sum 197.

## Mapping (explicit) and delegated computation

### A. Model API: SINDy / DiscreteSINDy fit, predict, score, simulate, equations, multiple trajectories, controls, input validation

Capabilities: MOD-01..09, MOD-11, DAT-01..08, CTL-01..05, DSC-01..05, SIM-01, PRT-01..03.

- PySINDy units: `_core.py` (464), `__init__.py` (70), `utils/base.py:flatten_2d_tall,validate_input,validate_no_reshape,validate_control_variables,drop_nan_samples` (66)
- sindy units: `model.py` (827), `controls.py` (92), `simulate.py` (210), `_validate.py` (97), `__init__.py` (32)
- Delegated by PySINDy: `scipy.integrate.odeint`, `scipy.integrate.solve_ivp`, `scipy.interpolate.interp1d`, `scipy.optimize.bisect`, `sklearn.base.BaseEstimator`, `sklearn.base.MultiOutputMixin`, `sklearn.metrics.r2_score`, `sklearn.utils.validation.check_array`, `sklearn.utils.validation.check_is_fitted`, `typing_extensions.Self`
- Delegated by sindy: `scipy.integrate`, `scipy.interpolate.make_interp_spline`, `scipy.sparse`
- Unmatched branches inside the units (not subtracted): ours: model.py holds the tune=/validation= entry glue to sindy.select and status/summary diagnostics; upstream: _core.py holds sklearn estimator plumbing and AxesArray handling.

### B. Feature libraries: polynomial, identity, Fourier, custom, concat, tensored, generalized, parameterized

Capabilities: LIB-01, LIB-03..05, LIB-07, LIB-08, LIB-11..17.

- PySINDy units: `feature_library/base.py` (214), `feature_library/polynomial_library.py` (172), `feature_library/fourier_library.py` (66), `feature_library/custom_library.py` (93), `feature_library/generalized_library.py` (182), `feature_library/parameterized_library.py` (33), `feature_library/__init__.py` (26)
- sindy units: `libraries.py` (340), `compat/pysindy.py:IdentityLibrary,GeneralizedLibrary` (44)
- Delegated by PySINDy: `scipy.sparse`, `sklearn.base.BaseEstimator`, `sklearn.base.TransformerMixin`, `sklearn.preprocessing.PolynomialFeatures`, `sklearn.utils.validation.check_is_fitted`
- Delegated by sindy: `scipy.interpolate.interp1d`, `sklearn.base.BaseEstimator`, `sklearn.base.clone`, `sklearn.exceptions.ConvergenceWarning`, `sklearn.exceptions.NotFittedError`, `sklearn.utils._param_validation.InvalidParameterError`
- Unmatched branches inside the units (not subtracted): upstream: sparse-matrix input (LIB-10, deferred), sklearn fit/transform state, the deprecated `t` default warning in base.py; PolynomialLibrary subclasses sklearn PolynomialFeatures; ours: LIB-05 and LIB-13 are compat-shim, counted through their compat units.

### C. Differentiation, PDE and weak form: FD (uniform, irregular, periodic), smoothed FD, Savitzky-Golay, spectral, PDELibrary, WeakPDELibrary

Capabilities: DIF-01..10, DIF-13, PDE-01..04, PDE-06..09, PDE-11.

- PySINDy units: `differentiation/base.py` (10), `differentiation/finite_difference.py` (217), `differentiation/smoothed_finite_difference.py` (24), `differentiation/spectral_derivative.py` (27), `differentiation/sindy_derivative.py` (35), `differentiation/__init__.py` (12), `feature_library/pde_library.py` (234), `feature_library/weak_pde_library.py` (626)
- sindy units: `differentiation.py` (193), `pde.py` (442), `weak.py` (276)
- Delegated by PySINDy: `derivative.methods`, `scipy.signal.savgol_filter`, `scipy.special.binom`, `scipy.special.factorial`, `scipy.special.perm`, `sklearn.base.BaseEstimator`, `sklearn.utils.validation.check_is_fitted`
- Delegated by sindy: `scipy.linalg.solve_triangular`, `scipy.signal.savgol_filter`
- Unmatched branches inside the units (not subtracted): upstream: SINDyDerivative is a wrapper whose computation is the `derivative` package (Savitzky-Golay matched; spline/TV/Kalman kinds adapter-only); the implicit-term branches of PDELibrary and WeakPDELibrary (`implicit_terms`, `temporal_grid`; IMP-04/05, adapter-only) and the deprecated parameters `is_uniform`, `periodic` and `num_pts_per_domain` are inside the counted files; ours: Savitzky-Golay computed natively, spectral derivatives live in pde.py.

### D. Sparse regression: STLSQ (incl. sparse_ind), SR3 (incl. weighted), equality-constrained SR3, Lasso, WrappedOptimizer, normalization, prox/penalty utilities

Capabilities: OPT-01..04, OPT-06..08, OPT-10..13, OPT-15, OPT-17, OPT-27..29, UTL-09, UTL-11.

- PySINDy units: `optimizers/base.py:_rescale_data,_preprocess_data,_BaseOptimizer,BaseOptimizer,_normalize_features` (130), `optimizers/stlsq.py` (193), `optimizers/sr3.py` (211), `optimizers/_constrained_sr3.py` (275), `optimizers/wrapped_optimizer.py` (26), `optimizers/__init__.py` (46), `utils/base.py:reorder_constraints,_validate_prox_and_reg_inputs,get_prox,_prox_l0,_prox_l1,_prox_l2,_regularization_l0,_regularization_l1,_regularization_l2,get_regularization` (88)
- sindy units: `optimizers.py` (767), `compat/pysindy.py:WrappedOptimizer,WrappedPerTarget` (70)
- Delegated by PySINDy: `cvxpy`, `scipy.linalg.LinAlgWarning`, `scipy.linalg.cho_factor`, `scipy.linalg.cho_solve`, `scipy.optimize.bisect`, `scipy.sparse`, `sklearn.base.BaseEstimator`, `sklearn.base.MultiOutputMixin`, `sklearn.exceptions.ConvergenceWarning`, `sklearn.linear_model.LinearRegression`, `sklearn.linear_model.ridge_regression`, `sklearn.multioutput.MultiOutputRegressor`, `sklearn.utils.check_array`, `sklearn.utils.extmath.safe_sparse_dot`, `sklearn.utils.validation.check_X_y`, `sklearn.utils.validation.check_array`, `sklearn.utils.validation.check_is_fitted`
- Delegated by sindy: `scipy.interpolate.interp1d`, `scipy.linalg.cho_factor`, `scipy.linalg.cho_solve`, `sklearn.base.BaseEstimator`, `sklearn.base.clone`, `sklearn.exceptions.ConvergenceWarning`, `sklearn.exceptions.NotFittedError`, `sklearn.utils._param_validation.InvalidParameterError`
- Unmatched branches inside the units (not subtracted): upstream: SR3 trimming (OPT-14, adapter-only), inequality constraints through cvxpy (OPT-18, adapter-only), sklearn LinearRegression plumbing; upstream Lasso is sklearn's (delegated); ours: native Lasso coordinate descent, rank-revealing solves with the certified Gram gate (C5), constraint-consistency checks; OPT-27/OPT-29 are compat-shim, counted through WrappedOptimizer and WrappedPerTarget.

### E. Ensembles (bagging, library ensembling, aggregation)

Capabilities: ENS-01..03 (ENS-04, outer selection, is in neither side's counted units).

- PySINDy units: `optimizers/base.py:EnsembleOptimizer,_drop_random_samples` (105)
- sindy units: `ensemble.py` (204)
- Delegated by PySINDy: `scipy.sparse`, `sklearn.base.BaseEstimator`, `sklearn.linear_model.LinearRegression`, `sklearn.utils.check_array`, `sklearn.utils.extmath.safe_sparse_dot`, `sklearn.utils.validation.check_X_y`, `sklearn.utils.validation.check_is_fitted`
- Delegated by sindy: none
- Unmatched branches inside the units (not subtracted): ours: aggregation of statuses and constraint residuals.

## Unmatched code (each side)

| side | unit | SLOC | cc_sum | reason |
|---|---|---|---|---|
| PySINDy | `deeptime.py` | 55 | 6 | INT-08/09 omit-with-reason |
| PySINDy | `feature_library/sindy_pi_library.py` | 221 | 64 | IMP-01 omit-with-reason |
| PySINDy | `optimizers/sindy_pi.py` | 101 | 18 | IMP-02 benchmark-adapter-only |
| PySINDy | `optimizers/frols.py` | 151 | 23 | OPT-24 benchmark-adapter-only |
| PySINDy | `optimizers/miosr.py` | 150 | 30 | OPT-25 benchmark-adapter-only |
| PySINDy | `optimizers/sbr.py` | 93 | 16 | OPT-26 benchmark-adapter-only |
| PySINDy | `optimizers/ssr.py` | 160 | 28 | OPT-23 benchmark-adapter-only |
| PySINDy | `optimizers/stable_linear_sr3.py` | 228 | 30 | OPT-19 benchmark-adapter-only |
| PySINDy | `optimizers/trapping_sr3.py` | 509 | 94 | OPT-20..22 benchmark-adapter-only |
| PySINDy | `utils/odes.py` | 405 | 32 | UTL-13..17 example systems: benchmark registry, not package code (sindy-bench/sindy_bench/systems.py) |
| PySINDy | `utils/base.py:supports_multiple_targets,capped_simplex_projection` | 17 | 5 | UTL-12 omit-with-reason; trimming projection (OPT-14 adapter-only) |
| sindy | `forecasting.py` | 505 | 207 | history/direct/context forecasting (PR-14..16, §7.1); no upstream counterpart |
| sindy | `baselines.py` | 72 | 25 | persistence and linear AR forecasting controls; no upstream counterpart |
| sindy | `select.py` | 1060 | 462 | validation-based model selection and tuning (PR-15, §7.2); no upstream counterpart |
| sindy | `io.py` | 126 | 52 | versioned JSON serialization (PR-17, C8); upstream relies on pickle |
| sindy | `compat/` | 1117 | 479 | PySINDy-compatible API layer (PR-27) except the units counted in groups B and D; upstream's API is the package itself |

## Total shipped source (same rules)

| unit | sloc | physical | logical | ast_nodes | functions | cc_sum | cc_mean | cc_max | funcs_cc_gt_10 |
|---|---|---|---|---|---|---|---|---|---|
| upstream_package | 6472 | 11449 | 4281 | 52367 | 336 | 1379 | 4.1 | 31 | 37 |
| ours_core | 5243 | 7048 | 4647 | 65840 | 439 | 2301 | 5.24 | 82 | 51 |
| ours_compat | 1231 | 1754 | 1087 | 12776 | 131 | 531 | 4.05 | 26 | 12 |
| ours_core_plus_compat | 6474 | 8802 | 5734 | 78616 | 570 | 2832 | 4.97 | 82 | 63 |

Accounting: upstream files not assigned to a group, the infrastructure or the unmatched list: none; our files not assigned: none.

## Reading notes

- Per §8.4 nothing here counts removed coverage, moved code or deleted documentation as a gain. Capabilities that are adapter-only or omitted are not in the matched subset on either side; our extra functionality (forecasting, selection, serialization, compat) is outside it and listed above.
- Matched functionality is the capability-level match of FEATURE_MATRIX rows, not behavioural identity; differences of behaviour are in the replay and the differential runs.
- Delegation cuts both ways: PySINDy delegates Lasso, polynomial feature enumeration and estimator plumbing to scikit-learn and Savitzky-Golay to `derivative`; sindy computes them natively and delegates integration and some linear algebra to SciPy, as does PySINDy.
