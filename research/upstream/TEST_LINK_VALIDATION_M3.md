# Upstream test -> capability link validation for M3

Scope: every upstream PySINDy v2.1.0 test case in `research/upstream/tests.jsonl` whose heuristic `capability_ids` intersect the M3 set (capability rows with disposition `native-M3` or `compat-shim`: 63 rows). Machine-readable records: `research/upstream/test_link_validation_m3.jsonl` (one per test case, sorted by id). Proposed corrections: `research/upstream/test_link_overrides_m3_proposed.jsonl` (integrated 2026-12-27 into `test_link_overrides.jsonl`, with `inventory.py` changed so an exact parametrized match wins and a null primary is accepted; the notes below describe the pre-integration state).

## Method

- Source read for every case: test function body, its parametrization (each parametrized case judged on its own
  parameters; `ids=type` lazy-fixture names resolved by parameter order), the `conftest.py` fixtures it uses, and the
  upstream implementation lines that decide where an asserted error or value comes from
  (`/home/mars/sindy_upstream/pysindy-v2.1.0`, read-only). The suite was not re-run; outcomes come from `tests.jsonl`.
- `validated_ids`: capabilities whose behaviour the test's pass/fail actually depends on: the subject of an
  assertion, or an explicitly called public API whose result feeds an assertion. Setup-only use (a library that
  only builds features, a fixture's ODE right-hand side, an optimizer that only fits so another object can be
  checked) does not count. A test with no assertion at all (pure "must not raise") validates the capability it
  explicitly targets.
- `direct_ids` (subset of validated): the capabilities that are the subject of an assertion. The rest of
  `validated_ids` is plumbing (for example the `coefficients()` accessor used to read a constrained-optimizer result).
- `smoke_ids` (extra field): explicitly called but not checked (for example `model.print()` with no output check).
- `m3_relevance`: `direct` if `direct_ids` contains an M3 id; `incidental` if M3 code runs but only as plumbing or
  unasserted; `none` if no M3 code runs (pure `AxesArray` tests, unconditionally skipped tests, a test that fails
  inside its own body).
- `verdict`: `confirmed` if `validated_ids` equals the heuristic list exactly; `unlinked-from-M3` if `validated_ids`
  contains no M3 id; otherwise `corrected`.
- Rules applied consistently:
  - `MOD-01` (constructor defaults) counts only when an assertion depends on a default (for example 10 default
    feature names). `SINDy(optimizer=X)` with defaults that are merely used is not `MOD-01`.
  - Generic contracts are counted when the concrete component is M3: `DIF-02` (calling a differentiator
    `method(x, t)`), `INT-06` (`fit_transform`), `LIB-01` (`check_is_fitted` / `NotFittedError` / `size` on a library),
    `MOD-02` (single-trajectory `fit` whose result is asserted), `DAT-02` (scalar `t`). For out-of-scope
    components (PDE, SINDy-PI, SINDyDerivative) these are treated as incidental.
  - Composite libraries: an inner M3 library counts when the asserted number is a function of its output (for
    example `PDELibrary` output width 9 = inner `PolynomialLibrary` count), not when it is only an argument.
  - Array `t` with the default `is_uniform=False` goes through the per-point stencil path, `DIF-04` (native-M4), even
    when the grid is uniform; `DIF-05` is only exercised by `is_uniform=True` together with an array `t`.
  - Failing tests (8 notebooks) validate nothing. Unconditionally skipped tests (4 complexity cases,
    `5_differentiation`) get `validated_ids` from their source with `m3_relevance=none`.
  - Notebook tests: only the M3 subset was checked (tokens and calls in `examples/*/example.py` and
    `mock_data.py`); non-M3 heuristic ids are kept unverified.

## Denominators

- Test cases examined: **324** (outcome passed 311, failed 8, skipped 5).
- Verdicts: confirmed **38** (11.7%), corrected **223** (68.8%), unlinked-from-M3 **63** (19.4%).
- Of the 286 non-confirmed cases, 61 are additive only (no heuristic id was wrong, ids were missing) and 225 have at least one spurious heuristic id.
- Cases whose M3 subset is exactly right (ignoring non-M3 ids): 51 / 324 (15.7%).
- m3_relevance: direct **231**, incidental **82**, none **11**.
- Primary capability changed in 165 / 312 cases that had a heuristic primary (44 moved from an M3 id to a non-M3 id). Some primary choices are judgement calls between two defensible ids; removals are the more robust signal.
- M3 link totals: heuristic 703, validated 690, in both 320. Precision of heuristic M3 links 45.5%; recall against validated M3 links 46.4% (recall depends on the generic-contract rule above; precision does not).

## Heuristic error rate per link_method

A heuristic link is wrong when its id is not in `validated_ids` (false positive). Missing links (false negatives) cannot be attributed to a method and are counted separately.

| link_method | links | wrong | error rate | M3 links | M3 wrong | M3 error rate | error rate excl. notebooks |
|---|---:|---:|---:|---:|---:|---:|---:|
| symbol-overlap | 656 | 347 | 52.9% | 475 | 225 | 47.4% | 52.9% |
| via-example | 402 | 278 | 69.2% | 184 | 129 | 70.1% | n/a |
| matrix-cites-test-location | 37 | 28 | 75.7% | 19 | 14 | 73.7% | 75.7% |
| module-default | 23 | 15 | 65.2% | 23 | 15 | 65.2% | 65.2% |
| manual-override | 5 | 0 | 0.0% | 2 | 0 | 0.0% | 0.0% |
| **all** | 1123 | 668 | 59.5% | 703 | 383 | 54.5% | 54.1% |

Sensitivity: 89 of the wrong M3 links are `MOD-01` removals (defaults used but not asserted). Counting those as correct would give an M3 error rate of 41.8%. The 8 failing notebooks contribute 126 wrong M3 links.

Missing links added: 511 in 250 cases (370 of them M3). Most frequent: `MOD-02` 51, `LIB-01` 29, `CTL-01` 26, `DAT-02` 25, `MOD-03` 24, `INT-06` 23, `DIF-02` 22, `LIB-07` 21, `MOD-04` 16, `MOD-06` 16, `OPT-13` 15, `DIF-04` 13, `OPT-01` 11, `LIB-15` 10.

Typical failure modes: `symbol-overlap` links the whole parametrized function to every optimizer or library named in it (`OPT-15` on every SR3 case, `OPT-28` on every `test_fit` case, `LIB-13`/`LIB-17` on polynomial cases) and to fixture names (`UTL-14` for `data_lorenz`); `via-example` links whole notebooks, 8 of which fail; `module-default` gave the lazy-fixture cases `LIB-01` regardless of which library the fixture is; `matrix-cites-test-location` (`OPT-28`/`OPT-29` from `test_pysindy.py:152`) is applied to every parameter of the cited function.

## Per file

| file | cases | confirmed | corrected | unlinked | heuristic links | wrong | M3 links | M3 wrong | M3 error | m3_relevance=direct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| test/test_differentiation.py | 34 | 2 | 28 | 4 | 54 | 14 | 45 | 8 | 17.8% | 30 |
| test/test_feature_library.py | 79 | 14 | 52 | 13 | 146 | 71 | 123 | 55 | 44.7% | 63 |
| test/test_notebooks.py | 12 | 0 | 4 | 8 | 402 | 278 | 184 | 129 | 70.1% | 0 |
| test/test_optimizers/test_optimizers.py | 90 | 1 | 62 | 27 | 214 | 115 | 161 | 93 | 57.8% | 48 |
| test/test_optimizers_complexity.py | 4 | 0 | 4 | 0 | 8 | 2 | 8 | 2 | 25.0% | 0 |
| test/test_pysindy.py | 48 | 0 | 45 | 3 | 177 | 119 | 106 | 62 | 58.5% | 43 |
| test/test_scikit_time.py | 3 | 0 | 1 | 2 | 11 | 8 | 7 | 7 | 100.0% | 0 |
| test/test_sindyc.py | 28 | 0 | 27 | 1 | 80 | 56 | 43 | 22 | 51.2% | 26 |
| test/utils/test_axes.py | 5 | 0 | 0 | 5 | 10 | 5 | 5 | 5 | 100.0% | 0 |
| test/utils/test_utils.py | 21 | 21 | 0 | 0 | 21 | 0 | 21 | 0 | 0.0% | 21 |

## Capabilities that gained or lost tests

Counts are over the examined cases only. `direct (exec)` counts passing cases with `m3_relevance=direct` that list the capability in `direct_ids`.

### M3 capabilities

| id | disposition | heuristic | validated | change | direct (exec) |
|---|---|---:|---:|---:|---:|
| DAT-01 | native-M3 | 1 | 8 | +7 | 3 |
| DAT-02 | native-M3 | 0 | 25 | +25 | 5 |
| DAT-06 | native-M3 | 6 | 9 | +3 | 4 |
| DAT-07 | native-M3 | 1 | 1 | +0 | 0 |
| DAT-08 | native-M3 | 2 | 0 | -2 | 0 |
| DIA-01 | native-M3 | 0 | 7 | +7 | 7 |
| DIF-01 | native-M3 | 1 | 5 | +4 | 5 |
| DIF-02 | native-M3 | 28 | 24 | -4 | 0 |
| DIF-03 | native-M3 | 35 | 26 | -9 | 20 |
| DIF-05 | native-M3 | 6 | 1 | -5 | 0 |
| DIF-06 | native-M3 | 1 | 5 | +4 | 5 |
| DIF-07 | native-M3 | 4 | 4 | +0 | 3 |
| DIF-09 | native-M3 | 16 | 15 | -1 | 13 |
| INT-01 | native-M3 | 0 | 1 | +1 | 1 |
| INT-03 | compat-shim | 2 | 1 | -1 | 1 |
| INT-06 | native-M3 | 0 | 23 | +23 | 14 |
| INT-07 | native-M3 | 0 | 1 | +1 | 1 |
| INT-10 | native-M3 | 0 | 0 | +0 | 0 |
| INT-11 | native-M3 | 0 | 0 | +0 | 0 |
| INT-13 | native-M3 | 0 | 0 | +0 | 0 |
| LIB-01 | native-M3 | 22 | 38 | +16 | 20 |
| LIB-03 | native-M3 | 2 | 8 | +6 | 7 |
| LIB-05 | compat-shim | 14 | 20 | +6 | 19 |
| LIB-07 | native-M3 | 30 | 42 | +12 | 19 |
| LIB-08 | native-M3 | 3 | 8 | +5 | 7 |
| LIB-11 | native-M3 | 19 | 8 | -11 | 8 |
| LIB-12 | native-M3 | 2 | 2 | +0 | 2 |
| LIB-13 | compat-shim | 31 | 5 | -26 | 1 |
| LIB-14 | native-M3 | 15 | 15 | +0 | 8 |
| LIB-15 | native-M3 | 25 | 32 | +7 | 13 |
| LIB-16 | native-M3 | 7 | 4 | -3 | 1 |
| MOD-01 | native-M3 | 94 | 8 | -86 | 2 |
| MOD-02 | native-M3 | 34 | 70 | +36 | 0 |
| MOD-03 | native-M3 | 12 | 26 | +14 | 21 |
| MOD-04 | native-M3 | 3 | 17 | +14 | 1 |
| MOD-05 | native-M3 | 7 | 9 | +2 | 5 |
| MOD-06 | native-M3 | 1 | 17 | +16 | 13 |
| MOD-07 | native-M3 | 34 | 20 | -14 | 16 |
| MOD-08 | native-M3 | 2 | 2 | +0 | 0 |
| MOD-09 | native-M3 | 0 | 3 | +3 | 3 |
| MOD-11 | native-M3 | 0 | 4 | +4 | 0 |
| OPT-01 | native-M3 | 4 | 11 | +7 | 10 |
| OPT-02 | native-M3 | 0 | 5 | +5 | 2 |
| OPT-03 | native-M3 | 7 | 7 | +0 | 2 |
| OPT-04 | native-M3 | 0 | 2 | +2 | 2 |
| OPT-06 | native-M3 | 1 | 4 | +3 | 4 |
| OPT-08 | native-M3 | 30 | 29 | -1 | 11 |
| OPT-11 | native-M3 | 1 | 3 | +2 | 2 |
| OPT-12 | native-M3 | 43 | 31 | -12 | 16 |
| OPT-15 | native-M3 | 29 | 1 | -28 | 0 |
| OPT-16 | native-M3 | 0 | 0 | +0 | 0 |
| OPT-27 | compat-shim | 19 | 20 | +1 | 12 |
| OPT-28 | native-M3 | 36 | 8 | -28 | 0 |
| PR-07 | native-M3 | 0 | 0 | +0 | 0 |
| PR-12 | native-M3 | 0 | 0 | +0 | 0 |
| PR-14 | native-M3 | 0 | 0 | +0 | 0 |
| PR-17 | native-M3 | 0 | 0 | +0 | 0 |
| PR-19 | native-M3 | 0 | 0 | +0 | 0 |
| PRT-01 | native-M3 | 2 | 5 | +3 | 0 |
| PRT-02 | native-M3 | 15 | 6 | -9 | 3 |
| SIM-01 | native-M3 | 30 | 17 | -13 | 12 |
| SIM-02 | compat-shim | 5 | 4 | -1 | 3 |
| UTL-09 | native-M3 | 21 | 23 | +2 | 23 |

### Non-M3 capabilities whose count changed

| id | disposition | heuristic | validated | change |
|---|---|---:|---:|---:|
| CTL-01 | native-M4 | 6 | 27 | +21 |
| CTL-02 | native-M4 | 0 | 1 | +1 |
| CTL-03 | native-M4 | 0 | 2 | +2 |
| CTL-04 | native-M4 | 14 | 7 | -7 |
| CTL-05 | native-M4 | 1 | 2 | +1 |
| DAT-03 | native-M4 | 0 | 2 | +2 |
| DAT-04 | native-M4 | 2 | 8 | +6 |
| DAT-05 | native-M4 | 0 | 1 | +1 |
| DAT-09 | native-M5 | 0 | 2 | +2 |
| DAT-10 | native-M5 | 57 | 5 | -52 |
| DIF-04 | native-M4 | 0 | 13 | +13 |
| DIF-08 | native-M5 | 4 | 2 | -2 |
| DIF-10 | native-M5 | 4 | 5 | +1 |
| DIF-11 | benchmark-adapter-only | 3 | 6 | +3 |
| DIF-12 | omit-with-reason | 6 | 5 | -1 |
| DIF-13 | native-M4 | 3 | 2 | -1 |
| DIF-14 | benchmark-adapter-only | 5 | 4 | -1 |
| DIF-15 | benchmark-adapter-only | 3 | 2 | -1 |
| DIF-16 | benchmark-adapter-only | 3 | 2 | -1 |
| DIF-17 | benchmark-adapter-only | 6 | 2 | -4 |
| DSC-02 | native-M4 | 2 | 0 | -2 |
| ENS-01 | native-M5 | 3 | 1 | -2 |
| ENS-02 | native-M5 | 3 | 1 | -2 |
| ENS-03 | native-M5 | 4 | 1 | -3 |
| ENS-04 | native-M6 | 4 | 1 | -3 |
| IMP-01 | omit-with-reason | 9 | 7 | -2 |
| IMP-02 | benchmark-adapter-only | 11 | 15 | +4 |
| IMP-03 | omit-with-reason | 20 | 3 | -17 |
| IMP-04 | benchmark-adapter-only | 5 | 7 | +2 |
| IMP-05 | benchmark-adapter-only | 5 | 1 | -4 |
| IMP-06 | omit-with-reason | 2 | 1 | -1 |
| INT-05 | deferred | 0 | 2 | +2 |
| INT-08 | omit-with-reason | 2 | 1 | -1 |
| INT-09 | omit-with-reason | 2 | 3 | +1 |
| INT-12 | omit-with-reason | 8 | 1 | -7 |
| LIB-04 | native-M4 | 2 | 6 | +4 |
| LIB-10 | deferred | 0 | 6 | +6 |
| LIB-17 | native-M5 | 17 | 1 | -16 |
| OPT-05 | omit-with-reason | 0 | 1 | +1 |
| OPT-07 | native-M4 | 1 | 5 | +4 |
| OPT-09 | omit-with-reason | 1 | 0 | -1 |
| OPT-10 | native-M5 | 0 | 3 | +3 |
| OPT-13 | native-M5 | 1 | 16 | +15 |
| OPT-14 | benchmark-adapter-only | 1 | 7 | +6 |
| OPT-17 | native-M5 | 17 | 13 | -4 |
| OPT-18 | benchmark-adapter-only | 4 | 5 | +1 |
| OPT-20 | benchmark-adapter-only | 4 | 3 | -1 |
| OPT-21 | benchmark-adapter-only | 4 | 2 | -2 |
| OPT-22 | benchmark-adapter-only | 1 | 0 | -1 |
| OPT-23 | benchmark-adapter-only | 5 | 1 | -4 |
| OPT-24 | benchmark-adapter-only | 6 | 2 | -4 |
| OPT-29 | benchmark-adapter-only | 20 | 6 | -14 |
| OPT-30 | benchmark-adapter-only | 1 | 0 | -1 |
| OPT-31 | benchmark-adapter-only | 1 | 0 | -1 |
| PDE-01 | native-M5 | 12 | 14 | +2 |
| PDE-02 | native-M5 | 6 | 4 | -2 |
| PDE-03 | native-M5 | 5 | 1 | -4 |
| PDE-04 | native-M5 | 9 | 1 | -8 |
| PDE-05 | omit-with-reason | 5 | 1 | -4 |
| PDE-06 | native-M5 | 2 | 0 | -2 |
| PDE-08 | native-M5 | 9 | 5 | -4 |
| PDE-09 | native-M5 | 7 | 1 | -6 |
| PDE-10 | omit-with-reason | 5 | 1 | -4 |
| PDE-11 | native-M5 | 1 | 0 | -1 |
| PRT-04 | omit-with-reason | 10 | 3 | -7 |
| UTL-01 | omit-with-reason | 11 | 6 | -5 |
| UTL-14 | benchmark-adapter-only | 35 | 3 | -32 |
| UTL-16 | benchmark-adapter-only | 3 | 1 | -2 |
| UTL-19 | benchmark-adapter-only | 5 | 1 | -4 |

## M3 capabilities with ZERO directly-asserting upstream tests

These need our own fixtures (upstream replay cannot demonstrate them). Group A: no examined case depends on the capability at all. Group B: exercised only as plumbing, smoke (no-raise), inside skipped tests, or inside failing notebooks.

**Group A - not exercised by any examined case:**

- `DAT-08` (native-M3): NaN/inf policy: user `x`/`x_dot`/`u` rejected by `check_array`; internally produced endpoint NaN rows dropped (all-NaN semantics)
- `INT-10` (native-M3): Optional extras with silent `try/except (ImportError, NameError)` imports: cvxpy (ConstrainedSR3, StableLinearSR3, TrappingSR3, SINDyPI), gurobipy (MI
- `INT-11` (native-M3): Package namespace: top-level re-exports of every class, but `__all__` restricted to 7 names; `__version__` from `importlib.metadata`; `feature_library
- `INT-13` (native-M3): Reference dependency set: `requires-python>=3.10`; `numpy>=2.0`; `scikit-learn>=1.1, !=1.5.0, !=1.6.0, !=1.7.1`; **hard** `derivative>=0.6.2` (used on
- `OPT-16` (native-M3): SR3 outputs `coef_full_` (relaxed w) and `objective_history` (no trailing underscore)
- `PR-07` (native-M3): P×D coefficient convention with a stable term order and an explicit intercept convention
- `PR-12` (native-M3): Forecast failure reporting: integrator status, last valid time, never silent truncation
- `PR-14` (native-M3): Compiled or direct sparse RHS evaluating only active terms for rollout
- `PR-17` (native-M3): Versioned serialization of training state with round-trip prediction and term-order tests
- `PR-19` (native-M3): Exposed normalization transforms with stated units; equations printed in physical units; time units recorded

**Group B - exercised, but never the subject of an assertion in a passing test:**

- `DAT-07` (native-M3): Smoothed-state substitution: `calc_trajectory` returns `(diff_method.smoothed_x_, x_dot)`, so features are bui - only in: test_notebook_script[5_differentiation]
- `DIF-02` (native-M3): Standalone differentiation `model.differentiation_method(x, t)` (v1 `SINDy.differentiate` removed) - only in: test_centered_difference_1d, test_centered_difference_2d, test_centered_difference_2d_nonuniform_time (+21 more) (the differentiator __call__ produces the asserted values in ~22 FD/SmoothedFD tests, but the asserted subject is the stencil result, DIF-03/DIF-09; the model-attached `model.differentiation_method(x, t)` form appears only in the tutorial_2 smoke script)
- `DIF-05` (native-M3): FD `is_uniform=True` with array `t`: uses `t[1]-t[0]` without a check - only in: test_notebook_script[1_feature_overview]
- `MOD-02` (native-M3): `SINDy.fit(x, t, ...)` on one trajectory: `t` required, returns `self`; internal `_process_trajectories`, `_fi - only in: test_bad_t[data_1d], test_bad_t[data_lorenz], test_coefficients_equals_complexity (+65 more) (plumbing in ~70 cases; no test asserts that fit returns self, that omitting t raises, or the single-trajectory shape bookkeeping)
- `MOD-08` (native-M3): Fitted attributes `n_features_in_`, `n_output_features_`, `n_control_features_`, `feature_names` (set in `fit` - only in: test_model_sindy_equivalence, test_notebook_script[1_feature_overview]
- `MOD-11` (native-M3): Duck-typed components: any optimizer with `fit`/`predict`/`coef_` (e.g. a raw sklearn `Lasso`), any library wi - only in: test_predict[data_lorenz_c_1d-optimizer4], test_predict[data_lorenz_c_1d-optimizer6], test_predict[data_lorenz_c_2d-optimizer5] (+1 more)
- `OPT-15` (native-M3): `SR3.calculate_l0_weight(threshold, relax_coeff_nu)` → λ = threshold²/(2ν) - only in: test_notebook_script[1_feature_overview]
- `OPT-28` (native-M3): Lasso through sklearn (`WrappedOptimizer(Lasso(fit_intercept=False))`, or raw `Lasso` duck-typed) - only in: test_complexity_parameter[Lasso-alpha], test_fit[Lasso], test_notebook_script[1_feature_overview] (+5 more) (only coef_ shape in test_fit[Lasso] and the unbias difference in test_unbias_external; no accuracy check)
- `PRT-01` (native-M3): `equations(precision=3)` → list of strings such as `"-10.000 x0 + 10.000 x1"`; a term is hidden if `round(c, p - only in: test_equations[data_1d], test_equations[data_1d_bad_shape], test_equations[data_lorenz] (+2 more)

**Thin direct coverage (1-2 passing direct cases):** `INT-01` (1), `INT-03` (1), `INT-07` (1), `LIB-12` (2), `LIB-13` (1), `LIB-16` (1), `MOD-01` (2), `MOD-04` (1), `OPT-02` (2), `OPT-03` (2), `OPT-04` (2), `OPT-11` (2).

**Weak direct coverage worth our own fixtures even though counted as direct:**
- `MOD-07` score: every single-trajectory assertion is `score <= 1`, which R^2 satisfies by construction; the only
  accuracy thresholds (`> 0.8`) are on multi-trajectory or controlled fits (M4 paths).
- `SIM-01` / `SIM-02` simulate: only output length and error raising are asserted; no trajectory accuracy, and the
  tests override the LSODA tolerances with `rtol=0.1`.
- `MOD-03` predict: only output shape (and list length) is asserted, never values.
- `PRT-02` print: only that `"(x0)' = "` appears; `PRT-01` term-hiding/formatting is never asserted.
- `LIB-16` feature-name conventions (`x0^2 x1`, `sin(1 x0)`): only the tensored `"a(y) b(y) c(x)"` case; the
  `input_features` override result is never asserted (`test_feature_library.py:314-316`).
- `OPT-08` STLSQ: no upstream test checks recovered coefficients of a known system against reference values;
  checks are warnings, parameter validation, sparse-subset bounds and `unbias` differences.
- `OPT-12` SR3: only fitted-ness, parameter validation, warning, pickle and initial-guess-differs checks; no
  objective or coefficient accuracy check (trimming accuracy is OPT-14).
- `DIF-03`: exactness only on linear data (any consistent stencil is exact); no convergence-order check.
- `DIF-05` (`is_uniform=True` with array `t`) is never exercised by a unit test: the only `is_uniform=True` case
  passes scalar `t` (`test_differentiation.py:133-136`).

## Test-side defects found while reading (candidates for the upstream bug registry)

- `test_differentiation.py:62,78`: `assert len(fd(x, t) == len(x))` is always truthy (parenthesis misplaced); both
  `*_variable_timestep_length` tests assert nothing.
- `test_pysindy.py:467-477` and `test_sindyc.py:366-368`: `DiscreteSINDy().simulate(...)` on an **unfitted** model;
  `NotFittedError` (a `ValueError` subclass) is raised by `check_is_fitted` (`_core.py:1019`) before the `t`
  validation (`_core.py:1023`), so the intended `t` checks are never reached.
- `test_sindyc.py:93`: `set(u)` on a 2-D ndarray raises `TypeError: unhashable type` in the test body, so
  `SINDy.fit` is never called; the test passes without touching pysindy.
- `test_feature_library.py:314-316`: the `input_features` call result is discarded and the stale variable is
  re-checked.
- `test/utils/test_utils.py:102-111`: `test_get_weighted_prox_and_regularization_bad_shape` uses the non-weighted
  names and duplicates `test_get_prox_and_regularization_bad_shape[lam0-*]`; weighted names are never shape-checked.
- `test_optimizers_complexity.py:15`: unconditional `@pytest.mark.skip`; the SR3 case is stale (`threshold` is not an
  SR3 parameter in v2.1.0) and would raise `TypeError`.
- `test_differentiation.py:428-441`: the SmoothedFD axis case uses an identity filter, so it cannot detect that
  `SmoothedFiniteDifference` forces `smoother_kws["axis"] = 0` (`smoothed_finite_difference.py:61`).
- `test_differentiation.py:146-150` (`*_nonuniform_time`) uses a uniform grid.
- Existing override `test_link_overrides.jsonl` line 1 (`test_centered_difference_hot_axis`, review m-1) removes
  `DIF-10` with reason "no spectral derivative", but lines 383-389 call `SpectralDerivative(d, axis=-2)`.

## Upstream code observations noticed while reading (not verified by execution here)

- `stlsq.py:269-271`: `ConvergenceWarning` text lacks the `f` prefix, so `{self.max_iter}` is printed literally.
- `stlsq.py:283-289`: `STLSQ.complexity` adds 1 when `abs(intercept_) >= threshold`, so `threshold=0` counts the
  zero intercept.
- `optimizers/base.py:168-170`: `set_params` references `self.__post_init_guard` without calling it, so parameter
  guards are skipped after `set_params` (this is how `test_fit_warn` sets `max_iter=0`).
- `smoothed_finite_difference.py:49,57-61`: mutable default `smoother_kws={}` is mutated in `__init__` (shared across
  instances), and `axis` is forced to 0 regardless of the FD axis.
- `sr3.py:235-238` with `:164`: `disable_trimming()` sets `trimming_fraction=None`; a later `clone()` would evaluate
  `None < 0` in `__init__`.
- `_core.py:609-621`: control interpolation uses `fill_value="extrapolate"` yet always drops the last time point.
- `utils/base.py:84-86`: scalar `t` must be a Python `int`/`float` (or `np.float64`); `np.int64` and other numpy
  integer scalars are rejected as "t must be a scalar or array-like".
- `differentiation/base.py`, `feature_library/base.py`: `abc.abstractmethod` without `ABCMeta`, so the base classes
  are instantiable (tests rely on this to get `NotImplementedError`).

## Tests outside the examined set that do exercise M3 (false negatives, not recorded)

The heuristic gave these no M3 id, so they were outside the 324; they were noticed while reading and should be
considered when the lead integrates:
- `test_sindyc.py::test_bad_t[*]` and `::test_mixed_inputs[*]` (4 cases): scalar-`t` validation and acceptance
  (`DAT-02`), `x_dot` (`DAT-06`), with control.
- `test_optimizers.py::test_illegal_unbias[*]` (non-SR3 cases): the `unbias` + constraints/trimming error contract
  (`OPT-06`).
- `test_optimizers.py::test_general_bad_parameters[params1-*]`: `max_iter=0` guard (`OPT-02`) on other optimizers.
- `test_optimizers.py::test_pickle[MIOSR|SBR|TrappingSR3]`: pickle round-trip (`INT-07`) for non-M3 optimizers.
- `test_optimizers.py::test_initial_guess_sr3[ConstrainedSR3]`: `initial_guess` (`OPT-04`).
- `test_optimizers.py::test_optimizers_verbose[*]` (non-M3 optimizers): `verbose` (`OPT-11`).

## Integration notes for the lead

- `test_link_overrides_m3_proposed.jsonl` has 286 lines (every `corrected` or `unlinked-from-M3` case), each
  with an exact parametrized `match`. `remove` = heuristic ids not validated; `add` = validated ids missing from the
  heuristic list (the primary is added by `inventory.py` itself).
- `_override_for` returns the **first** hit and function-level matches (no `[`) hit every parameter. Three proposed
  lines supersede existing ones and say so in `reason`: `test_centered_difference_hot_axis`, `test_linear_constraints`
  and `test_supports_multiple_targets[SR3-True|STLSQ-True]` (the existing function-level line would win unless it is
  replaced or the new lines are placed first). For superseding lines, `add` lists every validated id and `remove`
  also contains the old override's `remove` ids, so the result does not depend on the raw pre-override links.
- Notebook lines carry `"primary": null` (notebook tests have no primary in `tests.jsonl`). `inventory.py` adds
  `ov["primary"]` to the links unconditionally, so it needs a small change to accept a null primary, or those lines
  must be dropped. For notebooks only M3 ids are removed.
- `test_sindyc.py::test_bad_control_input` validates nothing; its proposed primary is the intended capability
  (`CTL-02`) because the override format requires one.

## Ambiguities (recorded in `note` rather than guessed)

- `MOD-02` is plumbing in about 70 cases but never directly asserted (no test checks that `fit` returns `self`
  or that omitting `t` raises), so it is listed in group B.
- `OPT-17` (ConstrainedSR3 without constraints, the "plain" path) is used for `ConstrainedSR3()` cases; the row text
  covers equality constraints, so a plain-path id may be wanted.
- `DummyLinearModel` in `test_fit` is linked only to `OPT-27` (any regressor); it could also be read as `MOD-11`.
- For SINDy-PI and other non-M3 tests that fail through inherited SR3/BaseOptimizer validation, the inherited M3 id
  is kept as plumbing (for example `SINDyPI(tol=0)` -> `OPT-12`).
- `INT-03`: the upstream test passes `t` as a fit keyword, not in the `y` position the row describes.
- Notebook M3 sets for the 3 passing scripts and the skipped one were checked by calls in the source, not traced per
  executed line.

