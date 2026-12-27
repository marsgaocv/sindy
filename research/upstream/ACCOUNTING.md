# Upstream inventory accounting (MASTER_PLAN 4.1 C)

Regenerate: `python research/upstream/inventory.py --upstream /home/mars/sindy_upstream/pysindy --ref v2.1.0 --out research/upstream/`

Accounting = classified unique in-scope IDs / enumerated unique IDs. A record is *classified* when its category-specific classification field holds an allowed value. This establishes completeness relative to the declared inventory, not proof that every upstream behaviour is known.

| Inventory | Classification field | Numerator | Denominator | Accounting | Duplicates | Unclassified IDs |
|---|---|---:|---:|---:|---:|---|
| files.jsonl | `role` | 261 | 261 | 100.0% | 0 | none |
| api.jsonl | `visibility` | 1039 | 1039 | 100.0% | 0 | none |
| capabilities.jsonl | `disposition` | 169 | 169 | 100.0% | 0 | none |
| tests.jsonl | `replay_strategy` | 671 | 671 | 100.0% | 0 | none |
| examples.jsonl | `classification` | 35 | 35 | 100.0% | 0 | none |
| regressions.jsonl | `touches_numerics` | 491 | 491 | 100.0% | 0 | none |
| release_deltas.jsonl | `change` | 354 | 354 | 100.0% | 0 | none |

## Cross-inventory reconciliation

- FEATURE_MATRIX upstream rows: 169; capabilities.jsonl records: 169; missing from jsonl: none; orphans in jsonl: none. Plan-only PR-xx rows are outside the upstream denominator and are not in capabilities.jsonl.
- Collected test IDs: 671 (671 tests collected); collection errors: 0; collect command: /home/mars/anaconda3/envs/sindy-ref/bin/python -m pytest test --collect-only -q -m '' -p no:cacheprovider -W ignore (in a disposable `git archive v2.1.0 test examples pyproject.toml` copy).
- Saved junit, default tier `results/reference/upstream-tests-20261226-162126.xml`: tests=659 failures=0 errors=0 skipped=13; slow+notebooks tier `results/reference/upstream-tests-20261226-163340.xml`: tests=12 failures=8 skipped=1.
- Collected but in neither junit: none. In junit but not collected: none. In both junit files: none.
- Source test functions (AST, `def test*` at module level): 258 (test/test_differentiation.py: 30, test/test_feature_library.py: 28, test/test_notebooks.py: 3, test/test_optimizers/test_optimizers.py: 55, test/test_optimizers/test_trapping.py: 9, test/test_optimizers_complexity.py: 1, test/test_pysindy.py: 32, test/test_scikit_time.py: 7, test/test_sindyc.py: 26, test/utils/test_axes.py: 58, test/utils/test_odes.py: 2, test/utils/test_utils.py: 7). Functions with no collected case: none.
- Module-level skips (`pytestmark`): none. Unconditional function-level skips are `@pytest.mark.skip` decorators (see tests.jsonl `markers`, outcome reasons).
- Optional-dependency gates: upstream tests import optional extras unconditionally (no `importorskip`), so a missing extra is a collection error, not a skip. Hard imports per module: `test/conftest.py`: jax; `test/test_differentiation.py`: derivative; `test/test_feature_library.py`: -; `test/test_notebooks.py`: ipykernel, nbconvert, nbformat; `test/test_optimizers/test_optimizers.py`: cvxpy; `test/test_optimizers/test_trapping.py`: -; `test/test_optimizers_complexity.py`: hypothesis; `test/test_pysindy.py`: -; `test/test_scikit_time.py`: -; `test/test_sindyc.py`: -; `test/utils/test_axes.py`: -; `test/utils/test_odes.py`: -; `test/utils/test_utils.py`: -.

### Test outcomes and replay strategies

| Tier | Outcome | Count |
|---|---|---:|
| default | passed | 646 |
| default | skipped | 13 |
| slow-or-notebooks | failed | 8 |
| slow-or-notebooks | passed | 3 |
| slow-or-notebooks | skipped | 1 |

| Replay strategy | Tests |
|---|---:|
| unchanged replay via import bridge | 332 |
| adapted assertion | 41 |
| intentional exclusion | 99 |
| reference-only | 199 |

Test → capability link methods (heuristic; per test the set of methods used): matrix-cites-test-location+symbol-overlap=19, module-default=35, module-default+symbol-overlap=9, none=1, symbol-overlap=595, via-example=12

### Capability dispositions (plan vocabulary)

| Disposition | Rows |
|---|---:|
| native | 97 |
| compatibility adapter | 5 |
| benchmark-only | 34 |
| deferred | 2 |
| intentionally omitted | 31 |

Implementation status: {'pending': 169}. Native coverage at M1 is 0 by design.

## Capability rows with no linked upstream test

54 rows (12 of them main-only, which v2.1.0 tests cannot cover). Allowed, but listed: CTL-02, CTL-03, DAT-02, DAT-03, DAT-05, DAT-09, DAT-M1, DAT-M2, DIA-01, DIF-04, DIF-06, DSC-03, IMP-M1, INT-01, INT-02, INT-04, INT-05, INT-06, INT-07, INT-10, INT-11, INT-13, LIB-02, LIB-06, LIB-09, LIB-10, LIB-M1, MOD-09, MOD-10, MOD-11, MOD-M1, OPT-02, OPT-04, OPT-05, OPT-10, OPT-16, OPT-M1, PDE-07, PDE-12, PDE-M1, PDE-M2, PDE-M3, PDE-M4, PDE-M5, UTL-02, UTL-03, UTL-04, UTL-05, UTL-06, UTL-07, UTL-10, UTL-12, UTL-18, UTL-M1.

Rows with no linked example: 70: CTL-02, CTL-03, DAT-02, DAT-03, DAT-05, DAT-09, DAT-M1, DAT-M2, DIA-01, DIF-01, DIF-04, DIF-06, DSC-01, DSC-02, DSC-03, DSC-04, DSC-05, IMP-M1, INT-01, INT-02, INT-04, INT-05, INT-06, INT-07, INT-09, INT-10, INT-11, INT-13, LIB-01, LIB-02, LIB-06, LIB-09, LIB-10, LIB-11, LIB-12, LIB-M1, MOD-06, MOD-09, MOD-10, MOD-11, MOD-M1, OPT-02, OPT-04, OPT-05, OPT-10, OPT-16, OPT-27, OPT-M1, PDE-07, PDE-12, PDE-M1, PDE-M2, PDE-M3, PDE-M4, PDE-M5, PRT-03, UTL-02, UTL-03, UTL-04, UTL-05, UTL-06, UTL-07, UTL-08, UTL-09, UTL-10, UTL-11, UTL-12, UTL-17, UTL-18, UTL-M1.

## Tests with no capability link

1 tests: TEST:test/test_notebooks.py::test_external[external_notebook0].

Tests linked only by the module-default fallback (35), i.e. no symbol overlap with any row: TEST:test/test_feature_library.py::test_change_in_data_shape[custom_library], TEST:test/test_feature_library.py::test_change_in_data_shape[custom_library_bias], TEST:test/test_feature_library.py::test_change_in_data_shape[generalized_library], TEST:test/test_feature_library.py::test_change_in_data_shape[ode_library], TEST:test/test_feature_library.py::test_change_in_data_shape[pde_library], TEST:test/test_feature_library.py::test_change_in_data_shape[sindypi_library], TEST:test/test_feature_library.py::test_get_feature_names[custom_library], TEST:test/test_feature_library.py::test_get_feature_names[custom_library_bias], TEST:test/test_feature_library.py::test_get_feature_names[generalized_library], TEST:test/test_feature_library.py::test_get_feature_names[ode_library], TEST:test/test_feature_library.py::test_get_feature_names[sindypi_library], TEST:test/test_feature_library.py::test_not_fitted[custom_library], TEST:test/test_feature_library.py::test_not_fitted[generalized_library], TEST:test/test_feature_library.py::test_not_fitted[ode_library], TEST:test/test_feature_library.py::test_not_fitted[pde_library], TEST:test/test_feature_library.py::test_not_fitted[sindypi_library], TEST:test/test_feature_library.py::test_output_shape[custom_library-12], TEST:test/test_feature_library.py::test_output_shape[custom_library_bias-13], TEST:test/test_feature_library.py::test_output_shape[generalized_library-76], TEST:test/test_feature_library.py::test_output_shape[ode_library-9], TEST:test/test_feature_library.py::test_output_shape[sindypi_library-39], TEST:test/test_optimizers/test_optimizers.py::test_remove_and_decrement, TEST:test/utils/test_axes.py::test_determine_adv_broadcasting, TEST:test/utils/test_axes.py::test_insert_AxisMapping, TEST:test/utils/test_axes.py::test_insert_existing_AxisMapping, TEST:test/utils/test_axes.py::test_insert_misordered_AxisMapping, TEST:test/utils/test_axes.py::test_insert_multiple_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_all_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_misordered_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_multiple_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_twisted_AxisMapping, TEST:test/utils/test_axes.py::test_replace_ellipsis, TEST:test/utils/test_axes.py::test_standardize_bool_indexer, TEST:test/utils/test_axes.py::test_strip_ellipsis.

## AUDIT FINDING: public API symbols not mapped to any capability row

Public non-export API records: 729; mapped to ≥1 FEATURE_MATRIX row: 609; **unmapped: 120** (13 defined in pysindy, 107 inherited). Mapping is by cited line range, by name plus class, or by inheritance (see `capability_link_method`). Rows were not added; these are candidates for FEATURE_MATRIX corrections.

### Unmapped symbols defined in pysindy

- `API:pysindy.differentiation` (module, package, v2.1.0:pysindy/differentiation/__init__.py)
- `API:pysindy.optimizers.base.NFeat` (constant, module, v2.1.0:pysindy/optimizers/base.py:L25)
- `API:pysindy.optimizers.base.NTarget` (constant, module, v2.1.0:pysindy/optimizers/base.py:L26)
- `API:pysindy.optimizers.ssr.Cols` (constant, module, v2.1.0:pysindy/optimizers/ssr.py:L12)
- `API:pysindy.optimizers.ssr.Features` (constant, module, v2.1.0:pysindy/optimizers/ssr.py:L14)
- `API:pysindy.optimizers.ssr.Float2D` (constant, module, v2.1.0:pysindy/optimizers/ssr.py:L13)
- `API:pysindy.optimizers.ssr.Rows` (constant, module, v2.1.0:pysindy/optimizers/ssr.py:L11)
- `API:pysindy.optimizers.ssr.Samples` (constant, module, v2.1.0:pysindy/optimizers/ssr.py:L16)
- `API:pysindy.optimizers.ssr.Targets` (constant, module, v2.1.0:pysindy/optimizers/ssr.py:L15)
- `API:pysindy.optimizers.stable_linear_sr3.cvxpy_flag` (constant, module, v2.1.0:pysindy/optimizers/stable_linear_sr3.py:L11)
- `API:pysindy.optimizers.trapping_sr3.Q_Arr` (constant, module, v2.1.0:pysindy/optimizers/trapping_sr3.py:L960)
- `API:pysindy.optimizers.trapping_sr3.TwoOrFourD` (constant, module, v2.1.0:pysindy/optimizers/trapping_sr3.py:L926)
- `API:pysindy.utils.base.T_DEFAULT` (constant, module, v2.1.0:pysindy/utils/base.py:L20)

### Unmapped inherited symbols, grouped by member name

- `get_feature_names_out` from `ext:sklearn`: 1 classes (PolynomialLibrary)
- `get_metadata_routing` from `ext:sklearn`: 33 classes (BaseDifferentiation, BaseFeatureLibrary, BaseOptimizer, ConcatLibrary, ConstrainedSR3, CustomLibrary, DiscreteSINDy, EnsembleOptimizer, FROLS, FiniteDifference, FourierLibrary, GeneralizedLibrary, MIOSR, PDELibrary, ParameterizedLibrary, PolynomialLibrary, SBR, SINDy, SINDyDerivative, SINDyEstimator, SINDyModel, SINDyPI, SINDyPILibrary, SR3, SSR, STLSQ, SmoothedFiniteDifference, SpectralDerivative, StableLinearSR3, TensoredLibrary, TrappingSR3, WeakPDELibrary, WrappedOptimizer)
- `set_fit_request` from `ext:sklearn-metadata-routing`: 28 classes (BaseFeatureLibrary, BaseOptimizer, ConcatLibrary, ConstrainedSR3, CustomLibrary, DiscreteSINDy, EnsembleOptimizer, FROLS, FourierLibrary, GeneralizedLibrary, MIOSR, PDELibrary, ParameterizedLibrary, PolynomialLibrary, SBR, SINDy, SINDyEstimator, SINDyModel, SINDyPI, SINDyPILibrary, SR3, SSR, STLSQ, StableLinearSR3, TensoredLibrary, TrappingSR3, WeakPDELibrary, WrappedOptimizer)
- `set_output` from `ext:sklearn`: 12 classes (BaseFeatureLibrary, ConcatLibrary, CustomLibrary, FourierLibrary, GeneralizedLibrary, PDELibrary, ParameterizedLibrary, PolynomialLibrary, SINDyPILibrary, SampleConcatter, TensoredLibrary, WeakPDELibrary)
- `set_predict_request` from `ext:sklearn-metadata-routing`: 5 classes (DiscreteSINDy, SINDy, SINDyEstimator, SINDyModel, WrappedOptimizer)
- `set_score_request` from `ext:sklearn-metadata-routing`: 17 classes (BaseOptimizer, ConstrainedSR3, DiscreteSINDy, EnsembleOptimizer, FROLS, MIOSR, SBR, SINDy, SINDyEstimator, SINDyModel, SINDyPI, SR3, SSR, STLSQ, StableLinearSR3, TrappingSR3, WrappedOptimizer)
- `set_transform_request` from `ext:sklearn-metadata-routing`: 11 classes (BaseFeatureLibrary, ConcatLibrary, CustomLibrary, FourierLibrary, GeneralizedLibrary, PDELibrary, ParameterizedLibrary, PolynomialLibrary, SINDyPILibrary, TensoredLibrary, WeakPDELibrary)

## Static vs runtime API cross-check (reference env)

17 class-body annotations without a value are instance attributes and are absent from the class at runtime by construction (`annotation-only`). 0 other records whose runtime check is not a plain match:


Package namespaces (public pysindy objects bound at runtime vs statically):

- `API:pysindy.differentiation`: runtime-only ['base', 'finite_difference', 'sindy_derivative', 'smoothed_finite_difference', 'spectral_derivative'] (implicit submodule attributes set by import), static-only []
- `API:pysindy.feature_library`: runtime-only ['custom_library', 'fourier_library', 'generalized_library', 'parameterized_library', 'pde_library', 'polynomial_library', 'sindy_pi_library', 'weak_pde_library'] (implicit submodule attributes set by import), static-only []
- `API:pysindy.optimizers`: runtime-only ['base', 'frols', 'miosr', 'sbr', 'sindy_pi', 'sr3', 'ssr', 'stable_linear_sr3', 'stlsq', 'trapping_sr3', 'wrapped_optimizer'] (implicit submodule attributes set by import), static-only []
- `API:pysindy.utils`: runtime-only ['base', 'odes'] (implicit submodule attributes set by import), static-only []

Classes with pysindy-owned members present at runtime but absent statically:

- `API:pysindy._core._BaseSINDy`: ['set_fit_request', 'set_predict_request', 'set_score_request']

## Matrix location references that did not resolve

0: none.

## Historical evidence scope

- git log --all --no-merges (all local refs: main, 33 other remote-tracking branches, tags) = 1993 non-merge commits; subject+body matched by '\\b(fix\\w*|bug\\w*|regression\\w*|wrong\\w*|incorrect\\w*|broken|breaks?|erroneous\\w*|mistake\\w*|hotfix\\w*|nan|overflow\\w*|typo\\w*)\\b'; plus every commit cited in docs/reference/audit/tests_examples_history.md section 5.2.
- Commits scanned: 1993; records: 491; audit SHAs: 110 (unresolved: none).
- Records touching numerics: 303; silent-numerical candidates: 42; linked to a capability: 191.
- Unavailable sources: GitHub issues and pull-request discussions (not fetched; no network used); GitHub release notes (not fetched; no in-tree CHANGELOG at the reference tag); external example repositories in examples/external.yml.

