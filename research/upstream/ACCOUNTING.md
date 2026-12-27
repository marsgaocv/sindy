# Upstream inventory accounting (MASTER_PLAN 4.1 C)

Regenerate: `python research/upstream/inventory.py --upstream /home/mars/sindy_upstream/pysindy --ref v2.1.0 --out research/upstream/`

Accounting = classified unique in-scope IDs / enumerated unique IDs. A record is *classified* when its category-specific classification field holds an allowed value. This establishes completeness relative to the declared inventory, not proof that every upstream behaviour is known.

| Inventory | Classification field | Numerator | Denominator | Accounting | Duplicates | Unclassified IDs | What 100% means |
|---|---|---:|---:|---:|---:|---|---|
| files.jsonl | `role` | 261 | 261 | 100.0% | 0 | none | tautological: classify_file() always returns a role (fallback `other`); substantive: the ID set equals `git ls-tree -r` of the tag |
| api.jsonl | `visibility` | 1039 | 1039 | 100.0% | 0 | none | tautological: visibility is derived from the name; substantive: static scan cross-checked against runtime imports (section below) and every public symbol maps to a capability row |
| capabilities.jsonl | `disposition` | 171 | 171 | 100.0% | 0 | none | substantive for the vocabulary (curated cells checked by matrix_checks), but the denominator is the curated row list (capability_rows.jsonl), not an independent enumeration |
| tests.jsonl | `replay_strategy` | 671 | 671 | 100.0% | 0 | none | tautological: replay_strategy() always returns a value; substantive: the ID set equals `pytest --collect-only` and the saved junit files |
| examples.jsonl | `classification` | 40 | 40 | 100.0% | 0 | none | tautological: a classification string is always written; substantive: the index equals every `.py`/`.ipynb` outside pysindy/ and test/ at the tag |
| regressions.jsonl | `touches_numerics` | 491 | 491 | 100.0% | 0 | none | tautological: touches_numerics is a boolean by construction; the record set is a regex scan plus curated SHAs, not a complete bug census |
| release_deltas.jsonl | `change` | 354 | 354 | 100.0% | 0 | none | tautological: change is one of three values by construction |
| github_issues.jsonl | `priority_class` | 227 | 227 | 100.0% | 0 | none | tautological: priority_class is always assigned; the record set is a filtered snapshot |

**Read the 100% figures with the last column.** Most classification fields are populated by construction, so their 100% only shows that no record was dropped or duplicated. The substantive evidence is the reconciliation of each ID set with an independent enumeration (below). Files that fell through to the `other`/`unclassified-remainder` bucket: 0 (none).

**Placeholder fields.** Every capability record has `owner: "candidate"` and `candidate_entry_point: null`; both are placeholders pending M3 (they are filled once the M2 contracts are frozen) and are marked in each record's `placeholders` field. `implementation_status` is `pending` for all rows by design.

## Cross-inventory reconciliation

- Capability rows are curated in `research/upstream/capability_rows.jsonl` (171 upstream + 31 plan-requirement rows). `FEATURE_MATRIX.md` row tables and section 16 counts are rendered from it between GENERATED markers, and the section 16 consistency checks run in `matrix_checks()` (regeneration fails on any violation; tests in `tests/upstream/test_matrix.py`).
- Capability source rows (upstream): 171; capabilities.jsonl records: 171; missing from jsonl: none; orphans in jsonl: none. Plan-only PR-xx rows are outside the upstream denominator and are not in capabilities.jsonl.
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
| unchanged replay via import bridge | 1 |
| adapted (module shim) | 342 |
| adapted assertion | 34 |
| skip-preserved | 14 |
| intentional exclusion | 102 |
| reference-only | 178 |

Strategy rules (first match): an upstream skip without `skipif` is `skip-preserved`; a primary capability that is omitted or deferred is `intentional exclusion`; a benchmark-only primary is `reference-only`; a test body that uses private helpers, private attributes or AxesArray metadata is `adapted assertion`; a test whose module imports a blocking symbol at module level, or that requests a fixture needing one, is `adapted (module shim)` (assertions and inputs unchanged, but a documented shim must supply or stub the symbol; never upstream); everything else is `unchanged replay via import bridge`. Manual link corrections: `research/upstream/test_link_overrides.jsonl` (21 tests).

### Module-level replay feasibility (review M-1)

An import *blocks* unchanged replay when it is a private upstream symbol, a pysindy symbol whose capability rows are all omitted, deferred or benchmark-only, or a heavy extra outside the candidate environment (cvxpy, deeptime, derivative, gurobipy, jax, numpyro).

| Test module | Blocking module-level imports | Fixtures needing a shim |
|---|---|---|
| `test/conftest.py` | jax (heavy extra outside the candidate environment: JAX (SBR/numpyro backend)); pysindy.utils.odes.logistic_map (capability UTL-18 is benchmark-only); pysindy.utils.odes.logistic_map_control (capability UTL-18 is benchmark-only); pysindy.utils.odes.logistic_map_multicontrol (capability UTL-18 is benchmark-only); pysindy.utils.odes.lorenz (capability UTL-14 is benchmark-only); pysindy.utils.odes.lorenz_control (capability UTL-14 is benchmark-only) | data_discrete_time, data_discrete_time_c, data_discrete_time_c_multivariable, data_discrete_time_multiple_trajectories, data_discrete_time_multiple_trajectories_c, data_lorenz, data_lorenz_c_1d, data_lorenz_c_2d, data_multiple_trajectories, pde_library, set_jax_pcc_env, sindypi_library |
| `test/test_differentiation.py` | derivative.dxdt (heavy extra outside the candidate environment: derivative (SINDyDerivative backend)) | none |
| `test/test_feature_library.py` | pysindy.feature_library.SINDyPILibrary (capability IMP-01 is intentionally omitted) | none |
| `test/test_notebooks.py` | none | none |
| `test/test_optimizers/test_optimizers.py` | cvxpy (heavy extra outside the candidate environment: cvxpy (constrained solvers)); pysindy.feature_library.SINDyPILibrary (capability IMP-01 is intentionally omitted); pysindy.optimizers.SBR (capability OPT-26 is benchmark-only); pysindy.optimizers.StableLinearSR3 (capability OPT-19 is benchmark-only); pysindy.optimizers.TrappingSR3 (capability OPT-20,OPT-21,OPT-22 is benchmark-only); pysindy.optimizers.base._normalize_features (private upstream symbol); pysindy.optimizers.ssr._ind_inflection (private upstream symbol); pysindy.optimizers.stlsq._remove_and_decrement (private upstream symbol); pysindy.utils.supports_multiple_targets (capability UTL-12 is intentionally omitted); pysindy.utils.odes.enzyme (capability UTL-16 is benchmark-only) | none |
| `test/test_optimizers/test_trapping.py` | pysindy.TrappingSR3 (capability OPT-20,OPT-21,OPT-22 is benchmark-only); pysindy.optimizers.trapping_sr3._antisymm_double_constraint (private upstream symbol); pysindy.optimizers.trapping_sr3._antisymm_triple_constraints (private upstream symbol); pysindy.optimizers.trapping_sr3._make_constraints (private upstream symbol) | none |
| `test/test_optimizers_complexity.py` | none | none |
| `test/test_pysindy.py` | pysindy._core (private upstream symbol) | none |
| `test/test_scikit_time.py` | pysindy.deeptime.SINDyEstimator (capability INT-08 is intentionally omitted); pysindy.deeptime.SINDyModel (capability INT-09 is intentionally omitted) | none |
| `test/test_sindyc.py` | none | none |
| `test/utils/test_axes.py` | pysindy.utils._axes (private upstream symbol); pysindy.utils._axes._AxisMapping (private upstream symbol); pysindy.utils._axes.AxesWarning (private upstream symbol) | none |
| `test/utils/test_odes.py` | pysindy.utils.odes.bacterial (capability UTL-16 is benchmark-only); pysindy.utils.odes.burgers_galerkin (capability UTL-15 is benchmark-only); pysindy.utils.odes.cubic_damped_SHO (capability UTL-13 is benchmark-only); pysindy.utils.odes.cubic_oscillator (capability UTL-13 is benchmark-only); pysindy.utils.odes.double_pendulum (capability UTL-17 is benchmark-only); pysindy.utils.odes.duffing (capability UTL-13 is benchmark-only); pysindy.utils.odes.enzyme (capability UTL-16 is benchmark-only); pysindy.utils.odes.hopf (capability UTL-13 is benchmark-only); pysindy.utils.odes.kinematic_commonroad (capability UTL-17 is benchmark-only); pysindy.utils.odes.linear_3D (capability UTL-13 is benchmark-only); pysindy.utils.odes.linear_damped_SHO (capability UTL-13 is benchmark-only); pysindy.utils.odes.lorenz (capability UTL-14 is benchmark-only); pysindy.utils.odes.lorenz_control (capability UTL-14 is benchmark-only); pysindy.utils.odes.lotka (capability UTL-13 is benchmark-only); pysindy.utils.odes.meanfield (capability UTL-15 is benchmark-only); pysindy.utils.odes.mhd (capability UTL-15 is benchmark-only); pysindy.utils.odes.oscillator (capability UTL-15 is benchmark-only); pysindy.utils.odes.pendulum_on_cart (capability UTL-17 is benchmark-only); pysindy.utils.odes.rossler (capability UTL-13 is benchmark-only); pysindy.utils.odes.van_der_pol (capability UTL-13 is benchmark-only); pysindy.utils.odes.yeast (capability UTL-16 is benchmark-only) | none |
| `test/utils/test_utils.py` | pysindy.utils.validate_control_variables (capability UTL-08 is intentionally omitted) | none |

Of the 342 `adapted (module shim)` tests, 299 are blocked by their own module's imports and 43 only by conftest fixtures (uses logistic_map_control: 8, uses logistic_map_multicontrol: 4, uses lorenz: 3, uses lorenz_control: 28). Each module's blocking imports are recorded per test in `module_blocking_imports`, and the fixtures in `blocked_fixtures`.

**Suite-level conftest shim.** `test/conftest.py` is imported for every test module. Its module-level imports block: jax (heavy extra outside the candidate environment: JAX (SBR/numpyro backend)); pysindy.utils.odes.logistic_map (capability UTL-18 is benchmark-only); pysindy.utils.odes.logistic_map_control (capability UTL-18 is benchmark-only); pysindy.utils.odes.logistic_map_multicontrol (capability UTL-18 is benchmark-only); pysindy.utils.odes.lorenz (capability UTL-14 is benchmark-only); pysindy.utils.odes.lorenz_control (capability UTL-14 is benchmark-only); and it calls jax at import time. A single documented suite shim (stub `jax.config`, resolve the example ODEs from the SINDy-Bench registry rather than upstream) is therefore needed before *any* upstream test can be collected against the candidate. Tests that request a fixture which uses one of these symbols are counted as `adapted (module shim)`. The remaining 1 `unchanged replay via import bridge` tests consume nothing from that shim; under the strictest reading (any collection shim at all disqualifies a test) the unchanged count is 0.

Test → capability link methods (heuristic; per test the set of methods used): manual-override=12, manual-override+symbol-overlap=9, matrix-cites-test-location+symbol-overlap=19, module-default=34, module-default+symbol-overlap=9, none=1, symbol-overlap=575, via-example=12

### Capability dispositions (plan vocabulary)

| Disposition | Rows |
|---|---:|
| native | 97 |
| compatibility adapter | 5 |
| benchmark-only | 34 |
| deferred | 3 |
| intentionally omitted | 32 |

Implementation status: {'pending': 171}. Native coverage at M1 is 0 by design.

### Example workflows actually executed

**Only 3 of 11 executed upstream example workflows pass** at the reference tag (notebook tier, run 20261226-163340): passed examples/1_feature_overview/example.py, examples/tutorial_1/example.py, examples/tutorial_2/example.py; failed examples/10_PDEFIND_examples.ipynb, examples/11_SSR_FROLS_examples.ipynb, examples/12_weakform_SINDy_examples.ipynb, examples/13_ensembling.ipynb, examples/15_pysindy_lectures.ipynb, examples/4_scikit_learn_compatibility.ipynb, examples/6_deeptime_compatibility.ipynb, examples/9_sindypi_with_sympy.ipynb; skipped upstream and never executed examples/5_differentiation/example.py. No PDE-FIND or weak-form workflow passes, so representative-case coverage of PDE and weak-form examples is weak (review m-6). examples.jsonl indexes 40 records by kind: asv-benchmark 2, build-config 1, data-generator 4, data-reader 1, external 8, helper-module 2, mock-data 3, notebook 13, package-marker 1, publishing-tool 1, script 4.

## Capability rows with no linked upstream test

53 rows (12 of them main-only, which v2.1.0 tests cannot cover). Allowed, but listed: CTL-02, CTL-03, DAT-02, DAT-03, DAT-05, DAT-09, DAT-M1, DAT-M2, DIA-01, DIF-04, DSC-03, IMP-M1, INT-01, INT-02, INT-04, INT-05, INT-06, INT-07, INT-10, INT-11, INT-13, INT-14, LIB-02, LIB-06, LIB-09, LIB-10, LIB-M1, MOD-09, MOD-10, MOD-11, MOD-M1, OPT-02, OPT-04, OPT-05, OPT-16, OPT-M1, PDE-07, PDE-12, PDE-M1, PDE-M2, PDE-M3, PDE-M4, PDE-M5, UTL-02, UTL-03, UTL-04, UTL-05, UTL-06, UTL-07, UTL-10, UTL-18, UTL-20, UTL-M1.

Rows with no linked example: 72: CTL-02, CTL-03, DAT-02, DAT-03, DAT-05, DAT-09, DAT-M1, DAT-M2, DIA-01, DIF-01, DIF-04, DIF-06, DSC-01, DSC-02, DSC-03, DSC-04, DSC-05, IMP-M1, INT-01, INT-02, INT-04, INT-05, INT-06, INT-07, INT-09, INT-10, INT-11, INT-13, INT-14, LIB-01, LIB-02, LIB-06, LIB-09, LIB-10, LIB-11, LIB-12, LIB-M1, MOD-06, MOD-09, MOD-10, MOD-11, MOD-M1, OPT-02, OPT-04, OPT-05, OPT-10, OPT-16, OPT-27, OPT-M1, PDE-07, PDE-12, PDE-M1, PDE-M2, PDE-M3, PDE-M4, PDE-M5, PRT-03, UTL-02, UTL-03, UTL-04, UTL-05, UTL-06, UTL-07, UTL-08, UTL-09, UTL-10, UTL-11, UTL-12, UTL-17, UTL-18, UTL-20, UTL-M1.

## Tests with no capability link

1 tests: TEST:test/test_notebooks.py::test_external[external_notebook0].

Tests linked only by the module-default fallback (34), i.e. no symbol overlap with any row: TEST:test/test_feature_library.py::test_change_in_data_shape[custom_library], TEST:test/test_feature_library.py::test_change_in_data_shape[custom_library_bias], TEST:test/test_feature_library.py::test_change_in_data_shape[generalized_library], TEST:test/test_feature_library.py::test_change_in_data_shape[ode_library], TEST:test/test_feature_library.py::test_change_in_data_shape[pde_library], TEST:test/test_feature_library.py::test_change_in_data_shape[sindypi_library], TEST:test/test_feature_library.py::test_get_feature_names[custom_library], TEST:test/test_feature_library.py::test_get_feature_names[custom_library_bias], TEST:test/test_feature_library.py::test_get_feature_names[generalized_library], TEST:test/test_feature_library.py::test_get_feature_names[ode_library], TEST:test/test_feature_library.py::test_get_feature_names[sindypi_library], TEST:test/test_feature_library.py::test_not_fitted[custom_library], TEST:test/test_feature_library.py::test_not_fitted[generalized_library], TEST:test/test_feature_library.py::test_not_fitted[ode_library], TEST:test/test_feature_library.py::test_not_fitted[pde_library], TEST:test/test_feature_library.py::test_not_fitted[sindypi_library], TEST:test/test_feature_library.py::test_output_shape[custom_library-12], TEST:test/test_feature_library.py::test_output_shape[custom_library_bias-13], TEST:test/test_feature_library.py::test_output_shape[generalized_library-76], TEST:test/test_feature_library.py::test_output_shape[ode_library-9], TEST:test/test_feature_library.py::test_output_shape[sindypi_library-39], TEST:test/utils/test_axes.py::test_determine_adv_broadcasting, TEST:test/utils/test_axes.py::test_insert_AxisMapping, TEST:test/utils/test_axes.py::test_insert_existing_AxisMapping, TEST:test/utils/test_axes.py::test_insert_misordered_AxisMapping, TEST:test/utils/test_axes.py::test_insert_multiple_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_all_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_misordered_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_multiple_AxisMapping, TEST:test/utils/test_axes.py::test_reduce_twisted_AxisMapping, TEST:test/utils/test_axes.py::test_replace_ellipsis, TEST:test/utils/test_axes.py::test_standardize_bool_indexer, TEST:test/utils/test_axes.py::test_strip_ellipsis.

## AUDIT FINDING: public API symbols not mapped to any capability row

Public non-export API records: 729; mapped to ≥1 FEATURE_MATRIX row: 729; **unmapped: 0** (0 defined in pysindy, 0 inherited). Mapping is by cited line range, by name plus class, or by inheritance (see `capability_link_method`). Rows were not added; these are candidates for FEATURE_MATRIX corrections.

### Unmapped symbols defined in pysindy


### Unmapped inherited symbols, grouped by member name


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

- git log --all --no-merges (all local refs: main, 33 other remote-tracking branches, tags) = 1993 non-merge commits; subject+body matched by '\\b(fix\\w*|bug\\w*|regression\\w*|wrong\\w*|incorrect\\w*|broken|breaks?|erroneous\\w*|mistake\\w*|hotfix\\w*|nan|overflow\\w*|typo\\w*)\\b'; plus every commit cited in docs/reference/audit/tests_examples_history.md section 5.2, plus every commit that an annotated-tag release note's fix line links to (release_notes/).
- Commits scanned: 1993; records: 491; audit SHAs: 110 (unresolved: none).
- Records touching numerics: 303; silent-numerical candidates: 42; linked to a capability: 191.
- Release notes: 6 annotated tag messages saved in `research/upstream/release_notes/` (v2.0.0-rc1: 0 fix lines, 1.7.1: 1 fix lines, v2.0.0-rc2: 0 fix lines, v2.0.0-rc3: 0 fix lines, v2.0.0: 0 fix lines, v2.1.0: 2 fix lines). Fix-line links: 1.7.1 'Bug fix - compatability with scikit-learn version ~= 1.0' -> 04a8374 (manual: the only sklearn-compatibility commit in v1.7..1.7.1 ('Fix _preprocess_data import from sklearn')); v2.1.0 'fix: Flatten libraries when tensoring a `TensorLibrary`' -> 0d5f6cf (subject similarity 0.95); v2.1.0 'fix: Support scikit-learn >=1.8 (#670)' -> f37390a (PR/issue number #670). Regression records carrying a release-note reference: 3.
- GitHub (read-only, unauthenticated REST snapshot, User-Agent `sindy-audit`, retrieved 2026-12-27T01:40:58+00:00; HTTP 200; last page 7 (39 items)): 639 issues and pull requests saved under `research/upstream/github/` with the exact queries in `manifest.json`. Issue numbers absent from the snapshot (deleted, transferred or converted to discussions): 80; referenced by a regression commit but absent: none.
- Regression records linked to a GitHub issue or PR: 352 of 491, of which 158 by a non-bulk link (via `#N` in the commit message, the merging pull request, or that PR's 'fixes #N'); linked to a `bug`-labelled item: 13; silent-numerical candidates with a GitHub link: 33 of 42 (17 non-bulk). Commits of the sparsereg ancestry are not linked (their `#N` refer to another repository).
- github_issues.jsonl: 227 closed bug-indicating issues, merged bug-indicating PRs (label `bug` or a bug word in the title) and items referenced by regression commits; priority classes: silent-numerical 58, boundary 16, other 153.
- Links through bulk merges (> 20 commits) are labelled weak: 194 regression records have only weak GitHub links.
- **AUDIT FINDING: bug reports with no traceable fix commit.** 113 selected GitHub items (107 issues) link to no regression record, so no fix commit names them; 46 carry a silent-numerical signal and 11 a boundary signal (heuristic keyword classes). `bug`-labelled ones: #94, #100, #107, #115, #124, #125, #137, #148, #150, #155, #158, #164, #169, #431, #472. They are the backlog for regression-fixture review before the matching capabilities are verified.
- Unavailable sources: GitHub issue and pull-request comment threads, review comments and timelines (only issue/PR metadata and opening bodies were fetched; see github/manifest.json); GitHub Releases pages beyond the annotated tag messages (the tag messages are saved in release_notes/; no in-tree CHANGELOG exists at the reference tag); external example repositories in examples/external.yml (not fetched).


## Upstream test-count reconciliation (659 vs 671), 2026-12-27
The two figures count different collections; neither is a discrepancy.
- **671** = every test case in `tests.jsonl` (unique IDs, no duplicates).
- **659** = the upstream default tier. Upstream `pyproject.toml:94` sets `addopts = '-m "not slow and not notebooks"'`;
  junit `results/reference/upstream-tests-20261226-162126.xml` has tests=659, failures=0, skipped=13 (646 passed).
- **12** = the slow/notebook tier, run separately with the markers enabled; junit
  `upstream-tests-20261226-163340.xml` has tests=12, failures=8, skipped=1 (3 passed). All 12 are in
  `test/test_notebooks.py` (8 `slow` notebook tests, 4 `notebooks` script tests).
- `test/test_notebooks.py` has 13 entries in total: the 13th, `test_external[external_notebook0]`, carries
  no marker, so it is collected in the default tier and skipped (empty parameter set).
- Totals: 646 + 3 = 649 passed, 13 + 1 = 14 skipped, 8 failed; 649 + 14 + 8 = 671.
