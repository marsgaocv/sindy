## 7. What remains pending

**Functionality gaps (refused with actionable errors; EXCLUSIONS.md rows exist)**
- Composite field libraries: a `PDELibrary`/`WeakPDELibrary` inside `GeneralizedLibrary`, `+`, `*`,
  `ConcatLibrary`, `TensoredLibrary` or `DiscreteSINDy` (PDE-01/PDE-08 with LIB-05); the 3 category-b
  replay failures.
- Field models: PDE forecasting (method of lines), `sindy.save` of field models, controls with
  fields (LIB-17 on fields), `sample_weight=` with fields, curvilinear or per-trajectory grids, NaN
  fields, periodic wrap of weak windows.
- Selection: `tune=True` with fields or weak libraries, with `mode` other than `shared`, with
  `sample_weight=`/`x_dot=`, or for `DiscreteSINDy` through `sindy.fit`; wall-time budgets.
- Forecasting: `DirectForecaster` with controls and its equal-budget comparison (PR-11),
  serialization of `HistoryModel`/`DirectForecaster`/baselines/`model.selection` (PR-17, M6
  models), DMD and reservoir baselines (PR-26), history/context forecasting on irregular grids.
- Plan-deferred: general missing-data inference (PR-31; EXCLUSIONS row since the M7-R4 regeneration).

**Adapter-only and omitted families (decisions to revisit after M7, FEATURE_MATRIX §17 Q-05/06/07/10)**
- SINDy-PI and implicit libraries (IMP-*), inequality-constrained SR3 (OPT-18), Trapping /
  StableLinear / MIOSR / SBR (OPT-19..26), SSR and FROLS (OPT-23/24), spline / TV / Kalman
  derivatives (DIF-14..17), deeptime (INT-08/09).

**Evidence and accounting**
- OPT-16: the relaxed SR3 iterate (`coef_full_`) is exposed neither natively nor by compat; expose
  it or narrow the row (M7-R20).
- Apply the M7 link-validation corrections (26 wrong, 24 missing links;
  `research/upstream/test_link_validation_m7.jsonl`) to `test_link_overrides.jsonl` and re-render
  EXCLUSIONS.md; 151 heuristic-only, never-validated tests remain unread (219 − 68).
- 17 upstream tests need an environment the replay lacks (nbformat, cvxpy, derivative, jax);
  22 are upstream skips or failing notebooks; neither is evidence either way.
- FEATURE_MATRIX.md footer still carries the M1 placeholder text (kept as history below the M4/M5
  status notes); an M6/M7 status note is not written yet.

**Contracts and freeze (docs/contracts/CONTRACT_TESTS.md)**
- Untestable-by-construction clauses: C6 float32 rollout on request (no option exists), C9 devices
  (no `device=` argument), C9 missing-extra error (no extras declared).
- Contract text: amended in CONTRACTS v0.5 (D-0031).
- Numerical-equivalence criteria and failure handling "stated in one place" (M7 workstream 5) are
  not part of this audit.

**Measurements not yet taken**
- Performance and memory baselines: the standard profile was taken at the freeze
  (results/reports/m7_perf_baseline.md); the repeated-baseline noise runs and a quiet-host rerun
  are open (M7 review M7-R9).
- Release checklist §10.3 (isolated installs, platform matrix, notebooks, migration table) is M10
  scope.
