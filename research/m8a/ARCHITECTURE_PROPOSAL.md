# M8a follow-up: can the package shrink to about 4,000–5,000 SLOC?

Status: analysis only. No source, test, bench, harness or docs file was changed. Written 2026-12-28 against
`src/sindy` at HEAD `800265b18`. `src/` has no changes since the M7/A5 complexity report at `985641b70f`.
I re-measured every per-function count below with the project's own rule from
`sindy-bench/tools/code_counts.py`: SLOC counts non-blank, non-comment lines and excludes docstrings. Scratch
outputs are in `/tmp/claude-1038/s/872701439633/scratchpad/arch/`.

**Short answer.** If functionality, the frozen public API and the class-1 bitwise guarantee are all kept, the
shipped package can come down from **6,477 to about 5,850–6,100 SLOC**, a cut of 6–10%. That is not 4,000–5,000.
There are only two ways to reach that range:

- **Move the compat layer out of the shipped package.** It is 1,231 SLOC and part of the frozen API. With it moved,
  the shipped size would be about 4,700–4,900 SLOC.
- **Drop functionality.** Even dropping every candidate listed in §3.3 does not reach 5,000 while compat stays in
  the package.

Squeezing more lines (joining lines, removing validation or diagnostics) would game the metric at the cost of
readability and the safeguards. I do not recommend it.

---

## 1. Current architecture and data flow

### 1.1 Modules (measured)

The SLOC and cyclomatic-complexity (cc) figures are from `results/m8a/A5/eval/g3_complexity.md`. Each figure was
re-checked per function.

| module | SLOC | cc_sum | cc_max (function) | fan-in / fan-out | responsibility |
|---|---:|---:|---|---|---|
| `select.py` | 1,060 | 462 | 82 (`tune`); 55 (`_tune_map`) | 3 / 6 | Splits, candidate pool, validation criteria, selection rule, refit, context tuning |
| `model.py` | 827 | 401 | 39 (`_fit_rows`) | 7 / 8 | Input normalisation, `_Model` base, `SINDy`, `DiscreteSINDy`, `sindy.fit` |
| `optimizers.py` | 767 | 284 | 47 (`_stlsq`) | 7 / 1 | STLSQ, SR3, ConstrainedSR3 (KKT and feasibility/blow-up checks), Lasso, certified solves |
| `forecasting.py` | 505 | 207 | 27 (`_one_context`) | 3 / 6 | Delay models (History, Direct), context forecast and result types |
| `pde.py` | 442 | 236 | 26 (`fit_fields`) | 4 / 4 | `Grid`, spatial derivatives, `PDELibrary`, field fit/predict/score glue |
| `libraries.py` | 335 | 175 | 10 | 8 / 1 | Polynomial, Fourier, Custom, Function, Concat, Subset, Tensor, `from_params` |
| `weak.py` | 276 | 109 | 22 (`weak_rows`) | 2 / 2 | Test functions, moment-corrected quadrature, byte-bounded cache, `WeakPDELibrary` |
| `simulate.py` | 210 | 79 | 18 (`iterate`) | 4 / 0 | `simulate` (adaptive with guards, rk4), `rk4_batch`, `iterate`, status types |
| `ensemble.py` | 204 | 100 | 19 | 3 / 1 | Bagging and library ensembles (`fit`, `fit_blocks`, `fit_group`) |
| `differentiation.py` | 201 | 75 | 11 | 6 / 1 | Fornberg finite differences, smoothed finite differences, Savitzky–Golay |
| `io.py` | 126 | 52 | 15 | 1 / 5 | JSON save/load of fitted ODE models |
| `_validate.py` | 97 | 51 | 16 | 8 / 0 | Boundary validation |
| `controls.py` | 92 | 44 | 16 | 2 / 0 | Control interpolation and zero-order hold |
| `baselines.py` | 72 | 25 | 7 | 1 / 2 | Persistence, LinearAR |
| `__init__.py` | 32 | 0 | – | 0 / 13 | Re-exports |
| **core** | **5,246** | 2,300 | 82 | | |
| `compat/pysindy.py` | 1,231 | 531 | 26 | 0 / 9 | PySINDy-2.1.0-shaped layer, used for replayed upstream tests |
| **shipped** | **6,477** | 2,831 | | | |

### 1.2 Data flow

```
fit:   x, dt|t, u, x_dot ─► model._trajectories/_times/_controls/_weights   (validation, per trajectory)
       ─► targets per trajectory: differentiation.apply | next state | weak_rows | delay_windows
       ─► Θ = library.transform([x,u]) | PDELibrary.transform_field | weak integrals
       ─► _Model._fit_rows: mode dispatch (shared | independent | shared_support), weights
       ─► optimizer.fit | fit_blocks (Ensemble) | fit_group (STLSQ/Ensemble) ─► Result(coef, support, SolverStatus)
       ─► FitStatus + _fit dict ─► predict / rhs (active terms only) / forecast (simulate, rk4_batch, iterate)
tune:  select.tune ─► split (purge, sealed tail) ─► candidate_pool (train rows only) ─► evaluate
       (SINDy fits, _unit_scores via vectorised _rk4_paths) ─► select (1-SE / tolerance) ─► refit
ctx:   forecasting.forecast ─► _one_context ─► (tune: select.tune_context ─► tune | _tune_map) ─► model.forecast
```

### 1.3 How much is already unified

Most of the obvious merges already exist:

- **The three trajectory modes.** They share one `_fit_rows` of 67 SLOC.
- **Continuous and discrete models.** They share `_Model` (369 SLOC): fitted attributes, prediction, rhs, display
  and the member logic.
- **The weak library.** It reuses the strong `PDELibrary` (`_strong`) for terms and names, and the PDE term planner
  reuses the ODE libraries.
- **`HistoryModel` and `DirectForecaster`.** They fit through `DiscreteSINDy` (`_DelaySINDy`).
- **The optimizers.** They share the input checks, normalisation, unbiasing and the certified solve.

### 1.4 Remaining redundancy (evidence)

- **Token duplication is low.** With identifiers normalised it is 7.39% of core, about 390 SLOC-equivalent, spread
  thinly. The largest per-module shares are `_validate` 42.7% (the dead `time_step`), `ensemble` 13.3% and
  `libraries` 12.1%.
- **`select.py` duplicates by meaning, not by text.** It shows only 1.6% token duplication, yet `tune` (180 SLOC)
  and `_tune_map` (134) re-implement the same pipeline: pool grid, de-duplication, budget thinning, horizon
  trimming, rollout-error charging, fallback and report.
- **Recurring idioms written out by hand:**
  - 27 hand-written positive-integer checks;
  - 2 `_jsonable` functions;
  - 3 copies of the "is this a PDE library" test;
  - 5 places that build rollout status/failure messages;
  - 4 masked "member-isolated feature evaluation" closures;
  - 4 places that resolve per-trajectory coefficients;
  - hand-written `params()` on about 15 classes, plus 3 `from_params` dispatchers.
- **Dead code:**
  - `_validate.time_step` (24 SLOC, no caller anywhere in src/tests/bench);
  - the first `optimizers._forced_split` (8 SLOC), which a second definition shadows.

### 1.5 The two import cycles

| cycle | edges (lazy edges marked L) | cause |
|---|---|---|
| `ensemble ↔ optimizers` | ensemble → optimizers; optimizers.from_params → ensemble (L) | `from_params` dispatches `"ensemble"` |
| `forecasting ↔ model ↔ pde ↔ select` | model → pde (L, `fit_fields`); pde → model (L, `_times`, `_per_trajectory`, `r2_score`); model → select (L, `fit(tune=True)`); select → model (L, `SINDy`, input helpers); select → forecasting (L, `HistoryModel`, `delay_windows`, `DEFAULT_LAGS`); forecasting → model; forecasting → select (L, the `_tune` hook) | (a) generic input helpers live in `model`; (b) the `sindy.fit(tune=True)` entry point lives in `model`; (c) context tuning for maps lives in `select` but needs the forecasting classes |

### 1.6 What local refactoring achieved (A4)

A4 is a rejected but bitwise-correct refactor of `select`, `optimizers`, `model` and `_validate`
(`research/attempts/m8a-A4.patch`, 1,997 lines). It changed core SLOC from **5,246 to 5,228 (−18)**:

| measure | before | after |
|---|---:|---:|
| cc_max | 82 | 32 |
| functions with cc > 10 | 51 | 47 |
| normalised duplication | 7.39% | 5.80% |

Splitting functions to lower complexity costs lines. SLOC and cc are partly competing targets.

---

## 2. Proposals

**Classes.** C1 means bitwise-preserving, C2 numerically equivalent within tolerance, C3 a behaviour change.

**How SLOC was estimated.** Each estimate comes from SLOC counts of the code to be removed or merged, net of the
helper code added. Every SLOC figure in this section is an estimate.

**Negative-control anchors.** "NC" counts the anchors in `negative_controls_m{4,5,6}.py` and
`replay/run_replay.py` that would need re-anchoring. There are 66 anchors in total; I mapped each to its enclosing
function. Re-anchoring an anchor means rewriting its old/new strings and re-running that negative-control test to
confirm the mutant is still caught. A2 and A3 failed G1 for exactly this reason.

**API constraint.** The frozen API snapshot records each public member's `defined_in`, its bases and its
signature. All Tier-1 proposals therefore change private code only.

### 2.1 Tier 1: public API unchanged, intended as C1

| # | proposal | files | why it is redundant | est. Δ SLOC (net) | complexity effect | class | risk | NC | effort |
|---|---|---|---|---:|---|---|---|---:|---|
| **P1** | Delete dead code: `_validate.time_step`; the shadowed first `_forced_split` (optionally point the single M6.5c test at `_weak_split` and drop the second wrapper too) | `_validate`, `optimizers`, 1 test | No caller (time_step); shadowed definition | **−32 … −34** | `_validate` duplication 42.7% → about 0 | C1 | very low | 0 | <1 h |
| **P2** | One integer/choice validator (`_validate.integer(v, name, lo, msg)`, `choice(...)`) replacing 27 copies of the hand-written integer check and about 10 "must be one of" checks; **messages passed in verbatim** | all core modules, compat | Copy-pasted idiom (2–3 SLOC each → 1) | **−16 … −34** (core), −2 … −4 (compat) | Small cc drop in each `__post_init__` | C1 (messages identical) | low | 0–2 | 2–3 h |
| **P3** | Generic `params()` from dataclass fields plus a per-class `_TYPE` and omit/extra hooks; one registry `from_params` replacing the three dispatchers | `differentiation`, `libraries`, `optimizers`, `ensemble`, `pde`, `weak` (+ a small helper) | About 15 hand-written `params()` (about 60 SLOC) and 3 dispatchers (43 SLOC) | **−28 … −51** | Removes 3 `if kind ==` chains; **breaks the ensemble↔optimizers cycle** (registry) | C1, provided every `params()` dict is identical **including key order** (saved files, `SelectionReport`, `repr`-based pool de-dup keys) | medium (special cases: custom smoother, callable aggregator, Custom library, `_omit_if_none`) | 0 | 3–4 h |
| **P4** | One input-normalisation layer: a `_Data`-like record (xs, times, us, names, cnames, multi), built once and used by `SINDy`/`DiscreteSINDy`, `select._data`, `_DelayForecaster._prepare` (+ `_regular_step` as a check on it) and `forecast()`. Move the generic helpers (`_is_multi`, `_trajectories`, `_per_trajectory`, `_times`, `_controls`, `_weights`; 81 SLOC, zero-sum move) from `model` to `_validate` | `model`, `select`, `forecasting`, `pde` | `_common` ≈ `_prepare`; `_regular_step` (29) re-implements `_times` plus a uniformity check; `select._data` duplicates `_common` | **−43 … −70** | `_times`/`_regular_step` cc 21 and 12 merge; **removes the pde→model and select→model helper edges** | C1 (messages kept) | low–medium | 1–3 (`wrong-dt-1.01`, forecasting fit) | 3–5 h |
| **P5** | One design-row builder: `rows(kind, lib, diff, data, targets)` → (z, y, keep), used by `SINDy.fit/score`, `DiscreteSINDy.fit/score`, `select._rows`, `_scales`, the derivative part of `_unit_scores`, `pde.fit_fields`/`score_fields` (field layout) and `select._map_rows` | `model`, `select`, `pde` | The same loop ("differentiate within the trajectory, finite rows, hstack u, transform") is written 7–9 times | **−43 … −80** | `fit_fields` cc 26 split; fit and score share one path, so they cannot drift (CA-5.15 handling stays explicit) | C1 (same operations, same order) | medium (hot path; `row_cache` in `evaluate` must stay) | 5–8 (`control-lag-1`, `discrete-target-shift`, `weights-ignored`, `swapped-trajectories`, `leaked-boundaries`, 2× pde `fit_fields`) | 4–6 h |
| **P6** | One selection engine. `tune` and `_tune_map` become one pipeline with a small "candidate kind" strategy: build model, threshold-grid rows, validation rollouts. State kind: vectorised RK4. Map kinds: `model.forecast`. Shared steps: pool grid, de-dup, budget thinning, horizon trimming, failure charging, fallback and report | `select` | `_tune_map` (134) re-implements `candidate_pool`, `_unit_scores` rollout scoring, the budget rule and report assembly | **−70 … −110** | Removes the cc-55 function; `tune` (cc 82) shrinks; one report path | C1 only if each kind's per-member error matrix is reduced in its current order (state: Σ/n_members; map: mean per horizon). The shared helper must return per-member errors, never reduce them | **high** (the selection safeguards: purge, sealed tail, fixed reference, failure cap; readability of the strategy) | 3–6 (`leak-pool-thresholds…`, `leak-purge-zero`, `refit-*`, `rollout-failure-charged-zero`) | 6–10 h |
| **P7** | One rollout/status kernel: a shared `_statuses(states, t, max_abs, msgs, unit)` for `simulate`, `_finish`, `rk4_batch`, `iterate`, the `DirectForecaster` status loop and `select._bad_rows`; one masked member-evaluation helper for `_batch_rhs`, the `DiscreteSINDy.forecast` step, the `_DelayForecaster._rollout` step and `select._rhs`; one "drop initial row" helper (`_drop_first`, `_one`, the `_rollout` re-mapping) | `simulate`, `model`, `forecasting`, `select` | 5 copies of status/message construction, 4 copies of masked evaluation | **−40 … −65** | `iterate` (cc 18) and `rk4_batch` share a march loop | C1 (messages identical; `rk4` single-member path left alone, see §4) | medium (hot loops; member isolation) | 2–4 (`batch-member-swap`, `forecast-includes-last-observation`, `batch-nan-unmasked`) | 3–5 h |
| **P8** | One per-trajectory coefficient resolver (`_coef_index`) for `_coef_for`, `_members`, `_score_member`, `_predict`, `predict_fields`, `equations`/`print` | `model`, `pde` | `coef.ndim == 3` handling and its error messages are repeated 6 times | **−15 … −25** | Several small cc drops | C1 | low | 0–1 | 2 h |
| **P9** | Serialisation helpers: dataclass-based `as_dict` (RolloutStatus, Segment, Fold, Latency, FitStatus core) and one `_jsonable(nonfinite=None\|"repr")` | `select`, `io`, `simulate`, `forecasting`, `model`, `optimizers` | Two `_jsonable` (30 SLOC) differ only in non-finite handling; several `as_dict` are field-by-field copies | **−14 … −34** | – | C1 (key order kept) | low | 0 | 2 h |
| **P10** | Optimizer epilogue (unbias → de-normalise → `SolverStatus`) shared by STLSQ/SR3/Lasso; one row-normalised-SVD helper for `_weak_split`, `_row_cond`, `_row_basis` | `optimizers` | 3 near-identical epilogues; 3 copies of `rn = norm; svd(c/rn)` | **−15 … −30** | `SR3.fit` cc 22 drops | C1 (same operations; certified solve untouched) | medium (constraint diagnostics are scientific safeguards) | 0–2 | 3–4 h |
| **P11** | `Ensemble.fit_blocks`/`fit_group` share the draw/fit/embed loop | `ensemble` | Parallel loops | **−8 … −15** | – | C1 (one RNG, same order) | low–medium | 0–1 (`_counts`) | 1–2 h |
| **P12** | Break the 4-cycle as far as Tier 1 allows (P4 already removes the helper edges): `forecasting` calls `select.tune_context` passing `HistoryModel`/`delay_windows`/`DEFAULT_LAGS`, so `select` no longer imports `forecasting`; remove the leftover `forecasting._tune` hook (its ImportError guard dates from the parallel M6 streams) | `forecasting`, `select` | Leftover indirection; select→forecasting edge | **−8 … −10** | Cycles go from 2 to 1 (model↔select via `fit(tune=True)` remains; see Tier 2) | C1 | low | 0–1 | 2–3 h |
| **P13** | Compat tidy: one not-fitted guard (7 copies), shared time handling for `fit`/`_fit_fields`, shared `predict` control coercion for `SINDy`/`DiscreteSINDy`, merged `score`/`_score_parts`/`_score_field_parts`, `_sr3_args` reused by `ConstrainedSR3` checks | `compat/pysindy.py` | Local duplication (9.6% normalised) | **−40 … −80** (compat) | Small | C1 for numerics; upstream messages kept verbatim (replay) | low–medium (replay tests are the oracle) | 0 | 3–5 h |

**Tier-1 total (estimate):** core −332 … −558, compat −42 … −84.

### 2.2 Tier 2: numerically C1, but the frozen API snapshot must be regenerated

These changes alter `defined_in`, bases or a public module location. Each needs a decision record and an
`API_v1.json` regeneration, as `test_api_frozen.py` requires.

| # | proposal | est. Δ SLOC | note |
|---|---|---:|---|
| T2a | Delay-model family: move the pass-through properties of `HistoryModel`/`DirectForecaster`/`LinearAR` (`coefficients`, `support`, `term_names`, `status`, `complexity`, `equations`, `_fitted`) into `_DelayForecaster` | −25 … −45 | `defined_in` changes for about 15 members |
| T2b | Generated pass-throughs for `BatchContextForecast` (9 properties) | −10 … −15 | same |
| T2c | Move the `sindy.fit` entry point (or `tune_context`) so that no model↔select edge remains | about 0 | removes the last cycle; changes `__module__` of a public function |

### 2.3 Tier 3: behaviour or packaging changes (what would have to give)

| option | Δ shipped SLOC | consequence |
|---|---:|---|
| **Move `sindy.compat` out of the shipped package** (for example to `sindy-bench/adapters/` or `tests/compat/`), still maintained and still driving the replayed upstream tests | **−1,231** (−1,147 … −1,189 after P13) | API change (`sindy.compat.pysindy` disappears from the wheel); FEATURE_MATRIX compat-shim rows (PR-27, OPT-27/29, LIB-05/13, SIM-02 …) become bench-only; users lose `from sindy.compat import pysindy` |
| Drop `DirectForecaster` (experimental, PR-11) | about −110 | Feature loss; API change |
| Drop the AIC/BIC/AICc and bootstrap-stability criteria | about −60 … −80 | Removes selection criteria in `CRITERIA`; API change |
| Drop `io` save/load (PR-17) | −126 | Feature loss. **Not recommended** |
| Drop `baselines` | −72 | Benchmarks lose their reference forecasters. **Not recommended** |

---

## 3. Per-module estimate

**Rules for the table.** These are estimates. "Conservative" uses the smaller reduction of every proposal and
"optimistic" the larger. The P4 helper move (81 SLOC, model → `_validate`) is a zero-sum move and is **not**
applied per module, so that the columns stay comparable with today's. The shared helpers from P2, P3 and P9
(about +19 to +22 SLOC) are booked under `_validate`.

### 3.1 Core, Tier 1

| module | now | est. (conservative) | est. (optimistic) | main contributors |
|---|---:|---:|---:|---|
| `select.py` | 1,060 | 958 | 896 | P6, P9, P4, P5, P7 |
| `model.py` | 827 | 762 | 719 | P5, P4, P8, P7 |
| `optimizers.py` | 767 | 736 | 709 | P10, P1, P3 |
| `forecasting.py` | 505 | 468 | 443 | P4, P7, P12 |
| `pde.py` | 442 | 418 | 399 | P5, P4, P2 |
| `libraries.py` | 335 | 316 | 307 | P3, P2 |
| `weak.py` | 276 | 272 | 270 | P2, P3 (algorithmic core left untouched) |
| `simulate.py` | 210 | 192 | 180 | P7 |
| `ensemble.py` | 204 | 189 | 178 | P11, P3, P2 |
| `differentiation.py` | 201 | 186 | 178 | P3, P2 |
| `io.py` | 126 | 121 | 118 | P9 |
| `_validate.py` | 97 | 100 | 95 | −24 (P1), + shared helpers |
| `controls.py` | 92 | 92 | 92 | – |
| `baselines.py` | 72 | 72 | 72 | – |
| `__init__.py` | 32 | 32 | 32 | – |
| **core** | **5,246** | **4,914** (−6.3%) | **4,688** (−10.6%) | |

### 3.2 Compat and shipped totals

| scenario | core | compat | **shipped** | vs 6,477 |
|---|---:|---:|---:|---:|
| today | 5,246 | 1,231 | 6,477 | – |
| Tier 1 | 4,688 – 4,914 | 1,147 – 1,189 | **5,835 – 6,103** | −6% … −10% |
| Tier 1 + Tier 2 | 4,628 – 4,879 | 1,147 – 1,189 | **5,775 – 6,068** | −6% … −11% |
| Tier 1 + 2 + compat moved out | 4,628 – 4,879 | 0 (moved) | **4,628 – 4,879** | −25% … −29% |
| Tier 1 + 2 + every feature drop in §2.3 except compat (about −370 … −390) | about 4,240 – 4,510 | 1,147 – 1,189 | **about 5,390 – 5,700** | still above 5,000 |

**Verdict.** Without moving compat, 4,000–5,000 cannot be reached while keeping functionality, the API and the C1
guarantee. Feature drops alone do not get there either. The honest target for a pure refactor is about **5,850–6,100
shipped** (core about **4,700–4,900**). The core part, under 5,000, *is* reachable, but only with P6 and P5, which
carry most of the risk.

---

## 4. Looks reducible, but should not be reduced

| item | SLOC | why keep it |
|---|---:|---|
| Certified Gram/Cholesky gate with corrected semi-normal step and SVD fallback (`_solve_block`, `_gram_radius`, `lstsq_svd`) | about 40 | Contract C2 (rank-aware solves, no squared conditioning). The CI-5 finding showed a plain Gram solve breaking a chaotic rollout |
| ConstrainedSR3 feasibility and blow-up diagnostics (`_row_basis`, `_row_violation`, `_weak_split`, `_strong_fit_misfit`, `_blown_up_check`, `_blown_up_message`) | about 130 | Scientific safeguards (M6.5c, M7-R5): explicit `failed` status instead of silent nonsense. Only the shared-SVD tidy (P10) is proposed |
| `simulate._adaptive` guards (initial NaN derivative, max_steps, factorisation failure) | 37 | Prevent infinite loops at finite-time singularities (M3-M-2b) |
| Weak-form moment-corrected quadrature and byte-bounded cache | about 60 | Accuracy (R2-1: O(1) error on short windows) and memory bound (R2-2). `lru_cache` is not a substitute |
| Merging single-member `rk4` into `rk4_batch` | about 17 | The single path uses a 1-D rhs (`gemv`) and the batch path a 2-D one (`gemm`/einsum). Bitwise identity is not guaranteed, so this would be **C2**. Do it only if C2 is accepted |
| Selection leakage machinery (purge from reach, sealed tail, fixed reference differentiation, failure charging, fold-local scales) | – | Each piece is guarded by an M6 negative control. P6 must keep every one of them |
| Polynomial fast paths in `_rhs_for`/`_features` | about 8 | PR-14 performance (the rhs hot path) |
| Validation messages that encode upstream defects (BUG-xxxx, LD-Cx) | – | Tests match them, and they are the user-facing value of "no silent fallbacks" |
| Compat parity code (`GeneralizedLibrary` messages, `WeakPDELibrary.__init__`, `simulate` odeint mapping, sparse_ind attributes) | about 200 | Needed by the replayed upstream tests; each line maps to a capability row |
| Public pass-throughs (`HistoryModel` properties, `BatchContextForecast`, `Grid.axis_weights` …) | – | Frozen API (Tier 2 only with an explicit decision) |
| Docstrings | 0 | Already excluded from SLOC; deleting them gains nothing and costs readability |
| Line-joining or "dense" rewrites | – | Would cut SLOC by fiat, hurt readability and break anchors |

---

## 5. Recommended implementation order and verification

Order: low-risk enablers first, then the high-value steps once their helpers exist (value-first within safe
ground). Each step is a separate M8a-style attempt with the frozen gates.

| step | content | depends on | gates |
|---|---|---|---|
| 0 (optional) | Make the negative-control and replay anchors robust (anchor by function plus a stable marker comment; comments do not count as SLOC) | – | Full suite including `test_negative_controls_m{4,5,6}` and replay smoke; record a decision (bench infrastructure) |
| 1 | P1 dead code | – | G1 Full suite; G2 bitwise (all 3 frozen baselines); G3 complexity |
| 2 | P2 validators, P9 serialisation, P12 cycle edge | 1 | G1 (incl. API freeze), G2, G3 |
| 3 | P3 params/registry | 2 | G1; plus a before/after **params snapshot** (every config constructed by the suite gives an identical dict and key order); G2 |
| 4 | P4 input layer, then P8 coefficient resolver | 2 | G1, G2, G3; paired timing on `fit` cases |
| 5 | P5 row builder | 4 | G1 (NC re-anchors), G2, **paired timing** (fit, tune, PDE cases incl. `pde_grid_X128`) |
| 6 | P7 rollout/status kernel | 4 | G1, G2, **paired timing** (forecast, rk4 batch, history rollout) |
| 7 | P6 selection engine | 4–6 | G1, G2 on the `selected` and `history` baselines in particular, selection reports compared field by field, paired timing (tune) |
| 8 | P10, P11 optimizer and ensemble | 2 | G1, G2, paired timing (STLSQ/SR3 cases) |
| 9 | P13 compat tidy | core stable | G1 (replayed upstream tests), G2 |
| 10 (decision) | Tier 2 / Tier 3 | user decision | API snapshot regeneration with decision record; FEATURE_MATRIX and docs updates |

Every step must also pass the forbidden-import check (no pysindy/sklearn/cvxpy/torch in `src/sindy`) and the
contract tests. Any non-bitwise G2 difference is quarantined, not promoted, as in the M8a protocol.

---

## 6. Open questions for you

1. **Compat.** May `sindy.compat` leave the shipped package, kept as a bench/test adapter? This is the only route to
   ≤5,000 shipped SLOC without dropping native features.
2. **API snapshot.** Are Tier-2 regenerations acceptable when only `defined_in`, bases or a module location change
   (no signature or behaviour change)?
3. **Change class.** Class 1 only, or is class 2 acceptable for specific items (the `rk4` merge, §4)?
4. **Which metric governs?** When SLOC and cc conflict (A4: cc_max 82 → 32 for only −18 SLOC), which one decides?
5. **Error messages.** Must every error message stay byte-identical, or may equivalent messages be consolidated?
   Byte-identical messages cap P2 and P13.
6. **`DirectForecaster`.** It is experimental; is it still wanted, or is it a candidate for Tier 3?
7. **Negative-control anchors.** Should they be made refactor-robust first (step 0)? It changes bench tooling, but
   it cuts the main recurring cost of every structural change.
