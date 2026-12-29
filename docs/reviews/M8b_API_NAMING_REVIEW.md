# M8b: API and naming design review

Status: **review and proposal only.** Nothing has been implemented or renamed. Baseline: branch
`rsi/continuous` at 943038d37 (package identical to 55b8ef168). F1 stays unmerged. The frozen M7
contracts (CONTRACTS-v0.5, docs/contracts/API_v1.json) are unchanged, so every rename below is a
proposal for a versioned API v2 (section 11). Authorization: D-0036. Date 2026-12-28.

Perspective: a scientist who has read the SINDy paper and is using this package for the first
time. Question asked of every name: *could that person guess what it does from the name alone,
and is it the word they would use themselves?*

---

## 0. Summary for discussion

The numerical core is in good shape, and most building-block names are already the established
ones (`STLSQ`, `SR3`, `Lasso`, `Polynomial`, `Fourier`, `FiniteDifference`, `threshold`, `nu`,
`degree`). The problems are on the workflow surface:

1. **The target experience fails today.** `sindy.fit(X, t)` with a time array raises
   `ValueError: dt must be a scalar ...`, because the second positional argument is `dt`. There is
   no `model.simulate`, and `model.coefficients` is a property, so `model.coefficients()` raises.
2. **One verb, three meanings.** "forecast" names the model method (integrate from x0), the
   top-level function (fit on observed data, then predict) and the result class (`Forecast`,
   which `sindy.simulate` also returns). Those three paths use three conventions for whether the
   initial state is in the output and how many control rows are needed.
3. **Too many concepts on the top level:** 50 exported names. They include five result classes for
   one idea (a predicted trajectory), three status records, seven library constructors where three
   plus operators suffice, and benchmark machinery (`ContextForecast`, `Latency`, `DirectForecaster`).
4. **Invented or borrowed jargon** where scientists have words: `HistoryModel` (time-delay SINDy),
   "context", "rollout", "shared_support", "purge", "sealed", "frozen-default", "validation unit",
   criterion "stability" (which is bootstrap reproducibility, not dynamical stability).
5. **The same concept under several names, and one name for several concepts.** For example:
   - the derivative order is `d` or `derivative_order`;
   - `order` is accuracy order, polynomial degree or number of lags;
   - `window` has five meanings and `kind` four;
   - `feature_names` (state names) clashes with PySINDy's `get_feature_names()` (term names).
6. **Real defects found during the audit** (all reproduced; section 7):
   - `sindy.fit(u, dt, grid=g)` with the default library silently fits a pointwise ODE and prints
     `(u)' = 0.000`;
   - `Polynomial(2) + 3` builds a broken library that only fails later;
   - four broken examples in docs/guide/variants.md;
   - `import sindy.simulate` returns a function, not the module;
   - dead code in three places.

### Key decisions proposed (for discussion; details in the referenced sections)

| # | Decision | Recommendation |
|---|---|---|
| K1 | Verbs | **`fit`, `simulate`, `forecast`, each with one meaning.** `model.simulate(x0, t)` integrates the identified model from an initial state; its output is aligned with `t` and row 0 is `x0`, like `sindy.simulate` and `solve_ivp`. `sindy.forecast(x, t, steps=)` is your M6 one-call interface: given observed data, predict beyond its end. `model.forecast` becomes a deprecated alias. (§3.1) |
| K2 | Time argument | **One `t`, second positional everywhere.** `t` is an array of sample times or a scalar step. `dt=` stays as a keyword alias. A v1-compatible first step: accept an array in today's `dt` slot. (§3.2) |
| K3 | Reading a model | **`model.equations()`, `model.coefficients()`, `model.support()` are methods.** Labels and counts stay properties (`term_names`, `state_names`, `complexity`, `status`). Ξ keeps its P × D orientation (rows = terms, columns = equations), as in Ẋ = Θ(X) Ξ; the docstring says so. (§3.3) |
| K4 | Results | **One result type, `Trajectory(t, x, status)`**, with `.ok` and `.message`, for single and batched simulations and forecasts. It replaces `Forecast`, `BatchForecast`, `ContextForecast`, `BatchContextForecast` and `Latency`. `RolloutStatus` becomes `SimulationStatus` and leaves the top level. (§3.4) |
| K5 | Delay models | **`HistoryModel(lags=L)` becomes `DiscreteSINDy(lags=L)`.** It is already a DiscreteSINDy subclass, and `lags=1` *is* DiscreteSINDy. Scientists say "time-delay SINDy". `DirectForecaster` leaves the top level (experimental). (§3.5) |
| K6 | Several trajectories | **Keep all three modes (a MASTER_PLAN requirement).** Rename the jargon value `mode="shared_support"` to `"shared_terms"` and replace `weights="trajectories"` with `balance_trajectories=True`. Add `model[i]`, the ordinary single-trajectory model of trajectory i, and deprecate the `trajectory=` argument on seven methods. (§3.6; open option O-3) |
| K7 | Vocabulary | **One word per concept** (glossary §2): `state_names` (not `feature_names`), `term` (not feature/candidate/column), `derivative_order`, `order` = accuracy order only, `degree` = polynomial degree only, `lags`, `steps`, "simulation" (not rollout), "gap" (not purge), "test set" (not sealed). |
| K8 | Top-level surface | **50 → 24 names.** Seven library constructors become three plus `+`, `*`, `.on()`. Status classes, metrics, benchmark helpers and numerics leave the top level; `sindy.select` drops from 14 public names to 2. The frozen native surface goes from 94 objects to about 40. (§3.7) |
| K9 | Tuning | **`sindy.fit(X, t, tune="forecasting")`.** `tune=True \| "discovery" \| "forecasting"` absorbs `objective=`. Tuning options stay keyword arguments; no new options class. `budget` → `max_fits`, `pool` → `candidates`, criteria `"stability"` → `"support_stability"` and `"rollout"` → `"simulation"`. (§3.8) |
| K10 | PDE | **`sindy.fit(u, t, grid=grid)` fits a PDE by default.** The default library becomes `PDELibrary()` when `grid=` is given. Equations print as `u_t = ...`. A `layout="xt"` argument replaces `to_canonical`, and one `sindy.pde.derivative` replaces `derivative_along` and `partial`. The weak-form numerics become private. (§3.9) |
| K11 | Messages and docstrings | **No internal IDs in docstrings or messages.** Remove FEATURE_MATRIX/plan/review/milestone IDs, except the FEATURE_MATRIX ID that C7 requires at the end of unsupported-feature errors. No governance vocabulary in user text. (§8) |
| K12 | Migration | **API v2 as a versioned contract.** Deprecation aliases live in one table module for one minor version. sindy-bench and compat migrate in the same change, followed by a re-freeze whose gate is bitwise-identical benchmark outputs. (§11; open option O-1) |
| K13 | SLOC | **The redesign removes about 850–1,050 SLOC from the core.** Core goes from about 5,250 to 4,200–4,400. A 4,000–5,000 *package* total also needs the 1,231-line compat layer moved into a separate distribution. (§10) |

---

## 1. Scope, method and evidence

- **Audited:** every public module, class, function, method, property, argument, default,
  accepted string value, result field, constant, exception and warning. Also every internal name
  that leaks into messages or docs, all 11 tutorials, both examples, the README, the four guides,
  docs/pde.md and the relevant EXCLUSIONS rows.
- **Method:** three independent read-only auditors, one per area, each working from a shared
  charter (core workflow; building blocks; PDE/forecasting/selection). The lead verified every
  headline claim by running it (section 7) and resolved conflicts between auditors in this
  document. The auditors' complete inventories, one row per argument, are appendices:
  - [M8b/audit_A_core.md](M8b/audit_A_core.md): model, simulate, io, controls, baselines, docs;
  - [M8b/audit_B_blocks.md](M8b/audit_B_blocks.md): libraries, optimizers, ensemble, differentiation;
  - [M8b/audit_C_pde_forecast_select.md](M8b/audit_C_pde_forecast_select.md): pde, weak, forecasting, select.

  Where this document decides differently from an appendix, this document governs. Four auditor
  claims were corrected by the lead; they are marked **[lead]** in the appendices.
- **Executed examples:** every "before" example in section 4 runs on the current code
  ([M8b/before_examples.py](M8b/before_examples.py): "ALL BEFORE EXAMPLES OK"). The "after"
  examples are proposals and cannot run yet.
- **Surface size today:**
  - top-level `__all__` has 50 names (44 non-module);
  - the frozen API_v1 snapshot holds 124 objects with 627 members, of which 94 objects and
    484 members are native (the rest are compat);
  - `select.tune` has 35 parameters, and `SINDy.fit` and `SINDy.forecast` have 13 each;
  - sindy-bench imports native internals from 30 files (§11.3).
- **Cost:** three auditor agents used 164,100 + 155,404 + 205,280 = 524,784 tokens. No spending,
  experiments or sealed data.

---

## 2. Naming rules and glossary (one word per concept)

The rules applied to every proposal:

1. Use the literature name when one exists (STLSQ, SR3, Lasso, E-SINDy bagging, weak form,
   test function, time-delay coordinates, zero-order hold, one-standard-error rule).
2. Otherwise use the word a scientist uses to describe the task (fit, simulate, forecast,
   derivative, library, term, threshold, trajectory, input).
3. Keep code and notation consistent: x (state), u (input), t (time), x_dot (ẋ), Θ (library
   matrix), Ξ (coefficients), λ (`threshold` in STLSQ, `lam` in SR3), α, ν.
4. Each word has one meaning across the package, and each concept has one word.
5. Things you *read* that may take options are methods (`equations()`, `coefficients()`,
   `summary()`). Labels and counts are properties.
6. The smallest public surface that keeps every capability. Advanced and experimental tools live
   in a named submodule, not the top level.
7. No project-internal vocabulary in user-facing text.

| Concept | One name | Replaces | Never use for it |
|---|---|---|---|
| state variables x | `x`; names `state_names` | `feature_names`, `y`, `context`, `u` (PDE field in messages) | feature |
| inputs u | `u`; names `control_names` | — | (fine; "input" in prose) |
| time | `t` (array or scalar step); `dt` only as an alias or a property | 2nd-positional `dt` | — |
| library column | **term** (`term_names`, `n_terms`, `keep_terms`, `n_terms_to_drop`) | feature, candidate, column, `names()`, `column_names` | feature |
| coefficient matrix Ξ (P × D) | `coefficients()` | `coef`, `coef_list` | — |
| nonzero pattern of Ξ | `support()` | — | (literature term; keep) |
| integrate a model from x0 | **simulate** | forecast (model method), rollout | rollout |
| predict beyond observed data | **forecast** | context forecast | — |
| number of time steps | `steps` | `horizon` (in `sindy.forecast`) | horizon |
| validation forecast lengths | `horizons` (in steps) | — | — |
| which derivative (1st, 2nd) | `derivative_order` | `d` | order |
| finite-difference accuracy | `order` | — | degree |
| polynomial degree | `degree` (scipy's `polyorder` kept in SmoothedFiniteDifference) | SavitzkyGolay `order` | order |
| number of past samples | `lags` | `LinearAR(order=)` | order |
| continuous / discrete / delay model | `SINDy`, `DiscreteSINDy`, `DiscreteSINDy(lags=L)`; selector value `"continuous" \| "discrete" \| "delay"` | `kind="state" \| "history"` | kind |
| same terms in every trajectory | `mode="shared_terms"` | `"shared_support"`, `group` | support (in the mode name) |
| training/validation separation | **gap** | purge | purge |
| held-out final data | **test set** | sealed tail | sealed |
| default settings | default | frozen default | frozen |
| bootstrap reproducibility of the support | `"support_stability"` | `"stability"` | stability (alone) |
| weak-form rows | **test functions** (`n_test_functions`), box size `window_size` | `n_windows`, `window` | window (alone) |
| one predicted trajectory | `Trajectory` | Forecast, BatchForecast, ContextForecast, BatchContextForecast | — |

---

## 3. Proposed public API v2

### 3.1 Verbs: fit, simulate, forecast (K1)

| Call | Meaning | Output |
|---|---|---|
| `sindy.fit(x, t, ...)` | identify a model from data | `SINDy` (or `DiscreteSINDy`) |
| `model.simulate(x0, t)` / `model.simulate(x0, steps=n)` | integrate the identified model from an initial state | `Trajectory` aligned with `t`; row 0 = `x0` |
| `DiscreteSINDy.simulate(x0, steps)` | iterate the map; for `lags=L`, `x0` is the last ≥ L samples | `Trajectory`; row 0 = last given state |
| `sindy.simulate(rhs, x0, t)` | integrate any right-hand side (unchanged; C4) | `Trajectory`; row 0 = `x0` |
| `sindy.forecast(x, t, steps=n)` | fit on the observed data `x`, then predict `n` steps past its end (optionally `tune=`) | `Trajectory` of future samples, with `.model` |

- **Relation between the calls:** `model.simulate(x0, t)` gives the same trajectory as
  `sindy.simulate(model.rhs(), x0, t)`.
- **Controls:** sampled controls have one row per time in `t` (continuous models) or one row per
  step (maps, where u_k drives x_{k+1}), and the docstring says so.
- **`model.forecast(x0, steps)` today:** it returns future samples only (no `x0` row). It stays,
  unchanged, as a deprecated alias, so no existing result changes meaning.

### 3.2 Time (K2)

- **The rule:** `fit(x, t)`, `score(x, t)`, `simulation_error(x, t)` and `forecast(x, t, steps=)`,
  plus differentiators called as `FiniteDifference()(x, t)`. A scalar `t` is the uniform step, an
  array gives the sample times, and a list gives one per trajectory.
- **The alias:** `dt=` remains a keyword alias.
- **What it removes:** one error class ("pass exactly one of dt or t") and two of the three copies
  of that rule (`model._times`, `_validate.sample_times`, and the dead `_validate.time_step`).
- **Step one is additive:** an array in today's `dt` slot is accepted as sample times. Arrays
  raise today, so no working call changes meaning.

### 3.3 Reading a model (K3)

| v2 | today | note |
|---|---|---|
| `model.equations(precision=3)` | same | already the target |
| `model.print()` | same | PySINDy name |
| `model.coefficients()` | `model.coefficients` (property) | P × D, rows = `model.term_names`, columns = `model.state_names`. A transition shim (an ndarray subclass whose `__call__` returns itself, about 8 SLOC) lets both spellings work for one minor version. |
| `model.support()` | `model.support` (property) | same rule as coefficients |
| `model.term_names`, `model.state_names`, `model.control_names` | `term_names`, `feature_names`, `control_names` | properties (labels) |
| `model.complexity`, `model.status`, `model.selection` | same | properties |
| `model.summary()`; `print(model)` | `summary()`; `print(model)` shows only the configuration | make `__str__` return the summary |
| `model.rhs(u=None)` | `rhs(trajectory=None, u=None)` | also checks that the size of x0 matches |
| `model.predict_derivative(x, u=None)`, `DiscreteSINDy.predict_next(x, u=None)` | same | keep |
| `model.score(x, t)` | same, but `(x, dt, t)` | R² of derivatives (documented) |
| `model.simulation_error(x, t)` | `rollout_error(x, dt, t)` | returns a small dataclass, not a dict |
| `model.params()` | same | keep |

The orientation question (PySINDy's `coefficients()` is D × P) is open question O-2.

### 3.4 One result type (K4)

`Trajectory(t, x, status)`:
- **Fields:** `x` has shape (K, D) for one initial state or (M, K, D) for M of them. `.states` is
  kept as an alias.
- **Shortcuts:** `.ok` and `.message`. For a batch they are all-ok and the first failure.
- **Batches:** `len()` and indexing return single-member `Trajectory` objects.
- **From `sindy.forecast`:** the result also carries `.model` (or `.models`), `.selection` and a
  `.timing` dict.
- **Status:** `status` is a `SimulationStatus` (today's `RolloutStatus`) or a tuple of them. C5's
  "status on every rollout" is preserved.
- **What goes away:** the plain `Forecast` lacked `.ok`, and the list-of-`Forecast` return for a
  list of time grids also goes; write `[model.simulate(x0, ti) for ti in ts]` instead.
- **Name:** `Trajectory` reads naturally for simulated and forecast output alike. The alternative
  is `Simulation` (open, O-4).

### 3.5 Model families (K5)

| v2 | today |
|---|---|
| `SINDy` | `SINDy` |
| `DiscreteSINDy(lags=1)` | `DiscreteSINDy` |
| `DiscreteSINDy(lags=L)` | `HistoryModel(lags=L)` (forecasting.py:228, built on `_DelaySINDy(DiscreteSINDy)`) |
| `sindy.forecasting.DirectForecaster` (experimental) | `sindy.DirectForecaster` |
| `sindy.baselines.Persistence`, `LinearAR(lags=)` | same; `LinearAR(order=)` |

With the merge:
- delay-model equations print as `x[k+1] = 1.990 x[k] - 1.000 x[k-1]` instead of
  `(y0)[k+1] = ... y0[k] ...`;
- `simulate` accepts any recent history of at least L rows, where today exactly L are demanded;
- the first argument is named `x`, as in every other `fit`.

### 3.6 Several trajectories (K6)

| v2 | today | meaning |
|---|---|---|
| `fit([x1, x2], t)` | same | one model for all trajectories (`mode="shared"`) |
| `fit([x1, x2], t, mode="independent")` | same | separate coefficients per trajectory |
| `fit([x1, x2], t, mode="shared_terms")` | `mode="shared_support"` | same terms, coefficients per trajectory |
| `fit([x1, x2], t, balance_trajectories=True)` | `weights="trajectories"` | each trajectory counts equally |
| `model[i]` → ordinary single-trajectory model | `trajectory=i` on equations/print/rhs/predict/forecast/score/rollout_error | additive; `trajectory=` deprecated |

All three modes stay. They are a MASTER_PLAN requirement and your explicit M4 scope. The more
radical option is a plain list of models for the per-trajectory modes. It removes 70–90 SLOC but
changes C2/C3/C8 and loses single-call batched simulation of the members; it is open option O-3.

### 3.7 Top-level surface (K8): 50 → 24 names

| Group | v2 top level | Moves to | Removed from the top level |
|---|---|---|---|
| Workflow | `fit`, `simulate`, `forecast`, `save`, `load` | | |
| Models | `SINDy`, `DiscreteSINDy` | | `HistoryModel` (→ `DiscreteSINDy(lags=)`), `DirectForecaster` (→ `sindy.forecasting`) |
| Libraries | `Polynomial`, `Fourier`, `Custom`, `PDELibrary`, `WeakPDELibrary` | `sindy.libraries.Tensor`, `.Subset` (use `*`, `.on()`), `parameterized` | `FunctionLibrary` (→ `Custom.from_function`) |
| Optimizers | `STLSQ`, `SR3`, `ConstrainedSR3`, `Lasso`, `Ensemble` | `sindy.optimizers.reorder_constraints` → `sindy.compat` | |
| Derivatives | `FiniteDifference`, `SmoothedFiniteDifference`, `SavitzkyGolay` | `sindy.differentiation.finite_difference` | |
| PDE | `Grid` | `sindy.pde.derivative`, `sindy.pde.reorder` | `to_canonical` (→ `layout=`), module `weak` |
| Errors | `NotFittedError`, `ConvergenceWarning` | `sindy.controls.ControlRangeError`, `sindy.controls.interpolate` | `interpolate_control` |
| Results | | `sindy.Trajectory` importable but not in `__all__` | `Forecast`, `BatchForecast`, `ContextForecast`, `BatchContextForecast`, `FitStatus`, `SolverStatus`, `RolloutStatus` |
| Utilities | | `sindy.metrics.r2_score`, `rmse` | `r2_score`, `rmse` |
| Submodules | `select`, `pde` (named in docs; import as needed) | `baselines`, `forecasting`, `ensemble`, `compat` | the `weak` module, and the `forecasting`, `ensemble` and `baselines` modules from `__all__` |

24 names: 5 workflow, 2 models, 5 libraries, 5 optimizers, 3 derivatives, `Grid`, 2 errors and
the `select` module. `sindy.pde` is documented and importable but not in `__all__`. [Corrected
2026-12-28 while writing M8b_API_DESIGN.md; the earlier wording omitted `select` and summed to 23.] `sindy.select` keeps `tune` and `SelectionReport`; `select.select` becomes the
method `SelectionReport.choose()`.

### 3.8 Tuning (K9)

```python
model = sindy.fit(X, t, tune=True)                 # objective "discovery" (the default)
model = sindy.fit(X, t, tune="forecasting")        # objective "forecasting"
model = sindy.fit(X, t, tune="forecasting", validation=(X_val, t_val), max_fits=100,
                  degrees=(2, 3), horizons=(100,), n_validation_blocks=3)
print(model.selection.summary()); model.selection.choose(criterion="derivative")
```

- **Options stay keyword arguments** of `sindy.fit` and `sindy.select.tune`. A tuning option
  given without `tune=` raises a targeted error: "degrees= is a tuning option; pass tune=True".
  Today it raises `TypeError: SINDy.fit() got an unexpected keyword argument 'degrees'`.
- **No `TuneOptions` class:** it would add a concept; that is open option O-5.
- **Renames:**
  - `budget` → `max_fits` (it counts candidate fits, not total cost);
  - `pool` → `candidates`;
  - `valid_fraction` → `validation_fraction`, `n_valid_blocks` → `n_validation_blocks`;
  - `scheme="block" | "rolling"` → `split="holdout" | "rolling"`;
  - `reference` → `reference_differentiation`;
  - criterion values `"stability"` → `"support_stability"` and `"rollout"` → `"simulation"`;
  - report fields: `pool` → `candidates`, `table` → `scores`, `chosen` → `chosen_index`,
    `chosen_config` → `chosen`, `selection` → `decision`, `summary_lines()` → `summary()`;
  - the row key `"sparsity"` (which holds the threshold) → `"threshold"`.
- **Removed:** the parameter `lags=`, which only raises, and the unused `purge_for`.

### 3.9 PDE (K10)

```python
model = sindy.fit(u, t, grid=sindy.Grid(x, periodic=True))     # default library: PDELibrary()
model.equations()                                               # ['u_t = -1.002 u_x']
model = sindy.fit(u_xt, t, grid=grid, layout="xt")              # replaces sindy.to_canonical
model = sindy.fit(u, t, grid=grid, library=sindy.WeakPDELibrary(n_test_functions=100))
ux = sindy.pde.derivative(u, grid, "x", order=4)                # replaces derivative_along / partial
```

- **Fields without a channel axis:** single-channel fields `(T, *space)` are accepted. Today C1
  requires the channel axis, so this is a C1 amendment.
- **Renames:** `field_info` → `pde_info`, and `WeakPDELibrary(window=)` → `window_size=`.
- **Private:** the weak numerics (`bump`, `bump_integral`, `trapezoid_weights`, `axis_vector`,
  `quadrature_degree`, `GROWTH`, `weak_rows`, `windows`, `window_sizes`) and the field glue
  (`as_field(s)`, `fit_fields`, `predict_fields`, `score_fields`, `derivative_name`).

---

## 4. Major use cases: before and after

Every "before" block runs today (M8b/before_examples.py). The "after" blocks are the v2 proposal.

**U1. Fit, inspect, simulate (the target experience)**
```python
# before
model = sindy.fit(X, dt=dt, feature_names=["x", "y", "z"])
model.print(); Xi = model.coefficients
pred = model.forecast(x0, steps=250)          # 250 future rows; x0 is not row 0
pred.states, pred.status.ok
# after
model = sindy.fit(X, t, state_names=["x", "y", "z"])     # t: times, or the step dt
model.equations(); Xi = model.coefficients()
sim = model.simulate(x0, t_new)                           # sim.t == t_new, sim.x[0] == x0
sim.x, sim.ok
```

**U2. Choose library, optimizer, differentiation**
```python
# before
model = sindy.SINDy(library=sindy.Polynomial(degree=2), optimizer=sindy.STLSQ(threshold=0.05),
                    differentiation=sindy.FiniteDifference(order=4)).fit(X, dt=dt)
# after (both forms keep working; docs lead with the one-call form)
model = sindy.fit(X, t, library=sindy.Polynomial(2), optimizer=sindy.STLSQ(threshold=0.05),
                  differentiation=sindy.FiniteDifference(order=4))
```

**U3. Irregular sampling, noise, derivatives**
```python
# before
m = sindy.fit(X_irr, t=t_irr)
m = sindy.fit(Xn, dt=dt, differentiation=sindy.SmoothedFiniteDifference(window_length=11, polyorder=3))
xd = sindy.FiniteDifference(order=2, d=1)(X, dt)                # an array t would also go in "dt"
xd = sindy.SavitzkyGolay(left=0.01, right=0.01, order=3)(X, dt) # order = polynomial degree here
# after
m = sindy.fit(X_irr, t_irr)
m = sindy.fit(Xn, t, differentiation=sindy.SmoothedFiniteDifference(window_length=11, polyorder=3))
xd = sindy.FiniteDifference(order=2, derivative_order=1)(X, t)
xd = sindy.SavitzkyGolay(window=0.02, degree=3)(X, t)          # window_samples=11 for a count
```

**U4. Several trajectories**
```python
# before
m = sindy.fit([X1, X2], dt=dt, mode="independent")
m.coefficients[1]; m.equations(trajectory=1); m.forecast(x0, steps=10, trajectory=1)
m = sindy.fit([X1, X2], dt=dt, mode="shared_support")
m = sindy.fit([X1, X2], dt=dt, weights="trajectories")
# after
m = sindy.fit([X1, X2], t, mode="independent")
m[1].coefficients(); m[1].equations(); m[1].simulate(x0, t_new)
m = sindy.fit([X1, X2], t, mode="shared_terms")
m = sindy.fit([X1, X2], t, balance_trajectories=True)
```

**U5. Inputs (controls)**
```python
# before
m = sindy.SINDy().fit(x, t=t, u=u, feature_names=["x", "v"], control_names=["u"])
f = m.forecast(x0, t=t_f, u=u_f, control="zoh")   # u_f has len(t_f) rows; f has len(t_f) - 1
# after
m = sindy.fit(x, t, u=u, state_names=["x", "v"], control_names=["u"])
sim = m.simulate(x0, t_f, u=u_f, u_interp="zoh")  # u_f and sim.x both have len(t_f) rows
```

**U6. Discrete-time map**
```python
# before
m = sindy.DiscreteSINDy().fit(Xd); f = m.forecast(Xd[0], 20)   # f.t == 1..20
# after
m = sindy.DiscreteSINDy().fit(Xd); sim = m.simulate(Xd[0], 20)  # sim.t == 0..20, sim.x[0] == Xd[0]
```

**U7. Time-delay model (partially observed system)**
```python
# before
hist = sindy.HistoryModel(lags=2).fit(y, dt=dt, feature_names=["x"])
pred = hist.forecast(y[-2:], steps=50)            # exactly L rows required
# after
m = sindy.DiscreteSINDy(lags=2).fit(y, t, state_names=["x"])
sim = m.simulate(y, steps=50)                     # any history >= 2 rows; uses the last 2
m.equations()                                     # ['x[k+1] = 1.990 x[k] - 1.000 x[k-1]']
```

**U8. Forecast from observed data (fit, then predict ahead)**
```python
# before
pred = sindy.forecast(X_obs, horizon=64, dt=dt)   # ContextForecast
pred.states, pred.model, pred.latency.total
# after
pred = sindy.forecast(X_obs, t, steps=64)         # Trajectory of the 64 future samples
pred.x, pred.model, pred.timing["total"]
```

**U9. Validation-based tuning**
```python
# before
m = sindy.fit(X, dt=dt, tune=True, objective="discovery", n_bootstrap=0, budget=40)
rep = m.selection; rep.chosen; rep.summary_lines(); rep.selection["n_eligible"]
# after
m = sindy.fit(X, t, tune="discovery", n_bootstrap=0, max_fits=40)
rep = m.selection; rep.chosen_index; print(rep.summary()); rep.decision["n_eligible"]
```

**U10. PDE (strong form)**
```python
# before
lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=2)
m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.05)).fit(u[..., None], dt=0.01, grid=g)
m.print()                                          # (u)' = -1.002 u_x
ux = sindy.pde.derivative_along(u[..., None], g, "x", d=1, order=4)
uc = sindy.to_canonical(u_xt, "xt")
# after
m = sindy.fit(u, t, grid=g, optimizer=sindy.STLSQ(threshold=0.05))   # default PDELibrary()
m.equations()                                      # ['u_t = -1.002 u_x']
ux = sindy.pde.derivative(u, g, "x", order=4)
m = sindy.fit(u_xt, t, grid=g, layout="xt")
```

**U11. Weak form**
```python
# before
lib = sindy.WeakPDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=2, n_windows=40)
# after
lib = sindy.WeakPDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=2, n_test_functions=40)
```

**U12. Ensembles (E-SINDy)**
```python
# before
ens = sindy.Ensemble(sindy.STLSQ(threshold=0.1), library_ensemble=True, n_candidates_to_drop=2, n_models=10, seed=0)
m = sindy.fit(X, dt=dt, optimizer=ens); m.ensemble["inclusion"]; m.ensemble["coef_list"]
# after
ens = sindy.Ensemble(sindy.STLSQ(threshold=0.1), library_bagging=True, n_terms_to_drop=2, n_models=10, seed=0)
m = sindy.fit(X, t, optimizer=ens); m.ensemble.inclusion_probability; m.ensemble.member_coefficients
```

**U13. Constraints, unthresholded terms, SR3 at a known threshold**
```python
# before
opt = sindy.ConstrainedSR3(lam=0.01, constraint_lhs=C, constraint_rhs=d)
m.status.solver.constraint_residual            # docs/guide/variants.md says model.solver_status (broken)
opt = sindy.STLSQ(threshold=0.1, sparse_ind=tuple(range(4, P)))   # lists the terms that ARE thresholded
opt = sindy.SR3(lam=sindy.SR3.l0_weight(0.1, nu=1.0), nu=1.0)
opt = sindy.SR3(lam=0.1, regularizer="weighted_l1", weights=w)
# after
opt = sindy.ConstrainedSR3(lam=0.01, constraint_lhs=C, constraint_rhs=d)   # unchanged
m.status.solver.constraint_residual
opt = sindy.STLSQ(threshold=0.1, keep_terms=(0, 1, 2, 3))         # lists what to keep
opt = sindy.SR3.from_threshold(0.1, nu=1.0)
opt = sindy.SR3(lam=0.1, regularizer="l1", weights=w)            # weights imply weighting
```

**U14. Save and load:** unchanged (`sindy.save(model, path)`, `sindy.load(path)`).

**U15. Evaluate on test data**
```python
# before
model.score(X_test, dt=dt); model.rollout_error(X_test, dt=dt)["nrmse"]
# after
model.score(X_test, t); model.simulation_error(X_test, t).nrmse
```

**U16. Building blocks on arrays (C4) and library composition**
```python
# before
Theta = sindy.Polynomial(2).transform(X); r = sindy.STLSQ(threshold=0.1).fit(Theta, X_dot); r.coef
lib = sindy.Polynomial(2) + sindy.Subset(sindy.Fourier(1), (0, 1))
lib = sindy.FunctionLibrary(f, column_names=("x y",))
# after
Theta = sindy.Polynomial(2).transform(X); r = sindy.STLSQ(threshold=0.1).fit(Theta, X_dot); r.coefficients
lib = sindy.Polynomial(2) + sindy.Fourier(1).on([0, 1])          # already works today
lib = sindy.Custom.from_function(f, term_names=["x y"])
```

**U17. PySINDy users:** `sindy.compat.pysindy` keeps PySINDy 2.1 spellings unchanged
(`feature_library`, `coefficients()` as D × P, `sparse_ind`, `d`, `iwindow`). Tutorial 09 stays.

---

## 5. Review table

Columns as requested. **Action:** K keep, R rename, M merge, X remove, P private or off the top
level, A additive, F fix. Every R/M/X/P is a v2 proposal with a deprecation alias (§11). The
appendices hold the argument-level rows (about 400) behind this table.

### 5.1 Workflow and model

| Current name | Actual functionality | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|
| `sindy` | NumPy/SciPy SINDy package | "the SINDy package" | `sindy` | K | Established. |
| `sindy.fit(x, dt, t, *, library, optimizer, differentiation, objective, tune, validation, budget, horizons, refit, **fit_kw)` | builds a `SINDy` and fits it; `tune=` routes to `select.tune` | "fit a SINDy model to my data" | `sindy.fit(x, t, *, ...)` | K + R | Good name. Second positional becomes `t` (K2); `objective` folds into `tune` (K9). |
| `SINDy(library, optimizer, differentiation)` | continuous-time model ẋ = Θ(x,u)Ξ | "SINDy" | `SINDy` | K | Literature name. |
| `DiscreteSINDy(library, optimizer)` | map x_{k+1} = Θ(x_k,u_k)Ξ | "discrete-time SINDy" | `DiscreteSINDy(..., lags=1)` | K + A | PySINDy name. `lags=` absorbs HistoryModel (K5). Better than a `discrete=True` flag, because the fit signature differs (no t; `x_next`). |
| `HistoryModel(lags, library, optimizer)` | DiscreteSINDy on causal delay coordinates; `lags=1` is DiscreteSINDy | "time-delay SINDy", "NARX model" | `DiscreteSINDy(lags=L)` | M | "History" says nothing about the mathematics. All the literature terms (delay coordinates, Takens embedding, HAVOK, NARX) say delay or lag. |
| `DirectForecaster(horizons, lags, ...)` | experimental: one regression per horizon h | "direct multi-step forecasting" | `sindy.forecasting.DirectForecaster` | P | Experimental (PR-11); not a first-time workflow. |
| `SINDy.fit` arg `dt` (2nd positional) | scalar step(s) | "time step" | keyword alias of `t` | R | The target `fit(X, t)` fails today (verified). |
| arg `t` (3rd) | sample times | "time" | `t` (2nd positional; array or scalar) | R | One time argument, like PySINDy and `solve_ivp`. |
| arg `x` | (T, D), list, or (B, T, D) | "data", "state trajectory" | `x` | K | Notation. |
| arg `x_dot` / `x_next` | supplied derivatives / next states | "measured ẋ", "next states" | same | K | Notation. |
| arg `feature_names` | names of the state variables | "variable names" | `state_names` | R | In SINDy papers and PySINDy's `get_feature_names()`, "feature" means a library term. Pairs with `control_names`. |
| arg `u`, `control_names` | inputs and their names | "input", "forcing" | same | K | Notation. |
| arg `time_unit` | label in the summary | "units of t" | same | K | Harmless. |
| arg `mode` | `"shared"` / `"independent"` / `"shared_support"` | "one model for all", "separate models", "same terms, different coefficients" | `mode`: `"shared"`, `"independent"`, `"shared_terms"` | R (one value) | "support" is sparse-regression jargon. The other two values read correctly. |
| arg `weights="samples" \| "trajectories"` | equal total weight per trajectory | "weight each experiment equally" | `balance_trajectories=False` | R | A two-valued string beside `sample_weight` reads like a second weighting argument. |
| arg `sample_weight` | per-row weights | "sample weights" | same | K | scikit-learn name. |
| arg `grid` | declares PDE field data | "spatial grid" | same | K + F | Default library becomes `PDELibrary()` (defect D1). |
| (new) arg `layout` | — | "my array is (x, t)" | `layout="xt"` | A | Replaces the separate `to_canonical` step. |
| `model.coefficients` (property) | Ξ, P × D (B × P × D per trajectory) | "the coefficients" | `model.coefficients()` | R | Your target spelling; matches `equations()`. Shim for one version. |
| `model.support` | boolean Ξ ≠ 0 | "which terms are active" | `model.support()` | R | Same rule as coefficients. |
| `model.equations(precision, trajectory)` | right-hand-side strings | "the equations" | `equations(precision)` | K | `trajectory` → `model[i]`. |
| `model.print(precision, lhs, file, trajectory)` | prints `lhs = rhs` | "print the equations" | `print(...)` | K | PySINDy name. PDE lhs becomes `u_t`. |
| `model.summary()` | report string | "summary" | `summary()`; also `__str__` | K + A | `print(model)` becomes useful. |
| `model.term_names` | display strings of library columns | "term names" | same | K | Clear. |
| `model.terms` | canonical term tuples (C2) | (advanced) | same | K | Contract C2. |
| `model.feature_names` | state names | "variable names" | `state_names` | R | Glossary. |
| `model.n_controls` | `len(control_names)` | — | — | X | Redundant; no `n_states` beside it. |
| `model.status` | `FitStatus` | "fit diagnostics" | same | K | C5. |
| `model.dt`, `model.time_unit`, `model.complexity`, `model.grid`, `model.selection` | as named | as named | same | K | Clear. |
| `model.ensemble` | dict `{coef_list, inclusion}` | "ensemble results" | object with `member_coefficients`, `inclusion_probability` | R + F | The docs use attribute access, which fails today (defect D4). |
| `model.field_info` | dict form/weak/n_rows for PDE fits | "how the PDE was fitted" | `pde_info` | R | "Field" is our internal word. |
| `model.kind` | "continuous"/"discrete" | "continuous or discrete time" | same | K | Values reused by the `sindy.forecast` selector. |
| `model.params()` | nested configuration dict | "settings" | same | K | Repo-wide protocol. |
| `model.rhs(trajectory, u)` | f(t, x) using active terms only | "right-hand side" | `rhs(u=None)` | K + F | Add an x0 size check. Without it, a raw NumPy broadcast error reaches compat users. |
| `model.predict_derivative(x, u, trajectory, grid)` | Θ(x,u)Ξ | "predicted ẋ" | same, without `trajectory` | K | Self-explanatory. |
| `DiscreteSINDy.predict_next(x, u, trajectory)` | x_{k+1} | "next state" | same | K | Pairs with predict_derivative. |
| `model.forecast(x0, steps, t, method, rtol, atol, include_initial, *, u, control, trajectory, max_abs, **opts)` | integrate from x0; future rows only | "simulate the model from x0" | `model.simulate(x0, t, *, steps=None, u=None, u_interp="linear", method="LSODA", rtol, atol, max_abs)` | R (A + deprecated alias) | Your target; frees the verb forecast (K1). |
| arg `include_initial=False` | prepend x0 | "include the start" | — (always included in `simulate`) | X | `simulate` aligns its output with `t`. |
| arg `control="linear" \| "zoh" \| "cubic"` | interpolation of sampled u | "how to interpolate the input" | `u_interp` | R | `control=` reads like the signal itself. The same values are `kind=` in `interpolate`. |
| arg `method`, `rtol`, `atol`, `max_abs`, `steps`, `x0`, `**solver_options` | integrator settings | as named | same | K | solve_ivp names. Also accept `"RK4"` casing. |
| `DiscreteSINDy.forecast(x0, steps, *, u, trajectory, include_initial, stop, max_abs)` | iterate the map | "iterate the map" | `simulate(x0, steps, *, u, stop, max_abs)` | R | Same verb for both model types (PySINDy uses simulate too). |
| `model.score(x, dt, t, x_dot, *, u, trajectory, grid)` | R² of derivatives (maps: next state) | "goodness of fit" | `score(x, t, ...)` | K | scikit-learn and PySINDy name. Document what is scored. |
| `model.rollout_error(x, dt, t, ...)` | simulate from x[0] over x's times; dict rmse/nrmse/ok | "simulation error against data" | `simulation_error(x, t)` → dataclass | R | "Rollout" is ML jargon. |
| `NotFittedError` | ValueError + AttributeError | "not fitted yet" | same | K | scikit-learn name. |
| `FitStatus` (top level) | frozen diagnostics record | "fit diagnostics" | `sindy.model.FitStatus` | P | Reached as `model.status`. |
| `FitStatus.solver` | first of `solvers` | — | — | X | Duplicate of `solvers[0]`. |
| `FitStatus.derivatives_supplied` | x_dot **or x_next** supplied | "targets supplied" | `targets_supplied` | R | Wrong for maps. |
| `FitStatus.group` | shared-terms diagnostics dict | "shared-terms details" | `shared_terms` | R | "group" says nothing. |
| `FitStatus.mode`, `.weights`, `.irregular` | — | — | follow the arguments; `irregular_trajectories` | R | Consistency. |
| `FitStatus.n_samples`, `n_dropped`, `n_trajectories`, `regressed_on_smoothed`, `solvers`, `ok`, `as_dict()` | as named | as named | same | K | Descriptive. |
| `r2_score(y_true, y_pred)`, `rmse(a, b)` | metrics | "R²", "RMSE" | `sindy.metrics.r2_score`, `rmse(y_true, y_pred)` | P + R | Utilities. Their argument names differ from each other. |

### 5.2 Simulation, results, controls, io, baselines

| Current name | Actual functionality | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|
| `simulate(rhs, x0, t, method, rtol, atol, max_abs, max_steps, left_end, **opts)` | integrate any rhs with status; row 0 = x0 | "integrate an ODE" | `simulate(rhs, x0, t, ...)` | K | C4. `left_end` becomes private (an rk4/zero-order-hold internal in a public signature). |
| module `sindy.simulate` | integrators and result classes | — | `sindy._integrate` | R | Shadowed by the function (defect D6). |
| `Forecast(t, states, status)` | one rollout; no `.ok` | "simulated trajectory" | `Trajectory(t, x, status)` | M + R | One type (K4). |
| `BatchForecast(t, states, status)` | M rollouts | "several simulations" | `Trajectory` with x (M, K, D) | M | Same concept. |
| `ContextForecast(t, states, status, model, latency, kind, tuned, fallback, message, selection)` | result of one context forecast | "the forecast and its model" | `Trajectory` + `.model`, `.selection`, `.timing` | M | `kind`, `tuned`, `fallback` and `message` duplicate `type(model)` and the `selection` fields. |
| `BatchContextForecast(members)` | stacked ContextForecasts | — | `Trajectory` with `.models` | M | A third batch wrapper. |
| `Latency(fit, tune, rollout)` | wall-clock seconds | "timing" | `Trajectory.timing` dict | M | Systems vocabulary; a dict suffices. |
| `RolloutStatus(ok, message, t_last_valid, n_valid, nfev)` | per-member outcome | "did the simulation succeed, and how far" | `SimulationStatus` (not top level) | R + P | Glossary. |
| `.states` | (K,D) / (M,K,D), NaN after failure | "x(t)" | `.x` (alias `.states`) | R | Notation, like `sol.t`. |
| `.t`, `.ok`, `.message`, `.t_last_valid`, `.n_valid`, `.nfev`, `.as_dict()` | as named | as named | same | K | Clear; SciPy names. |
| `interpolate_control(tu, u, kind)` (top level) = `controls.interpolate` | u(t) without extrapolation | "interpolate the input" | `sindy.controls.interpolate(t, u, kind)` | P + R | Two names for one function. `tu` is invented. |
| `kind="linear" \| "zoh" \| "cubic"` | interpolation | "linear / hold / spline" | same (also accept `"hold"`) | K | zoh is the standard control term. |
| `ControlRangeError` | input requested outside its known times | "input unknown at this time" | `sindy.controls.ControlRangeError` | P | Rarely caught; one path. Tutorial 06 uses both spellings. |
| `controls.as_function`, `jumps_inside`, `held_on`, `at_grid` | zero-order-hold internals | — | `_`-prefixed | P | Look public. |
| `save(model, path)`, `load(path, library, differentiation)` | JSON round trip (C8 format 2) | "save / load a model" | same | K | Clear. |
| `io.to_dict`, `from_dict`, `FORMAT`, `FORMAT_VERSION`, `READABLE` | advanced serialization | — | same, in `sindy.io` | K | — |
| `baselines.Persistence` | y_{k+j} = y_k | "persistence forecast" | same | K | Standard forecasting term. |
| `baselines.LinearAR(order, alpha, intercept)` | ridge AR(L) | "autoregressive model" | `LinearAR(lags, alpha, intercept)` | R | `lags` everywhere (glossary); `.lags` and `.order` hold the same value today. |
| `baselines.*.fit(y, dt, t, *, feature_names)` / `.forecast(window, steps)` | baseline forecasters | — | `fit(x, t)` / `forecast(x_recent, steps)` | R | Same conventions as the models. |

### 5.3 Libraries

| Current name | Actual functionality | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|
| `Polynomial(degree, include_bias, interaction_only, include_interaction)` | monomials up to degree | "polynomial terms" | same | K | Standard; sklearn and PySINDy argument names. |
| `Fourier(n_frequencies, include_sin, include_cos)` | sin(kx), cos(kx) | "Fourier terms" | same | K | Standard. |
| `Custom(functions, names, interaction_only, include_bias, arities)` | user functions on input combinations | "my own functions" | `Custom(functions, function_names, ...)` | K + R (one arg) | PySINDy's own name for the argument. It removes the clash with the `names()` method, which forces the field `names_` (visible in repr). |
| `FunctionLibrary(function, column_names)` | callable f(X) → Θ with fixed names | "my own Θ function" | `Custom.from_function(f, term_names)` | M | Satisfies C4. Its name sits too close to `Custom`, and no doc uses it. |
| `Tensor(libraries)` | row-wise products | "products of terms" | `a * b` (class in `sindy.libraries`) | P | Two ways to do one thing. |
| `Subset(library, inputs)` | library on selected inputs | "only on x and y" | `lib.on([0, 1])` (class in `sindy.libraries`) | P | Same. |
| `Concat` (unexported, result of `+`) | column concatenation | "add terms" | `a + b` | K + F | `__add__` lacks a type check (defect D2). |
| `parameterized(feature_library, parameter_library, n_states, n_parameters)` | SINDy-CP library | "parameter-dependent library" | `sindy.libraries.parameterized` (keyword-only) | P | A 5-line convenience whose argument order is the reverse of the output order. |
| `Library.names(input_names)` | display names | "term names" | `term_names(variable_names)` | R | The model calls them `term_names`. |
| `Library.terms(d)`, `n_terms(d)`, `exponents(d)` | canonical terms / count / exponents | as named | argument `d` → `n_inputs` | R (arg) | `d` is the derivative order elsewhere. |
| `Library.transform(x, columns)`, `params()`, `replace()`, `.on()`, `+`, `*` | protocol | — | same | K | C4; consistent across blocks. |
| `poly_exponents`, `n_poly_terms`, `poly_name`, `eval_monomials`, `arity`, `from_params` | helpers | — | `_`-prefixed | P | Look public. |
| `PDELibrary(function_library, derivative_order, include_bias, include_interaction, multiindices, method, order)` | strong-form PDE library | "PDE library" | same; `multiindices` → `derivatives` (also accepting `["xx", "yy"]`) | K + R (one arg) | PySINDy name. Scientists write u_xx rather than multi-indices. `order` is the accuracy order, consistent with the glossary. |
| `PDELibrary.transform_field`, `derivative_fields`, `derivatives` | protocol internals | — | `transform(u, grid=)`; others private | R / P | Unifies with `Library.transform`. |
| `WeakPDELibrary(..., n_windows, window, p, seed, method, order)` | weak-form library | "weak SINDy library" | same; `n_windows` → `n_test_functions`, `window` → `window_size` | K + R | WSINDy literature: one test function per box. `window` has five meanings in the package. `p` matches the math (1 − s²)^p. |
| `WeakPDELibrary.strong` | equivalent PDELibrary | "strong-form version" | `strong_form` | R | A bare adjective. |
| `.weak_rows`, `.windows`, `.window_sizes` | weak internals | — | private | P | Already reported in `pde_info`. |

### 5.4 Optimizers and ensembles

| Current name | Actual functionality | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|
| `STLSQ(threshold, alpha, max_iter, normalize_columns, unbias, initial_guess, threshold_units, sparse_ind)` | sequentially thresholded least squares with ridge | "STLSQ" | same | K | Brunton 2016. |
| `STLSQ.threshold`, `alpha`, `max_iter`, `normalize_columns`, `unbias`, `initial_guess` | λ, ridge α, ... | as named | same | K | Literature and PySINDy names; document that `alpha` is ridge here but L1 in Lasso. |
| `STLSQ.threshold_units` | normalized vs physical λ (only with `normalize_columns=True`) | "is the threshold in data units?" | decide Q-08, then remove | K now, X later | An invented second axis; it waits on the Q-08 study. |
| `STLSQ.sparse_ind` | terms that **are** thresholded | "always keep these terms" | `keep_terms` (complement; names later) | R | Inverted polarity and an abbreviation. compat keeps `sparse_ind`. |
| `STLSQ.fit(theta, y, sample_weight)` | one regression → `Result` | "fit coefficients" | same | K | C4. |
| `STLSQ.fit_group`, `Ensemble.fit_blocks`, `Ensemble.fit_group` | protocol hooks for multi-trajectory fits | — | `_fit_shared_terms`, `_fit_trajectories` | P | Never called by users; "group" suggests group lasso. |
| `SR3(lam, regularizer, nu, tol, max_iter, normalize_columns, unbias, initial_guess, weights)` | relax-and-split | "SR3" | same | K | Champion 2020; λ and ν as in the papers. |
| `SR3.regularizer` values incl. `"weighted_l0/l1/l2"` | penalty choice | "L0 / L1 penalty" | `"l0"`, `"l1"`, `"l2"`; `weights=` implies weighting | R (values) | Two switches that must agree; removes two error paths. |
| `SR3.weights` | per-coefficient penalty weights | "penalize some terms less" | `penalty_weights` \| keep | R (open) | Easy to confuse with `sample_weight`. |
| `SR3.l0_weight(threshold, nu)` | λ that gives an L0 threshold | "SR3 with threshold 0.1" | `SR3.from_threshold(threshold, nu)` | R | Returns λ, not a weight; select.py reimplements the formula. |
| `ConstrainedSR3(..., constraint_lhs, constraint_rhs, constraint_order, project_output, inequality_constraints)` | SR3 with C·vec(Ξ) = d | "constrained SR3" | same class | K | Literature and PySINDy name. Merging it into SR3 is possible but not recommended (it is a recognised method name). |
| `constraint_order="feature" \| "target"` | layout of vec(Ξ) | "term-major or equation-major" | values `"term"` \| `"equation"` (old values as aliases) | R (values) | ML words; "feature" conflicts with the glossary. |
| `project_output` | return the KKT solution that satisfies the constraints | "enforce constraints exactly" | `enforce_constraints` | R | Names the effect, not the mechanism. |
| `inequality_constraints` | only raises | — | — (compat keeps it) | X | An argument whose only behaviour is an error. |
| `reorder_constraints(c, n_features, output_order)` | convert C between layouts | "convert a PySINDy constraint matrix" | `sindy.compat.reorder_constraints` | P | A migration helper; `n_features` means terms here. |
| `Lasso(alpha, max_iter, tol, ...)` | L1 coordinate descent | "Lasso" | same | K | sklearn name. |
| `Result(coef, support, status)` | return of every `fit` | "fit result" | `Result(coefficients, support, status)` | R (field) | Same word as the model. |
| `SolverStatus` (top level) | solver diagnostics | "solver status" | `sindy.optimizers.SolverStatus` | P | Reached as `model.status.solvers`. |
| `SolverStatus.objective` | SR3 objective history, but **Lasso's duality gap** | — | `objective` (SR3) + `duality_gap` (Lasso) | R | One field with two meanings. |
| `SolverStatus.state/iterations/message/rank/cond/near_threshold/...`, `ok`, `rank_deficient` | diagnostics | as named | same | K | C5. |
| `ConvergenceWarning` | solver did not converge | "convergence warning" | same | K | sklearn name. |
| `RANK_CERT`, `GRAM_COND_MAX` | Cholesky-gate constants | — | same | K | Named in C5. |
| `lstsq_svd`, `prox`, `penalty`, `warn_if_not_converged`, `THRESHOLD_UNITS`, `REGULARIZERS`, `from_params` | internals | — | `_`-prefixed | P | Look public. |
| `Ensemble(optimizer, bagging, library_ensemble, n_models, n_subset, with_replacement, n_candidates_to_drop, aggregator, seed)` | E-SINDy wrapper | "ensemble SINDy" | `Ensemble(optimizer, bagging, library_bagging, n_models, n_samples, with_replacement, n_terms_to_drop, aggregator, seed)` | K + R (3 args) | Fasel et al.: "library bagging". "n_subset" reads as a count of subsets. "Candidate" is a fourth word for term. |
| `EnsembleResult.coef_list`, `.inclusion` | (n_models, P, D); fraction nonzero | "all bootstrap coefficients"; "inclusion probability" | `member_coefficients`, `inclusion_probability` | R | Literature term; `_list` names a type that is not a list. |

### 5.5 Differentiation

| Current name | Actual functionality | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|
| `FiniteDifference(order, d, boundary)` | Fornberg finite differences on any grid | "finite differences" | `FiniteDifference(order, derivative_order, boundary)` | K + R (one arg) | `d` needs a gloss in its own error message; PDELibrary says `derivative_order`. |
| `__call__(x, dt)` | derivative; `dt` may be an array of times | "differentiate x with respect to t" | `__call__(x, t)` | R (arg) | The name `dt` is wrong when it holds times; C4 writes `differentiate(X, t)`. |
| `.apply(x, dt)` | returns (x_dot, x_used) for the model | — | `_apply` | P | A second public method per class that says nothing. |
| `finite_difference(x, dt, order, d, boundary, t)` (top level) | function form | "derivative of my data" | `sindy.differentiation.finite_difference` | P | Two top-level ways. |
| `SmoothedFiniteDifference(order, d, boundary, window_length, polyorder, regress_on_smoothed, smoother)` | Savitzky–Golay smoothing, then FD | "smooth, then differentiate" | same, with `derivative_order` | K | PySINDy name; scipy's argument names. Its docstring points to SavitzkyGolay. |
| `SavitzkyGolay(left, right, order, iwindow)` | local polynomial fit, first derivative | "Savitzky–Golay derivative with a 1 s window and a cubic" | `SavitzkyGolay(window, degree, window_samples)` (`left`/`right` kept as keywords for asymmetric windows) | K + R (args) | Here `order` is the polynomial degree, the opposite of FD. `iwindow` is opaque. |
| `fornberg_weights`, `savgol`, `from_params` | internals | — | `_`-prefixed | P | — |

### 5.6 PDE, forecasting, selection (functions and objects not covered above)

| Current name | Actual functionality | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|
| `Grid(*coords, periodic, names)` | rectilinear grid | "spatial grid" | `Grid(*coords, periodic, axis_names)` | K + R (one arg) | `names` is ambiguous next to state names. |
| `Grid.uniform`, `ndim`, `shape`, `spacing`, `period` | as named | as named | same | K | NumPy-like. |
| `Grid.axis_weights`, `cell_weights` | trapezoid weights | "integration weights" | `quadrature_weights(axis=None)` | M | Two methods for one concept, and a duplicate of `weak.trapezoid_weights`. |
| `Grid.axis_index`, `transpose`, `params` | internals | — | private (`params` kept) | P | — |
| `to_canonical(u, layout)` (top level) | permutes a "btxyzc"-labelled array | "reorder my array to (time, space, channel)" | `fit(..., layout=)` and `sindy.pde.reorder` | R + P | "Canonical" is internal jargon; the letters are good. |
| `pde.derivative_along(f, grid, axis, d, method, order, array_axis)` | spatial derivative along one axis | "∂u/∂x on my grid" | `pde.derivative(f, grid, axis, derivative_order=1, method, order)` | R | Consistent derivative-order and accuracy names. |
| `pde.partial(f, grid, alpha, ...)` | mixed derivative | "∂²u/∂x∂y" | `pde.derivative(f, grid, alpha=(1, 1))` | M | Shadows `functools.partial`. |
| `pde.as_field`, `as_fields`, `derivative_name`, `fit_fields`, `predict_fields`, `score_fields`, `AXIS_NAMES`, `METHODS` | glue and validation | — | private | P | Methods of SINDy written as public functions. |
| `weak.bump`, `bump_integral`, `trapezoid_weights`, `axis_vector`, `quadrature_degree`, `GROWTH` | test-function and quadrature numerics | — | private (`bump_integral` used only by a test) | P | Not user tasks. |
| `sindy.forecast(context, horizon, dt, t, *, u, u_future, kind, lags, tune, library, optimizer, differentiation, **fit_kw)` | per context: fit (or tune) on the context only, predict `horizon` steps, time it | "fit on this data, then predict the next N steps" | `sindy.forecast(x, t, *, steps, model="continuous", lags=None, u=None, u_future=None, tune=False, ...)` | K + R (args) | Your M6 interface, kept top level. "Context" is ML vocabulary. `horizon` becomes `steps`, matching `simulate`. `kind="state"` becomes `model="continuous"`, matching `SINDy.kind`. |
| `forecasting.delay_windows(y, lags, reach)` | delay-embedding matrix | "time-delay embedding" | private (bench import path) | P | `reach` means something else in select. |
| `forecasting.ExperimentalWarning` | first-use warning for experimental features | — | same, in `sindy.forecasting` | K | A filterable category. |
| `forecasting.KINDS`, `DEFAULT_LAGS` | constants | — | private (document the values) | P | — |
| `select.tune(x, dt, t, *, 32 more)` | full selection pipeline | "tune SINDy" | `select.tune(x, t, *, objective, ...)` | K (slimmed, renamed args) | §3.8. |
| `select.split`, `Split`, `Fold`, `Segment`, `reach`, `candidate_pool`, `evaluate`, `tune_context`, `CRITERIA`, `TOLERANCE`, `MAX_ERROR` | research harness | — | private (one documented internal path for sindy-bench) | P | `candidate_pool` and `evaluate` take a private `_Data` as their first argument. |
| `select.purge_for` | purge for a pool; disagrees with `tune`'s inline computation | — | — | X | Unused by the package and inconsistent with it (defect D9). |
| `select.select(results, criterion, rule, tolerance)` | re-apply a rule to a report | "re-select with another rule" | `SelectionReport.choose(...)` | M | More discoverable. |
| `SelectionReport` | result on `model.selection` | "tuning report" | same | K | Fields renamed (§3.8). |
| `rule="auto" \| "1se" \| "tolerance" \| "min"` | eligibility rule | "one-standard-error rule" | same | K | glmnet's `1se`. Suggest it when the user passes `"1-se"`. |
| `n_thresholds`, `thresholds`, `alphas`, `degrees`, `differentiations`, `n_folds`, `n_origins`, `n_bootstrap`, `seed`, `tolerance`, `test_fraction`, `refit`, `validation`, `horizons` | candidate grid and scoring settings | as named | same (`alphas` → `ridge_alphas`) | K | Natural words. `alphas` means only STLSQ ridge, not Lasso's α. |

---

## 6. Redundant APIs, unnecessary abstractions and inconsistent conventions

**Two ways to do one thing** (each pair collapses to the first item):
- `fit(x, t)` vs `fit(x, dt=)`/`fit(x, t=)` with the "exactly one" rule implemented three times;
- `model.simulate` vs `model.forecast` vs `sindy.simulate(model.rhs(), ...)`, with three
  initial-row conventions;
- `a * b` vs `Tensor`, `.on()` vs `Subset`, `Custom` vs `FunctionLibrary`, and the operators vs
  `parameterized`;
- `FiniteDifference()(x, t)` vs `finite_difference(x, ...)`, and `__call__` vs `apply`;
- `interpolate_control` vs `controls.interpolate`, and two import paths for `ControlRangeError`;
- `DiscreteSINDy` vs `HistoryModel(lags=1)`;
- five forecast result types;
- `ContextForecast.{kind, tuned, fallback, message}` vs `model` and `selection`;
- `pde.partial` vs `pde.derivative_along`, and `Grid.axis_weights` vs `weak.trapezoid_weights`;
- `WeakPDELibrary.windows()` vs `pde_info`;
- `select.select` vs a report method, and `purge_for` vs the inline purge;
- two complete tuning engines (`evaluate` for SINDy, `_tune_map` for maps);
- `FitStatus.solver` vs `solvers[0]`, `n_controls` vs `len(control_names)`, and `LinearAR.lags`
  vs `.order`;
- `regularizer="weighted_l1"` plus `weights=`;
- `constraint_order="target"` vs `reorder_constraints`;
- `SR3.l0_weight` vs select's inline formula.

**Unnecessary abstractions:**
- `Latency`; `Segment`/`Fold`/`Split` as public dataclasses;
- `BatchForecast` and `BatchContextForecast` as separate types;
- the forecasting "paths" taxonomy (state/history/context/direct) in the guide: scientists
  choose a *model type*, not a path;
- `threshold_units`, which waits on Q-08;
- the `inequality_constraints` argument, which only raises;
- the hidden protocol `hasattr(opt, "fit_blocks")`.

**One name, several concepts:**
- `window`: forecast input, weak box size, weak box count, DirectForecaster sample count,
  smoothing window;
- `order`: accuracy order, SavitzkyGolay degree, LinearAR lags;
- `d`: derivative order vs number of library inputs;
- `kind`: control interpolation, model time type, forecasting selector, split type;
- `method`: ODE integrator vs spatial differentiation (low priority; kept);
- `horizon`/`horizons`: forecast length vs validation lengths vs direct-forecaster lead times;
- `reach`: delay target offset vs stencil half-width;
- `alpha`: ridge in STLSQ vs L1 in Lasso (kept: literature);
- `u`: input everywhere except the PDE field in one message;
- "feature": state names (`feature_names`) vs library terms (PySINDy, variants.md).

**One concept, several names:**
- derivative order: `d` or `derivative_order`;
- polynomial degree: `degree`, `polyorder`, SavitzkyGolay `order`;
- term names: `names()`, `names_`, `column_names`, `term_names`, "candidates", "features";
- coefficients: `coef`, `coef_list`, `coefficients`;
- state data: `x`, `y`, `context`;
- default names: `x0..` in SINDy vs `y0..` in HistoryModel;
- validation spelling: `validation`, `valid_fraction`, `n_valid_blocks`;
- `summary()` vs `summary_lines()`;
- the lhs display: `(x)'`, `(u)'`, `(y0)[k+1]`;
- forecast time origin: absolute (context) vs relative to the window end (history) vs relative
  to x0 (model).

**Property/method mix:** `coefficients`, `support`, `terms`, `term_names` and `feature_names` are
properties, while `equations()`, `params()` and `summary()` are methods. The rule is in §2
(rule 5).

---

## 7. Defects found during the audit (all reproduced by the lead)

| # | Defect | Evidence | Proposed fix |
|---|---|---|---|
| D1 | `sindy.fit(u, dt, grid=g)` with the default library silently fits a pointwise `Polynomial(2)` per grid point and prints `(u)' = 0.000` | ran: terms `['1', 'u', 'u^2']` | Default `PDELibrary()` when `grid=` is given (a behaviour change, so it needs a decision record) |
| D2 | `Library.__add__` has no type check: `Polynomial(2) + 3` builds a `Concat` and fails later with `AttributeError: 'int' object has no attribute 'n_terms'` | ran | Return `NotImplemented`, like `__mul__` |
| D3 | docs/guide/variants.md:20 uses `model.solver_status`, which does not exist | ran: `hasattr == False` | `model.status.solver.constraint_residual` |
| D4 | variants.md:125-126 uses `model.ensemble.coef_list`, but `model.ensemble` is a dict | read model.py:343-351 | Return an object, or fix the docs |
| D5 | variants.md:124 and :151: `.fit([x1, x2], t=dt)` with a scalar raises ValueError | ran | `dt=dt` (or the v2 `t` rule) |
| D6 | `import sindy.simulate as s` gives the function, not the module | ran | Private module name |
| D7 | `_validate.time_step` is dead code and claims irregular sampling is unsupported (it is supported) | grep: definition only | Delete |
| D8 | `_forced_split` is defined twice (optimizers.py:642, :682); the first is shadowed | read | Delete the first |
| D9 | `select.purge_for` is unused by the package and disagrees with `tune`'s purge (it omits the reference reach); used by one test | grep; test_m6b_selection.py:131 | Remove (and the test) |
| D10 | docs/EXCLUSIONS.md:50 says native code exposes a `solver=` argument; STLSQ has none | read | Correct the sentence |
| D11 | `SolverStatus.objective` holds an objective history (SR3) but a duality gap (Lasso) | read optimizers.py:1019, 1033 | Separate field |
| D12 | The README and quickstart teach the long constructor form; the README status line is stale (M6) | read | Lead with `sindy.fit` |
| D13 | Stale or wrong text in user messages: "planned for M5" (PDEs shipped), "irregularly sampled ... planned M4", a dead "selection stream B of M6" branch | read _validate.py:38, forecasting.py:563 | §8 |

D1–D5 and D10 are fixable within v1 without renaming anything (D1 changes a default, so it needs
a decision record). They are listed here for the implementation step; none was fixed during this
review.

---

## 8. Error messages, warnings and docstrings

**Policy (K11):**
- Docstrings shown by `help()` describe behaviour in plain language. Tracker IDs (PR-08, MOD-06,
  DSC-01..05, CA-5.15, review M4 n-2, ...) move to `#` comments.
- Error messages say what was wrong, show the value received, and say what to do.
- C7 requires unsupported-feature errors to name their FEATURE_MATRIX ID. The ID stays, as a
  trailing `[FEATURE_MATRIX X]`. Milestones, plan sections, review IDs, decision IDs, repository
  paths and environment names are removed.
- Governance vocabulary is replaced: "frozen-default" → "default settings"; "sealed" → "test set";
  "purge" → "gap"; "validation unit" → "validation block or trajectory"; "rollout" → "simulation";
  "context forecast" → "forecasting N steps ahead".

Representative rewrites (the appendices list about 80):

| Where | Current | Proposed |
|---|---|---|
| model.py:134 | `dt must be a scalar, or (for a list of trajectories) a list with one dt per trajectory; pass sample times as t=` (raised by `sindy.fit(X, t)`) | accept the array; otherwise "the second argument is the time: an array of sample times or the step as a number" |
| model.py:125 | `the sampling interval is required: pass dt= or t= (PySINDy's silent default t=1 was removed upstream too)` | "fit needs the sample times: pass t (an array of times, or the time step). For a discrete-time map use sindy.DiscreteSINDy()." |
| model.py:1058 | `['refit'] only apply with tune=True` | "refit only applies when tuning; pass tune=True (or tune='forecasting')" |
| (TypeError via sindy.fit) | `SINDy.fit() got an unexpected keyword argument 'degrees'` | "degrees= is a tuning option; pass tune=True" |
| _validate.py:38 | `... spatial PDE layouts) is not supported (FEATURE_MATRIX DAT-09/PR-04, planned for M5).` | "x has shape (10, 5, 2, 1); expected (T, D), a list of (T, D) arrays, or (B, T, D). For PDE data pass grid=sindy.Grid(...) [FEATURE_MATRIX DAT-09]" |
| select.py:1018 | `frozen-default fallback: too few samples for a reliable split (need >= N training and >= M validation samples per unit); fitted the base configuration ...` | "not enough data to tune (need >= N training and >= M validation samples); fitted the default settings on all data instead" |
| select.py:217 | `{X} declares no reach: assuming 10 samples for the purge` | "cannot tell how many neighbouring samples {X} uses; assuming 10 for the gap between training and validation data" |
| optimizers.py:909 | `inequality constraints (FEATURE_MATRIX OPT-18) need a QP solver (cvxpy) ... (CONTRACTS C9, D-0014 Q-09) ... sindy-bench/adapters/pysindy_ref.py (sindy-ref environment)` | argument removed natively; compat: "inequality constraints are not supported (they need a QP solver); use PySINDy's ConstrainedSR3 [FEATURE_MATRIX OPT-18]" |
| optimizers.py:505 | `NotImplementedError: regularizer 'weighted_l1' needs per-coefficient weights ... (FEATURE_MATRIX OPT-13)` | case removed (weights imply weighting) |
| weak.py:376 | `n of N weak quadrature vectors fell back to plain trapezoid (moment correction would amplify the weights > 4x)` | "weak form: n of N integrals use plain trapezoid weights because the windows are too short for p=4; use a smaller p or a larger window_size" |
| forecasting.py:157 | `window must hold the last 2 observation(s) ...` | accept ≥ L rows; otherwise "need at least 2 recent samples, got 1" |
| optimizers.py:276 | `threshold must be non-negative` | "threshold must be non-negative, got -0.1" (same for all value checks) |

---

## 9. Tutorials, examples and guides

| Item | Finding | Proposal |
|---|---|---|
| README, examples/quickstart.py | Teach the long constructor form first; the status line is stale | Lead with `sindy.fit(X, t)` / `equations()` / `simulate()` / `coefficients()` |
| Tutorial 01 | Already uses `sindy.fit` (the right first example) | Rename to "01_fit_and_simulate"; use `simulate` |
| Tutorials 02, 03, 10 and docs/guide/forecasting.md | Teach "state / history / context / direct paths" as equals; 03 asserts benchmark latencies | Order by model type: (1) fit + simulate, (2) `DiscreteSINDy(lags=)` for partial observations, (3) `sindy.forecast`, (4) experimental direct forecasting. Move latency checks to a bench test |
| Tutorial 04 | Reads one coefficient as `coefficients[term_names.index("v"), feature_names.index("v")]`; prints `r['sparsity']` under "threshold" and `rep.selection['bound']` | `rep.summary()`; the renamed fields. A labelled accessor is open question O-6 |
| Tutorial 06 | Uses `sindy.controls.ControlRangeError` and `sindy.ControlRangeError` | One path |
| Tutorial 08, examples/pde_burgers.py | Print `"(u)' ="` by hand; build `SINDy(lib, opt).fit(...)` | Rely on the `u_t =` display; one-call `sindy.fit(u, t, grid=...)` |
| docs/guide/variants.md | Title "(M5c)"; four broken examples (D3–D5); 60 lines of review history in a user guide | Retitle; fix; move the history to research/ |
| docs/guide/selection.md (244 lines), docs/pde.md | Mix the user guide with protocol records and numerics internals (`axis_vector`, `GROWTH`) | A short user page plus a methods appendix |
| Tutorial 09 (compat) | Correct; PySINDy names by design | Keep |

---

## 10. How the API design supports the 4,000–5,000 SLOC goal

### 10.1 Mechanism

The redesign shrinks code for structural reasons, not cosmetic ones:

1. **One model object with one Ξ.** The `trajectory=` plumbing through seven methods disappears
   once per-trajectory access is `model[i]`, which returns an ordinary model. That removes
   `_coef_for`, `_score_member`, most of `_members`, and the per-trajectory branches in
   `equations`, `print`, `summary` and `_predict`.
2. **One result type and one time convention.** This removes the re-wrapping layers between
   `simulate`, `model.forecast`, the context path and the batch types (`_drop_first`, the
   `include_initial` branches, `ContextForecast.forecast`, `Latency`).
3. **One model family for discrete maps.** `DiscreteSINDy(lags=)` replaces `_DelayForecaster`,
   `_DelaySINDy`, `_fit_delay_map` and ten delegating properties.
4. **One tuning engine** that scores any candidate through its own `simulate()` and
   `predict_derivative()`. It deletes `_tune_map`, `_map_model` and `_map_rows`, which duplicate
   split, fallback, pool thinning, horizon clipping and simulation scoring.
5. **A smaller frozen surface.** About 40 native public objects instead of 94 means internals can
   be refactored, by RSI-I or by people, without touching the contract. Under the current
   contract every internal-looking public helper (`weak.axis_vector`, `select.Fold`, ...) is
   frozen.

### 10.2 Estimate (de-duplicated across the three audits and the M8a architecture proposal)

Current shipped SLOC: 6,477, of which the core is about 5,246 and compat 1,231 (M8a ARCHITECTURE_PROPOSAL.md).

| Area | Proposals | Core SLOC change |
|---|---|---|
| Selection | one tuning engine; harness dataclasses → tuples; remove `purge_for`, `lags`, `**unsupported`; one thinning helper; report method | −210 to −250 |
| Forecasting | HistoryModel → `DiscreteSINDy(lags=)`; five result types → one; `sindy.forecast` reduced to about 25 lines (fit + simulate + timing) | −300 to −330 |
| Model and simulation | single `t`; dead `time_step`; `n_controls`, `FitStatus.solver`; `weights` → bool | −45 to −55 |
| Optimizers and ensemble | dead `_forced_split`; `inequality_constraints`; weighted regularizers; sparsity protocol instead of isinstance chains in select; one `_from_params`; one ensemble draw loop | −70 to −80 (−15 more after Q-08) |
| Differentiation and libraries | one `apply`; SmoothedFiniteDifference as FiniteDifference plus smoother; FunctionLibrary folded | −35 to −40 |
| PDE and weak | `derivative` merge; private helpers; shared trapezoid; field glue through the shared row builder | −55 to −105 |
| Architecture items without API impact (M8a proposal) | shared validation layer, generic params round trip, integer checks | −85 to −155 |
| **Subtotal, recommended path** | | **≈ −800 to −1,000** |
| After the `trajectory=` deprecation ends | per-trajectory plumbing | −70 to −90 more |
| Deprecation alias table (one minor version) | temporary | +60 to +100 |

- **Result:** the core goes from about 5,250 to **about 4,200–4,400 SLOC**, with every capability
  kept. The estimates are the auditors' and are unverified until implemented; the error band is
  wide.
- **Package total with compat inside:** about 5,400–5,600. The compat layer barely shrinks
  (perhaps −30 to −60), because PySINDy's spellings stay its job.
- **To reach 4,000–5,000 for the whole package:** move compat into a separate optional
  distribution (for example `sindy-compat`, or an extra), or stop counting it as core. Behaviour
  cuts do not close the gap: simplifying the constraint blow-up check (−120 to −150), moving
  DirectForecaster out (−120), dropping AIC/BIC (−35) and the special zero-order-hold rk4 path
  (−45 to −55) together give about −320 to −360, which still leaves about 5,050–5,300 with compat.
  Those cuts are scientific and behaviour decisions, and none is recommended here.
- **Not a lever:** renames and privatization (beyond the merges above) change surface, not SLOC.

---

## 11. Contracts, migration and compatibility

### 11.1 What changes in the contracts

| Contract | Change needed for the recommended v2 |
|---|---|
| API_v1.json | New snapshot API_v2.json (names, signatures, result fields). v1 names kept as aliases for one minor version. |
| C1 shapes | Accept single-channel PDE fields without the channel axis (optional; K10). |
| C2 coefficients | Unchanged (P × D). `coefficients()` becomes a method. |
| C3 modes | Value `"shared_terms"` (alias `"shared_support"`). |
| C4 independent operations | Unchanged in substance. `differentiate(x, t)` matches the doc. |
| C5 status | Unchanged: every fit and simulation carries a status. `Trajectory.status`; `SimulationStatus` is the renamed `RolloutStatus`. |
| C7 errors | Unchanged: the FEATURE_MATRIX ID stays in unsupported-feature errors. |
| C8 serialization | Format 3 writes renamed keys (e.g. `derivative_order`); formats 1–2 still read. |
| Defaults | D1 changes the default library when `grid=` is given: a behaviour change that needs a decision record. |

### 11.2 Migration

- **A single mapping table** (`sindy/_deprecated.py`, about 60–100 SLOC) for one minor version.
  Each old name warns with its replacement. Then the table is deleted.
- **Bench and compat migrate in the same change.** sindy-bench imports native internals from 30
  files (e.g. `pde.derivative_along` 11×, `select.tune_context` 3×, `select.evaluate`,
  `select._unit_scores`). Privatized names get one documented internal path
  (`sindy._internal`), marked unstable and for the benchmark only.
- **Re-freeze gate:** a versioned re-freeze of the API snapshot and the bench adapters (the frozen
  M7 bench manifest lists those adapters). Its gate is the M8a G2 rule: bench outputs bitwise
  identical to the M7 v2 baselines on all 4,540 cases, plus the contract tests. Renaming must not
  change a single number.
- **Order:**
  1. v1-compatible fixes first: D1–D5 and D10, accept arrays in the `dt` slot, add `simulate`,
     add `model[i]`;
  2. the renames, behind aliases;
  3. the merges (results, HistoryModel, tuning engine);
  4. privatization;
  5. alias removal.

  Each step goes through the M8a gates.

### 11.3 Risks

- **Churn for existing callers.** sindy-bench, compat, 11 tutorials, the guides and the tests all
  change. The bitwise re-freeze gate controls the numerical risk, but the work is large.
- **Benchmark comparability.** The frozen M7 protocol names native calls in its adapters. A v2
  must leave the frozen v1 evidence untouched and declare the adapter changes, as D-0031 did for
  the runner.
- **`coefficients()` as a method breaks every `model.coefficients[...]`** unless the shim is used.
  The shim is a small piece of cleverness that must be removed on schedule.
- **Over-merging.** Folding HistoryModel into DiscreteSINDy adds a lag-embedding branch to
  DiscreteSINDy (about +40 lines in model.py, counted in §10.2). Merging ConstrainedSR3 into SR3 was
  rejected for this reason.
- **The SLOC estimates are unverified.** They should be measured per step with the existing
  trajectory tooling, like the M8a snapshots.

---

## 12. Open questions for our discussion

| # | Question | Options | Recommendation |
|---|---|---|---|
| O-1 | Deprecation aliases or a clean break? | (a) aliases for one minor version, then removal; (b) clean break now (the package is unreleased, 0.2.0.dev0, and its only consumers are our bench and compat) | (a), because the frozen bench adapters and the RSI-I baseline depend on v1 names. (b) would be fine if bench and compat migrate together and you accept a hard re-freeze. |
| O-2 | Orientation of `coefficients()` | (a) P × D (Ξ, as in Ẋ = ΘΞ; native today); (b) D × P (PySINDy's `coefficients()`, rows = equations) | (a), documented; compat keeps D × P. |
| O-3 | Per-trajectory modes | (a) one model with `model[i]` (recommended); (b) `fit` returns a list of models for `independent` and `shared_terms` | (a). (b) saves about 70–90 SLOC more but changes C2/C3/C8 and loses single-call batched simulation. |
| O-4 | Name of the result type | `Trajectory` \| `Simulation` | `Trajectory`: it fits forecasts and simulations alike. |
| O-5 | Tuning options | keyword arguments (recommended) \| a `TuneOptions` object | keywords: fewer concepts, plus targeted errors. |
| O-6 | Reading one coefficient by name | (a) none: `coefficients()` plus `term_names`; (b) `model.coefficient("x y", equation="z")` | (a) for now. (b) adds a method; revisit if tutorials still need index lookups. |
| O-7 | Compat location (SLOC goal) | (a) stays in the package; (b) separate optional distribution | (b) if the 4,000–5,000 target is for the shipped package; (a) if the target is the core only. |
| O-8 | D1 PDE default library | change the default (recommended) \| keep it and raise an error instead | change: the current default gives a silent, meaningless model. |
| O-9 | Scope of the first implementation step | v1-compatible fixes only (D1–D5, D10, positional `t`, `simulate`, `model[i]`) \| the full v2 | Fixes first, through the M8a gates; then v2 after this discussion. |

Nothing has been implemented. All proposals wait for your decisions.
