> **Appendix to docs/reviews/M8b_API_NAMING_REVIEW.md.** Working inventory written by an independent read-only auditor (2026-12-28, baseline `rsi/continuous` 55b8ef168). Where the main review decides differently, the main review governs. Lead corrections are marked **[lead]**.

# M8b audit A: core workflow (model, simulate, io, controls, validation messages, baselines, docs)

Baseline: /home/mars/sindy, branch rsi/continuous (HEAD 55b8ef168), read-only. Signatures and
messages below were checked against the source and, where marked "(ran)", by short snippets with
`~/anaconda3/envs/sindy-dev/bin/python` and `sys.path.insert(0, 'src')`. Anything not checked is
marked UNVERIFIED.

Constraint reminder: the M7 freeze covers `docs/contracts/API_v1.json` (names, kinds, signatures,
defaults, dataclass fields; enforced by `tests/sindy/test_api_frozen.py`) and CONTRACTS-v0.5.
C3 freezes the mode strings `shared` / `independent` / `shared_support`. C2 freezes Ξ as P × D
(B × P × D for `independent`). C4 freezes `simulate(rhs, x0, t)`. C5 requires a status on every
fit and rollout. C7 requires unsupported-feature errors to name the FEATURE_MATRIX ID. C8 freezes
format version 2. So every "Rename" below means: a v2 name, the v1 name kept as a deprecated
alias, and a new decision record. Proposals marked **(additive)** extend v1 without breaking it.

---

## 0. Headline findings (verified)

1. **The user's target call `sindy.fit(X, t)` fails today when `t` is a time array** (ran):
   `ValueError: dt must be a scalar, or (for a list of trajectories) a list with one dt per
   trajectory; pass sample times as t=`. The second positional parameter is `dt`
   (model.py:650, 1040). `model.score(X, t)` fails the same way. PySINDy's second positional
   parameter is `t` and takes a scalar step or an array, so PySINDy users hit this immediately.
   **Fix (additive, non-breaking):** if the second positional argument is an array, treat it as
   sample times. Arrays raise today, so no working call changes meaning.
2. **There is no `model.simulate`.** The model rollout is `model.forecast(x0, steps=None, t=None)`.
   Three things share the word "forecast" and mean different things: `model.forecast` (integrate
   from a state), the top-level `sindy.forecast(context, horizon, dt)` (fit a new model on a
   context window, then predict), and the result class `Forecast`. The result of the low-level
   `sindy.simulate(rhs, x0, t)` is also a `Forecast`.
3. **Inconsistent treatment of the initial state.** `sindy.simulate` returns row 0 = x0
   (simulate.py:133). `model.forecast` drops it by default (`include_initial=False`,
   model.py:721, PR-08). The compat `simulate` keeps it. But sampled controls for
   `model.forecast` must include a row for the initial time (controls.py:132-133), while
   `DiscreteSINDy.forecast` wants exactly `steps` rows (model.py:996). So a user has to keep
   three length conventions in mind.
4. **There are five result and status types for one fit and one rollout:** `FitStatus`,
   `SolverStatus`, `RolloutStatus`, `Forecast`, `BatchForecast`. A rollout also has a third
   return shape: a list of `Forecast` when `t` is a list of grids (model.py:757-762). One result
   type, `Simulation`, plus the two status records (not exported at top level) would be enough.
5. **The top-level function `sindy.simulate` shadows the submodule `sindy.simulate`** (ran):
   `import sindy.simulate as s` gives the function. forecasting.py:17-18 says this situation was
   deliberately avoided for `forecast`, but it was not avoided for `simulate`.
6. **Internal IDs and review notes reach users through `help()`** (ran on docstrings):
   `complexity` (MOD-06), `ensemble` (ENS-01), `forecast` (PR-08), `rhs` (PR-14),
   `rollout_error` (PR-30), `score` ("upstream CA-5.15"). `DiscreteSINDy` adds "DSC-01..05" and
   "PRT-03"; the `fit` docstring adds "PR-20" and "PR-15". Some error messages show
   milestone-stale text: `as_states` says "planned for M5" (_validate.py:38-39), but PDEs shipped
   in M5.
7. **Dead code:** `_validate.time_step` (_validate.py:83-110, about 25 SLOC) is never called
   (grep: the only hit is its own definition). It still raises "irregularly sampled t ...
   planned M4".
8. **Clashes in names and notation:**
   - `feature_names` means the state-variable names here, but in PySINDy (and in the compat
     tutorial 09) `get_feature_names()` returns the library term names.
   - `u` means controls everywhere except the PDE refusal message, which calls field data `u`
     (model.py:1031).
   - `kind` means three things: control interpolation (controls.py:47), model time type
     (model.py:193), and forecasting path (forecasting.py:37).
   - `FitStatus.derivatives_supplied` also records "x_next supplied" for DiscreteSINDy
     (model.py:941, 1021).
9. **The per-trajectory modes spread a `trajectory=` argument across seven methods**
   (equations, print, rhs, predict_derivative/predict_next, forecast, score, rollout_error), plus
   about 70 SLOC of branching. `mode="independent"` is by its own docstring "each fitted exactly
   as a single-trajectory model would be" (model.py:8-9), which is the same as
   `[sindy.fit(x, t) for x in X]`.

---

## 1. Review table

Legend for the Action column: K = Keep, R = Rename (v2 + alias), M = Merge, X = Remove,
P = Make private / not top-level, A = additive change.

### 1a. Packages and modules

| Kind | Current name | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| package | `sindy` | NumPy/SciPy SINDy | "the SINDy package" | `sindy` | K | Established. |
| module | `sindy.model` | SINDy, DiscreteSINDy, fit, FitStatus, metrics | (never typed by users) | `sindy._model` (or keep) | P (low priority) | Users reach everything from the top level. A public module name only adds surface. |
| module | `sindy.simulate` | integrators (`simulate`, `rk4`, `rk4_batch`, `iterate`) and result classes | "the integrator" | `sindy._integrate` | R (module only) | Shadowed by the function `sindy.simulate` (finding 5). The module should be private. |
| module | `sindy.io` | JSON save/load, `to_dict`/`from_dict` | "saving models" | `sindy.io` | K | Clear. |
| module | `sindy.controls` | control interpolation and helpers | "inputs / forcing" | `sindy.controls` | K | Clear. Its helpers should be private (see 1h). |
| module | `sindy._validate` | boundary checks | — | — | K | Private. Only its messages matter (§3). |
| module | `sindy.baselines` | Persistence, LinearAR | "reference forecasts to compare against" | `sindy.baselines` | P (drop from top-level `__all__`, keep the module) | These are benchmarking tools. A first-time SINDy user does not need them in the top-level list. |
| module | `sindy.compat.pysindy` | PySINDy-2.1-shaped wrapper over native objects | "PySINDy drop-in" | same | K | Its role is clear and isolated. Leakage: §2.14. |

### 1b. Top-level exports in scope (`src/sindy/__init__.py`)

| Kind | Current name | Actual functionality | User's description | Proposed | Action | Rationale |
|---|---|---|---|---|---|---|
| docstring | module docstring | shows `sindy.fit(X, dt=0.01)`, `model.forecast(x0, steps=100)` | — | `model = sindy.fit(X, t)`; `model.simulate(x0, t)` | R | The first example a user sees should be the target experience. |
| function | `sindy.fit` | builds `SINDy(library, optimizer, differentiation)` and fits; `tune=True` goes to `select.tune` | "fit a SINDy model" | `sindy.fit` | K + A | Good name. Accept a positional time array (finding 1). |
| class | `SINDy` | continuous-time model | "SINDy" | `SINDy` | K | Established. |
| class | `DiscreteSINDy` | discrete map x_{k+1} = Θ(x_k,u_k) Ξ | "discrete-time SINDy" | `DiscreteSINDy` | K | PySINDy 2.x name (the compat layer mirrors it). Better than a `discrete=True` flag, because the fit signature differs: no `t`, and `x_next` instead of `x_dot`. |
| class | `FitStatus` | frozen dataclass of fit diagnostics | "fit diagnostics" | (reached via `model.status`) | P | Users never construct it. Exporting it adds a concept to the top level. Keep it importable from the module. |
| exception | `NotFittedError` | ValueError + AttributeError | "not fitted" | `NotFittedError` | K | scikit-learn name. |
| function | `r2_score(y_true, y_pred)` | R² averaged over outputs | "R²" | `sindy.metrics.r2_score` | P | Utility. The metric is already available through `model.score`. |
| function | `rmse(a, b)` | Frobenius RMS | "RMSE" | `sindy.metrics.rmse(y_true, y_pred)` | P + R(args) | Its argument names differ from `r2_score`. |
| function | `simulate(rhs, x0, t, ...)` | integrate any rhs with status | "integrate an ODE" | `simulate` | K | C4 freezes it. It matches `model.simulate`: `model.simulate(x0, t) == sindy.simulate(model.rhs(), x0, t)`. Both return row 0 = x0. |
| class | `Forecast` | (t, states, status) for one rollout | "simulated trajectory" | `Simulation` | M+R | One class for single and batch results (§2.5). "Forecast" is wrong for `sindy.simulate` output. |
| class | `BatchForecast` | (t, states (M,K,D), status tuple) | "several simulations" | `Simulation` (states (M,K,D)) | M | Same concept with an extra leading axis. |
| class | `RolloutStatus` | ok/message/t_last_valid/n_valid/nfev | "did the simulation succeed, and how far did it get" | `SimulationStatus` (not top-level) | R + P | "Rollout" is ML jargon. Scientists say "simulation" or "integration". |
| function | `interpolate_control` (= `controls.interpolate`) | u(t) from samples, no extrapolation | "interpolate the input signal" | `interpolate_control` | K | Clear. It is the only user-facing control helper. |
| exception | `ControlRangeError` | control evaluated outside its known times | "input not known at this time" | `ControlRangeError` | K | Clear. Tutorial 06 uses `sindy.controls.ControlRangeError` (06_controls.py:68). It should use `sindy.ControlRangeError`. |
| functions | `save`, `load` | JSON round trip | "save / load a model" | same | K | Clear. |
| module attr | `baselines` | see 1a | — | — | P | See 1a. |
| function | `forecast` (context path; auditor B's scope) | fit on a context, then predict | "fit on a recent window and predict ahead" | coordinate with B | — | Collides with `model.forecast` (finding 2). If the model method becomes `simulate`, the verb "forecast" belongs only to this path. |

### 1c. `SINDy` / `DiscreteSINDy` construction and shared attributes (`_Model`)

| Kind | Current name | Actual functionality | User's description | Proposed | Action | Rationale |
|---|---|---|---|---|---|---|
| ctor arg | `library=None` | default `Polynomial(2)` | "candidate functions / library Θ" | `library` | K | Shorter than PySINDy's `feature_library`, and standard in papers. |
| ctor arg | `optimizer=None` | default `STLSQ()` | "sparse regression method" | `optimizer` | K | PySINDy name. |
| ctor arg | `differentiation=None` | default `FiniteDifference()` (order 2) | "how derivatives are computed" | `differentiation` | K | Clear. |
| attr | `.library`, `.optimizer`, `.differentiation` | configuration objects | — | same | K | — |
| class attr | `.kind` | "continuous" / "discrete" | "continuous or discrete time" | `.kind` (or `.time`) | K | It is used by io and summary. Note the overloaded word `kind` (§2.9). |
| base class | `_Model` | shared code | — | `_Model` | K | Leaks only through qualnames such as `_Model.print` in `inspect`. Harmless. |
| attr | `.selection` | SelectionReport after `fit(tune=True)`, else None | "tuning report" | `.selection` | K | Clear. |

### 1d. `SINDy.fit` / `DiscreteSINDy.fit` / `sindy.fit` arguments

| Kind | Current name | Actual functionality | User's description | Proposed | Action | Rationale |
|---|---|---|---|---|---|---|
| arg | `x` | (T,D), list, or (B,T,D) | "data / state trajectory" | `x` | K | Matches the notation x. |
| arg | `dt=None` (2nd positional) | scalar step or one per trajectory | "time step" | `dt` keyword-only. The 2nd positional becomes `t` | R (v2) / A (v1) | Finding 1. In v1, also accept an array in this slot. |
| arg | `t=None` (3rd) | sample times (one array, one per trajectory, or one shared) | "time" | `t`, 2nd positional, accepts an array **or** a scalar step (as PySINDy does) | R (v2) | One time argument instead of two. `dt=` stays as an explicit alias. Removes the "pass exactly one of dt or t" error class. |
| arg | `x_dot=None` | supplied derivatives | "measured derivatives ẋ" | `x_dot` | K | Matches ẋ. |
| arg | `x_next=None` (Discrete) | supplied next states | "next states" | `x_next` | K | Matches x_{k+1}. |
| arg | `feature_names=None` | names of the **state variables** | "variable names" | `state_names` (pairs with `control_names`) \| `names` | R | It conflicts with PySINDy's `get_feature_names()` (term names). "Feature" means a library column in SINDy papers. |
| arg | `time_unit=None` | label printed in summary, never used in arithmetic | "units of t" | `time_unit` | K (low value) | Harmless. Remove it if the goal is the minimal surface. |
| arg | `u=None` (kw) | controls (T, n_u) per trajectory | "input / forcing u" | `u` | K | Matches the notation. |
| arg | `control_names=None` | control labels | "input names" | `control_names` | K | — |
| arg | `mode="shared"` | `"shared"` one Ξ; `"independent"` Ξᵢ per trajectory; `"shared_support"` common sparsity pattern, own coefficients | "one model for all runs" / "a separate model per run" / "same terms, different coefficients" | `share="all" \| "none" \| "terms"` (alternative: keep `mode` with values `"pooled" \| "separate" \| "shared_terms"`) | R | The name `mode` says nothing. "independent" vs "shared" does not say *what* is shared. "support" is regression jargon. A scientist says "the same terms in every experiment". `share="terms"` (or "support", for readers from sparse regression) reads as a sentence. See also §4.3: v2 could return a list of models for the per-trajectory variants. |
| arg | `weights="samples"` | `"trajectories"` rescales so every trajectory has equal total weight | "weight each experiment equally" | `balance_trajectories: bool = False` | R | A string option with two values that sits beside `sample_weight` reads like a second weighting argument. A boolean says what it does. |
| arg | `sample_weight=None` | per-row weights (one array per trajectory) | "sample weights" | `sample_weight` | K | scikit-learn name. |
| arg | `grid=None` | declares PDE field data | "spatial grid" | `grid` | K | (PDE semantics belong to another auditor.) |
| sindy.fit arg | `tune=False` | validation-based selection | "automatically choose threshold/library" | `tune` | K | Clear. |
| sindy.fit arg | `objective=None` (`"discovery"` \| `"forecasting"`) | selection criterion | "what I care about: correct equations or good predictions" | `objective` | K | Good words. |
| sindy.fit arg | `validation=None` | held-out data | "validation data" | `validation` | K | — |
| sindy.fit arg | `budget=None` | number of candidate fits | "how many settings to try" | `n_candidates` \| `budget` | R (weak) | "budget" could mean time or money. |
| sindy.fit arg | `horizons=None` | rollout horizons, **in steps** | "prediction horizons" | `horizons` (document "in steps") | K | — |
| sindy.fit arg | `refit=True` | refit on train + validation | "refit on all data" | `refit` | K | scikit-learn name. |
| sindy.fit arg | `**fit_kw` | passed to `SINDy.fit` (u, feature_names, mode, ...) | — | — | K | Keeps `sindy.fit` small. |

### 1e. Fitted attributes (properties) and methods

| Kind | Current name | Actual functionality | User's description | Proposed | Action | Rationale |
|---|---|---|---|---|---|---|
| property | `coefficients` | Ξ copy, (P,D) or (B,P,D) | "coefficients" | `coefficients()` method | R (open) | It matches the user's target, `equations()` (already a method), and PySINDy. Caveat: the native result is P × D (C2), the compat result is D × P; document this in both docstrings. A transition option that keeps v1 working: return an ndarray subclass whose `__call__` returns itself, so both `m.coefficients` and `m.coefficients()` work (about 8 SLOC). Otherwise this is a hard v2 break. **Open: keep the property (no break) vs method (target UX).** |
| property | `support` | boolean Ξ ≠ 0 pattern | "which terms are active" | `support` | K | Established sparse-regression term, and short. Decide property vs method together with `coefficients`. |
| property | `mode` | fitted mode string | — | `share` (follows the arg) | R | Follows 1d. |
| property | `ensemble` | dict coef_list/inclusion or None | "ensemble coefficients / inclusion probabilities" | `ensemble` | K | Acceptable. |
| property | `terms` | canonical machine terms (exponent tuples) | (rarely needed) | `terms` | K | Needed for C2. Fine as advanced. |
| property | `term_names` | display strings of the library columns | "term names" / "library functions" | `term_names` | K | Clear. These are what PySINDy calls feature names. |
| property | `feature_names` | state names | "variable names" | `state_names` | R | See 1d. |
| property | `control_names` | — | — | same | K | — |
| property | `n_controls` | `len(control_names)` | — | — | X | Redundant. No `n_states` or `n_terms` exists alongside it (inconsistent). |
| property | `status` | FitStatus | "fit diagnostics" | `status` | K | C5. |
| property | `dt` | step(s) seen in fit (list with None for irregular) | "time step" | `dt` | K | Fine. |
| property | `time_unit` | label | — | same | K | — |
| property | `complexity` | number of nonzero (term, equation) pairs | "number of terms" | `complexity` | K | PySINDy name. |
| property | `grid`, `field_info` | PDE metadata | — | `grid`; `field_info` → `pde_info` \| keep | (auditor PDE) | "field_info" does not say it is about the PDE form. |
| method | `params()` | nested config dict | "settings" | `params()` | K | Acceptable, like scikit-learn's `get_params`. |
| method | `equations(precision=3, trajectory=None)` | list of right-hand-side strings | "the equations" | `equations()` | K | Matches the target. |
| method | `print(precision, lhs, file, trajectory)` | prints `lhs = rhs` | "print the equations" | `print` | K | PySINDy name. `lhs` is standard math vocabulary. |
| method | `summary(precision)` | multi-line report string | "summary" | `summary()` | K | Optionally also make `__str__` return it, so `print(model)` is useful (today `__repr__` shows only the configuration). |
| method | `rhs(trajectory=None, u=None)` | callable f(t, x), evaluating only active terms | "right-hand side f(x)" | `rhs(u=None)` | K | Established. Argument order is inconsistent with `predict_derivative(x, u, trajectory)`; `trajectory` goes away under §4.3. |
| method | `predict_derivative(x, u, trajectory, grid)` | Θ(x,u) Ξ | "predicted ẋ" | `predict_derivative` | K | Self-explanatory, better than PySINDy's `predict`. |
| method | `predict_next(x, u, trajectory)` (Discrete) | x_{k+1} prediction | "next state" | `predict_next` | K | Pairs with `predict_derivative`. |
| method | `forecast(x0, steps, t, method, rtol, atol, include_initial, *, u, control, trajectory, max_abs, **solver_options)` | integrate the fitted model from x0 | "simulate the model from x0" | `simulate(x0, t, *, steps=None, u=None, ...)` | R (A: add `simulate`, keep `forecast` with its PR-08 semantics) | This is the target API. It frees the verb "forecast" (finding 2). `simulate` returns the full grid, row 0 = x0, like `sindy.simulate`, `solve_ivp` and PySINDy. |
| method | `DiscreteSINDy.forecast(x0, steps, *, u, trajectory, include_initial, stop, max_abs)` | iterate the map | "simulate / iterate the map" | `simulate(x0, steps, *, u=None, stop=None)` | R (A) | Same verb for both model types, as in PySINDy's `DiscreteSINDy.simulate(x0, t: int)`. |
| method | `score(x, dt, t, x_dot, *, u, trajectory, grid)` | derivative-level R² (Discrete: next-state R²) | "how well the model fits" | `score(x, t)` | K (args follow 1d) | scikit-learn and PySINDy name. Document "derivative R², not trajectory error". |
| method | `rollout_error(x, dt, t, *, u, trajectory, **forecast_kw)` | simulate from x[0] over x's times; dict rmse, nrmse, ok, t_last_valid, n_valid | "simulation error against data" | `simulation_error(x, t)` | R | "Rollout" is ML jargon. It returns a dict while every other result is a dataclass (minor). |
| repr | `SINDy(library=..., optimizer=..., differentiation=...)` | constructor repr | — | same | K | Good. |

### 1f. Simulation arguments (`model.forecast` → `model.simulate`, `sindy.simulate`)

| Kind | Current name | Actual functionality | User's description | Proposed | Action | Rationale |
|---|---|---|---|---|---|---|
| arg | `x0` | (D,) → single, (M,D) → batch | "initial condition" | `x0` | K | — |
| arg | `steps` | number of steps at the fitted dt | "number of steps" | `steps` (keyword in `SINDy.simulate`, positional in Discrete) | K | — |
| arg | `t` | output times, t[0] = time of x0; or a list of grids (returns a list) | "times" | `t` (2nd positional) | K + A | In v1, also accept an array positionally (today `forecast(x0, t_array)` raises "steps must be a positive integer"). Drop the list-of-grids variant (§2.5). |
| arg | `method="LSODA"` | scipy solver name or `"rk4"` | "integrator" | `method` | K | solve_ivp name. Accept `"RK4"` too (casing differs from "LSODA"/"RK45"). |
| arg | `rtol=1e-12`, `atol=1e-12` | tolerances | "tolerances" | same | K | Names are fine. Defaults are very tight (slow for stiff or long runs). Document them. Defaults are frozen. |
| arg | `include_initial=False` | prepend x0 | "include the starting point" | (drop in `simulate`: always included) | X (in simulate) | `simulate` aligns its output with the given `t` (finding 3). `forecast` keeps future-only. |
| arg | `u=None` | callable or samples at the output times (including t[0]) | "input signal" | `u` | K | — |
| arg | `control="linear"` | interpolation of sampled u: linear/zoh/cubic | "how to interpolate the input" | `u_interp` \| `interpolation` | R | `control=` reads like "the control signal", but `u` already is the signal. The same values are called `kind=` in `interpolate_control`. |
| arg | `trajectory=None` | which per-trajectory Ξ to use | "which experiment's model" | (removed if §4.3) | X (v2) | — |
| arg | `max_abs=1e10` | stop when ‖x‖∞ exceeds it | "blow-up bound" | `max_abs` (doc: "divergence bound") \| `max_state` | K | Understandable. The status message explains it. |
| arg | `**solver_options` | forwarded to the scipy solver | "integrator options" | same | K | — |
| arg | `stop=None` (Discrete) | predicate stopping a member | "stop condition" | `stop` \| `stop_condition` (PySINDy) | K | — |
| arg | `sindy.simulate(..., max_steps=1_000_000)` | adaptive step cap | — | same | K | — |
| arg | `sindy.simulate(..., left_end=False)` | rk4: evaluate the last stage at the left limit (zero-order-hold internals) | — | `_left_end` / remove | P | An implementation detail in a public, frozen signature. |
| constant | `simulate.METHODS` | allowed solvers | — | same | K | — |

### 1g. Result and status objects

| Kind | Current name | Actual functionality | User's description | Proposed | Action | Rationale |
|---|---|---|---|---|---|---|
| dataclass | `Forecast(t, states, status)` | one rollout | "the simulated trajectory" | `Simulation(t, x, status)` | M+R | Use the notation x, as in `solve_ivp`'s `sol.t`. Keep `.states` as an alias. |
| dataclass | `BatchForecast(t, states, status)` + `ok`, `__len__`, `__getitem__` | M rollouts on one grid | "several simulations" | `Simulation` with `x` (M,K,D), `status` tuple, same `ok`/`__len__`/`__getitem__` | M | One concept. `__getitem__` returns a single-member `Simulation`. |
| field | `.states` | (K,D) / (M,K,D), NaN after failure | "x(t)" | `.x` (alias `.states`) | R | Notation. |
| field | `.t` | times | — | `.t` | K | — |
| dataclass | `RolloutStatus` | per-member status | "simulation status" | `SimulationStatus` | R | — |
| field | `.ok`, `.message` | success flag, reason | — | same | K | Also add `Simulation.ok` / `.message` shortcuts for a single member. |
| field | `.t_last_valid` | last finite time (step index for maps) | "how far it got" | same | K | Clear. |
| field | `.n_valid` | valid rows | — | same | K | — |
| field | `.nfev` | right-hand-side evaluations | — | `nfev` | K | SciPy name. |
| method | `.as_dict()` | serialization | — | same | K | — |
| dataclass | `FitStatus` | see fields | "fit diagnostics" | `FitStatus` (not top-level) | P | — |
| field | `.solver` | first SolverStatus | — | (remove; `solvers[0]`) | X (v2) | Duplicate of `solvers[0]`. |
| field | `.solvers` | all solver statuses | — | same | K | — |
| field | `.n_samples` | regression rows used | "rows used" | `n_samples` | K | — |
| field | `.n_dropped` | rows without a finite target (boundary) | "boundary rows dropped" | `n_dropped` | K | summary() already says "boundary rows dropped". |
| field | `.n_trajectories` | — | — | same | K | — |
| field | `.derivatives_supplied` | x_dot **or x_next** supplied | "targets supplied" | `targets_supplied` | R | Misleading name for DiscreteSINDy (finding 8). |
| field | `.regressed_on_smoothed` | regression used smoothed states | "fit on smoothed data" | `smoothed` \| keep | K (weak R) | Long but accurate. |
| field | `.mode` | — | — | `share` | R | Follows 1d. |
| field | `.weights` | "samples"/"trajectories" | — | `balance_trajectories: bool` | R | Follows 1d. |
| field | `.group` | dict of shared-support diagnostics (support, weak_members) | "shared-terms details" | `shared_support` | R | "group" does not say what it is about. |
| field | `.irregular` | indices of irregularly sampled trajectories | "irregularly sampled runs" | `irregular_trajectories` | R (weak) | "irregular" alone could be a boolean. |
| property | `.ok` | all solvers ok | — | same | K | — |

### 1h. `sindy.controls`, `sindy.io`, `sindy.baselines`

| Kind | Current name | Actual functionality | User's description | Proposed | Action | Rationale |
|---|---|---|---|---|---|---|
| function | `controls.interpolate(tu, u, kind)` | u(t) callable, no extrapolation | "interpolate input samples" | `interpolate_control(t, u, kind)` | R (arg `tu` → `t`) | `tu` is an invented abbreviation. Inside this function there is only one time array. |
| values | `kind="linear" \| "zoh" \| "cubic"` | interpolation | "linear / hold / spline" | same | K | "zoh" (zero-order hold) is the standard control-engineering term. Optionally accept `"hold"`. |
| attrs | `f.n_inputs`, `f.kind`, `f.knots` on the returned function | metadata for zero-order-hold handling | — | `_n_inputs` … \| keep | K | Needed internally. Undocumented. |
| functions | `as_function`, `jumps_inside`, `held_on`, `at_grid` | internal zero-order-hold machinery | — | `_as_function`, … | P | Public-looking names in a public module. |
| constant | `KINDS` | — | — | `KINDS` | K | — |
| exception | `ControlRangeError` | see 1b | — | same | K | — |
| function | `io.save(model, path)` → Path | — | — | same | K | — |
| function | `io.load(path, library, differentiation)` | — | — | same | K | Re-supplying custom libraries is clear. |
| functions | `io.to_dict`, `io.from_dict` | dict round trip | — | same | K | Advanced. Stay in `sindy.io` only. |
| constants | `FORMAT`, `FORMAT_VERSION`, `READABLE` | — | — | same | K | — |
| class | `baselines.Persistence` | y_{k+j} = y_k | "persistence (naive) forecast" | same | K | Standard forecasting term. |
| class | `baselines.LinearAR(order, alpha, intercept)` | ridge AR(L) | "autoregressive model" | same | K | Standard. `alpha` is the ridge strength, as in STLSQ. |
| attr | `LinearAR.lags` vs `.order` | same value | — | `order` only | M | Duplicate. |
| method | `baselines.*.fit(y, dt, t, *, feature_names)` | fit on observations | — | `fit(y, t)` | K (args follow 1d) | `y` (observations) vs SINDy's `x` (state) is deliberate. Document it once. |
| method | `.forecast(window, steps, *, max_abs)` | predict from the last window | "forecast from recent history" | `forecast` | K | Here "forecast" is the right word (history to future). |
| property | `LinearAR.coefficients`, `.term_names`, `summary()` | — | — | follow the SINDy decision on `coefficients` | — | Consistency. |

---

## 2. Redundant APIs, unnecessary abstractions, inconsistent conventions

2.1 **Two arguments for one concept: `dt` and `t`.** The same pattern appears in `SINDy.fit`
(model.py:650), `score` (:840), `rollout_error` (:863), `sindy.fit` (:1040),
`forecasting.forecast` and the baselines. Positional order is `(x, dt, t)` here but `(x, t)` in
PySINDy and in `sindy.simulate(rhs, x0, t)` (simulate.py:131). `model.forecast` puts `steps`
second and `t` third (:720), and `DiscreteSINDy.forecast` has no `t` (:951). The rule "pass
exactly one of dt or t" is implemented twice: `_times` (model.py:120-152) and
`_validate.sample_times` (:59-80). A dead third copy exists: `time_step` (:83).
**Proposal:** `t` is the time argument everywhere. A scalar `t` means "uniform step". `dt=` stays
as a keyword alias.

2.2 **Four rollout entry points with three initial-row conventions:**
- `model.forecast` drops x0 (model.py:721, 783).
- `sindy.simulate(model.rhs(), x0, t)` keeps it (simulate.py:133).
- `sindy.forecast(context, ...)` returns future samples only.
- compat `simulate` keeps it (pysindy.py:1590).

Sampled-u length is `len(t)` including t0 for continuous models (controls.py:132-133) but `steps`
for discrete ones (model.py:996).
**Proposal:** `model.simulate` aligns everything with `t` (row 0 = x0, u sampled at `t`). For
discrete maps, u keeps `steps` rows (u_k drives x_{k+1}); document it as "one input per step".

2.3 **Property vs method mix:** `coefficients`, `support`, `terms`, `term_names` and
`feature_names` are properties; `equations()`, `params()` and `summary()` are methods. The target
UX uses `coefficients()`. A simple rule: things you *read* that can take options
(`precision`, ...) are methods (`equations()`, `coefficients()`, `summary()`); labels and counts
are properties (`term_names`, `state_names`, `complexity`, `status`). Under that rule `support` is
borderline: keep it as a property or make it a method alongside `coefficients` (open).

2.4 **Two weighting arguments:** `weights="samples"|"trajectories"` and `sample_weight`
(model.py:651, 227-242) → `balance_trajectories=False` plus `sample_weight`.

2.5 **Three rollout return types:** `Forecast` for x0 (D,); `BatchForecast` for (M,D), even
(1,D) (model.py:535); a list of `Forecast` for a list of grids (:757-762). Plus `ContextForecast`
and `BatchContextForecast` (auditor B). **Proposal:** one `Simulation` whose `x` has shape (K,D)
or (M,K,D). Drop the list-of-grids variant: `[model.simulate(x0[i], t[i]) for i ...]` is
clearer.

2.6 **Five status concepts** (FitStatus, SolverStatus, RolloutStatus, Forecast, BatchForecast)
→ two records reached through attributes (`model.status`, `sim.status`) plus one result type.
None of them needs to be exported at the top level. The top level shrinks by 5 names.

2.7 **`mode="independent"` duplicates a list comprehension.** Its docstring says "each fitted
exactly as a single-trajectory model would be" (model.py:8-9). It forces `trajectory=` into
seven methods and the code paths `_coef_for`, `_score_member` and `_members`
(model.py:401-415, 446-455, 531-557). See §4.3.

2.8 **Duplicates:**
- `FitStatus.solver` vs `solvers[0]` (model.py:41, 48).
- `n_controls` vs `len(control_names)` (:369).
- `LinearAR.lags` vs `order` (baselines.py:48-56).
- `ControlRangeError` reachable at two paths.
- `interpolate_control` vs `controls.interpolate`. Fine as an alias, but the docs use only the
  top-level name.

2.9 **Overloaded word `kind`:** control interpolation (controls.py:21, 47), model time type
(model.py:193, 648, 907), forecasting path (forecasting.py:37). Forecast's `control=` takes the
same values that `interpolate_control` calls `kind=`.

2.10 **Argument order of `trajectory` and `u`:** `rhs(trajectory=None, u=None)` (model.py:494)
vs `predict_derivative(x, u=None, trajectory=None)` (:706) and `predict_next(x, u, trajectory)`
(:947).

2.11 **Metric argument names:** `r2_score(y_true, y_pred)` vs `rmse(a, b)` (model.py:69, 80).

2.12 **State naming:** `feature_names` (state names) vs PySINDy `get_feature_names()` (term
names; tutorial 09 prints the latter as "feature names"). In the native API, `term_names` is the
PySINDy feature-name list. **Proposal:** `state_names`.

2.13 **Notation drift:** `_refuse_pde_library` tells the user `fit(u, dt=..., grid=...)` with
"u of shape (T, *space, D)" (model.py:1031), but everywhere else `u` is the control. Use `x` for
the field, or name the field explicitly.

2.14 **compat leakage (role check only):** the compat layer is a clean adapter. It builds native
objects and calls native `rhs`/`simulate`/`forecast`. Two leaks:
- (ran) `ps.SINDy().fit(X2d, t=0.01).simulate(np.zeros(3), t)` fails with NumPy's
  `operands could not be broadcast together with shapes (3,) (2,2)`. Neither the native
  `simulate(rhs, ...)` nor `rhs` checks the dimension of x0 against the model. Native
  `model.forecast` does check it (model.py:539-541). So native `sindy.simulate(model.rhs(), x0, t)`
  has the same raw error. Fix it in `rhs` with one shape check.
- Native error texts (`trajectory=`, `forecast`) can surface through compat in multi-trajectory
  edge cases (UNVERIFIED in detail).

If native gains `coefficients()` returning P × D while compat `coefficients()` returns D × P, the
same spelling would give transposed arrays. Each docstring must say its orientation.

2.15 **Module shadowing:** the function `sindy.simulate` hides the module `sindy.simulate`
(ran). This is inconsistent with forecasting.py:17-18, which avoided the same situation.

---

## 3. Error and warning messages

C7 requires the FEATURE_MATRIX ID in unsupported-feature errors. The proposal keeps the ID, but
moves it to the end and removes stale milestones and review references.

| file:line | Current message | Problem | Proposed |
|---|---|---|---|
| model.py:125-126 | "the sampling interval is required: pass dt= or t= (PySINDy's silent default t=1 was removed upstream too)" | Project history the user does not need. Says nothing about discrete maps. | "fit needs the sample times: pass t (an array of times, or the time step as a number). For a discrete-time map, use sindy.DiscreteSINDy()." |
| model.py:134-135 | "dt must be a scalar, or (for a list of trajectories) a list with one dt per trajectory; pass sample times as t=" | Fires on `sindy.fit(X, t)`, where the user *did* pass t (finding 1). | v1: accept the array. Otherwise: "the second argument is the time step dt; got an array — pass it as t=..." |
| model.py:123 / _validate.py:67 | "pass exactly one of dt or t" | Exists only because of 2.1. | Disappears with a single `t`. |
| model.py:262-264 | 'mode="shared_support" needs a group-sparse optimizer and SR3 has none (STLSQ provides a group threshold; FEATURE_MATRIX PR-02).' | Acceptable. | "shared terms across trajectories (share="terms") needs STLSQ; SR3 does not support it [FEATURE_MATRIX PR-02]." |
| model.py:298-300 | "... (method-of-lines integration of a fitted PDE is not implemented; FEATURE_MATRIX PDE-07 note, docs/pde.md) ..." | Internal-document phrasing ("PDE-07 note"). | "Simulating a fitted PDE is not supported; use predict_derivative(field) for ∂u/∂t predictions [FEATURE_MATRIX PDE-07]." |
| _validate.py:38-39 | "x with shape (10, 5, 2, 1) (expected (T, D), a list of them or (B, T, D); spatial PDE layouts) is not supported (FEATURE_MATRIX DAT-09/PR-04, planned for M5)." (ran) | "planned for M5" is stale (PDEs shipped). Does not mention `grid=`. | "x has shape (10, 5, 2, 1); expected (T, D), a list of (T, D) arrays, or (B, T, D). For PDE field data pass grid=sindy.Grid(...) [FEATURE_MATRIX DAT-09]." |
| _validate.py:47-48 | "x: contains non-finite values in 3 sample(s); missing data is not supported (FEATURE_MATRIX DAT-08, PR-31)" | Fine. Two IDs is noisy. | Keep, with one ID. Optionally add "drop or interpolate those samples first". |
| _validate.py:101-102 | "irregularly sampled t ... planned M4" | Dead code (finding 7) with a wrong claim (irregular t *is* supported). | Delete `time_step`. |
| _validate.py:16-17 (`unsupported`) | "{what} is not supported (FEATURE_MATRIX X, planned for M…)." | Milestone names mean nothing to users. | Drop the `milestone` parameter. Keep the ID. |
| io.py:53-54 | "saving a HistoryModel (only SINDy models are serialized; refit from the recorded configuration) is not supported (FEATURE_MATRIX PR-17)." | Grammatically tangled ("saving X (…) is not supported"). | "sindy.save supports SINDy and DiscreteSINDy models only; HistoryModel cannot be saved — refit it from its configuration [FEATURE_MATRIX PR-17]." |
| io.py:100 | "not a sindy model document" | OK. | "this file is not a saved sindy model". |
| model.py:742-743 | "pass exactly one of steps or t" | OK. | "pass the output times t, or steps= (number of time steps of size dt)". |
| model.py:748, 751 | "trajectories had different or irregular sampling; pass t=" | OK. | Keep. |
| model.py:553-554 | "pass trajectory=i to forecast one state with a per-trajectory model" | Uses "forecast" and modes the user may not remember. | Disappears under §4.3. Otherwise "this model has one set of coefficients per training trajectory; choose one with trajectory=i". |
| controls.py:132-133 | "sampled u must have one row per forecast time including the initial time (N), got M" | Exposes the include_initial asymmetry (2.2). | With `simulate` aligned to t: "u must have one row per time in t (N), got M". |
| model.py:996-998 | "u must have shape (steps, n_u) (or one per member: (M, steps, n_u)), got …" | "member" is internal vocabulary. | "u must have one row per step: shape (steps, n_u), or (n_initial_states, steps, n_u)". |
| simulate.py:39 | "t must be a 1-D array of at least two times (t[0] is the initial time)" | Good. | Keep. |
| simulate.py:139 | "|x0| exceeds max_abs=1e+10" | OK. | Keep. |
| simulate.py status messages | "state left the bound \|x\| <= 1e+10 near t=… (divergence)"; "max_steps=… reached …" | Good, informative. | Keep. |
| model.py:1058 | "['refit'] only apply with tune=True" | Prints a Python list. | "objective, validation, budget, horizons and refit only apply with tune=True; got: refit=False". |
| model.py:1067-1069 | rk4 zero-order-hold warning | Clear. | Keep. |
| compat via native rhs | "operands could not be broadcast together with shapes (3,) (2,2)" (ran) | Raw NumPy error. | Shape check in `rhs`: "x0 has 3 entries, the model has 2 state variables". |
| docstrings (help()) | "(PR-14)", "(MOD-06)", "(ENS-01)", "(PR-08)", "(PR-30)", "upstream CA-5.15", "DSC-01..05", "PRT-03", "review M4 n-2" | Internal tracker IDs in user help. Not required by C7, which covers errors only. | Move them to `#` comments. Docstrings keep plain-language behaviour. |

---

## 4. Simplification opportunities (before → after)

### 4.1 Basic fit, inspect, simulate (the target experience)
```python
# before (README.md, examples/quickstart.py)
model = sindy.SINDy(library=sindy.Polynomial(degree=2),
                    optimizer=sindy.STLSQ(threshold=0.05),
                    differentiation=sindy.FiniteDifference(order=4)).fit(x, dt=0.01, feature_names=["x", "y"])
model.print(); model.coefficients
f = model.forecast([0.5, -1.0], steps=500)      # rows start at dt, not at x0
f.states, f.status.ok

# after
model = sindy.fit(x, t)                          # t: time array or the step 0.01
model.equations()                                # or model.print()
model.coefficients()                             # Ξ, rows = model.term_names
sim = model.simulate(x0, t_new)                  # sim.t == t_new, sim.x[0] == x0
sim.x, sim.ok
```
The README and quickstart teach the long constructor form first. The README status line is
stale ("M6 … in verification on work/m6; M5 is the last pushed checkpoint"). Tutorial 01 already
uses `sindy.fit` and is the right first example.

### 4.2 Irregular sampling / time arrays
```python
model = sindy.SINDy().fit(x, t=t_irregular)      # before: keyword required
model = sindy.fit(x, t_irregular)                # after: positional, same as uniform
```

### 4.3 Several trajectories
```python
# before
m = sindy.SINDy().fit([x1, x2], dt=0.01, mode="independent")
m.coefficients[1]; m.equations(trajectory=1); m.forecast(x0, steps=100, trajectory=1)
m = sindy.SINDy().fit([x1, x2], dt=0.01, weights="trajectories")
m = sindy.SINDy().fit([x1, x2], dt=0.01, mode="shared_support")

# after
models = [sindy.fit(x, 0.01) for x in (x1, x2)]          # "independent" = a loop
models[1].equations(); models[1].simulate(x0, t)
m = sindy.fit([x1, x2], 0.01, balance_trajectories=True)  # one model, runs weighted equally
ms = sindy.fit([x1, x2], 0.01, share="terms")             # same terms, own coefficients
ms[1].coefficients()                                       # returns a list of ordinary models
```
v2 option: `share="none"`/`"terms"` returns a list of ordinary `SINDy` models instead of one
object with (B,P,D) coefficients. This removes `trajectory=` from seven methods. Cost: C2/C3/C8
change (B × P × D, format v2 loads would return a list), so it needs a decision record. A milder
variant keeps the B×P×D object and adds `model.split()` → list of models (additive).

### 4.4 Controls
```python
# before
model = sindy.SINDy().fit(x, t=t, u=u, feature_names=["x","v"], control_names=["u"])
f = model.forecast(x0, t=t_f, u=u_f, control="zoh")        # u_f rows include t_f[0]; f excludes it
# after
model = sindy.fit(x, t, u=u, state_names=["x","v"], control_names=["u"])
sim = model.simulate(x0, t_f, u=u_f, u_interp="zoh")       # u_f and sim.x both aligned with t_f
```

### 4.5 Discrete maps
```python
# before
m = sindy.DiscreteSINDy().fit(X); f = m.forecast(x0, 20)    # f.t == [1..20]
# after
m = sindy.DiscreteSINDy().fit(X); sim = m.simulate(x0, 20)  # sim.t == [0..20], sim.x[0] == x0
```
(Optional shortcut: `sindy.fit(X, discrete=True)`. I recommend against it, because one entry
point with two signatures is harder to document than a separate class. Instead, the error message
for a missing `t` should point to `DiscreteSINDy`.)

### 4.6 Validation
```python
# before
m.score(x_test, dt=0.01); m.rollout_error(x_test, dt=0.01)["nrmse"]
# after
m.score(x_test, 0.01); m.simulation_error(x_test, 0.01)["nrmse"]
```

### 4.7 Low-level integration
```python
sindy.simulate(model.rhs(), x0, t)      # unchanged (C4); returns a Simulation, same as model.simulate
```

### 4.8 Save / load: unchanged (`sindy.save(model, "m.json")`, `sindy.load("m.json")`).

---

## 5. SLOC impact (code lines excluding docstrings, comments and blanks; measured by AST)

Package total today: **6,477 SLOC**. In my scope: model 827, simulate 210, io 126, controls 92,
_validate 97, baselines 72, `__init__` 32 = **1,456**.

| Proposal | Module(s) | Estimated SLOC change | Breaks v1? |
|---|---|---|---|
| Delete dead `_validate.time_step` | _validate | −25 | no |
| Single time argument `t` (scalar = step); fold `_times` into `sample_times` | model, _validate, forecasting, baselines | −15 to −20 | additive in v1 (accept positional arrays); `dt` kept as alias |
| Merge Forecast/BatchForecast/RolloutStatus re-wrapping; `simulate` returns the full grid, so `_drop_first`, the include_initial branches and the re-wrap in `_one` (model.py:806-811, 1034-1037) go away | simulate, model, forecasting | −25 to −35 | additive `simulate`; `forecast` kept as a thin alias (+5) |
| Drop the list-of-grids forecast variant | model | −8 | yes (v2) |
| Per-trajectory variants return lists of models (§4.3): remove `trajectory=` plumbing, `_coef_for`, `_score_member`, most of `_members`, per-trajectory branches in equations/print/summary/_predict | model (+ io, compat follow-ups) | −70 to −90 in model.py; −10 in io | yes (C2/C3/C8; v2) |
| `weights=` string → bool | model | −3 | v2 |
| Remove `n_controls`, `FitStatus.solver` | model, io | −6 | v2 |
| Zero-order-hold with rk4: always use the restart path `_held` (already exact) and drop `held_on`, `at_grid`, `_warn_off_grid`, `left_end`, mixed-batch handling | controls, simulate, model | −45 to −55 | behaviour: batched rk4 with zoh becomes per-member (slower), output exact. Option only. |
| Make controls helpers private | controls | 0 | v2 (names only) |
| Move docstring IDs to comments | all | 0 SLOC (shorter docstrings) | no |
| **Total in scope** | | **about −200 to −250 SLOC (≈15 %)**, about half of it without v2 breaks | |

**Top-level `__all__` (51 names today):** in my scope, remove `FitStatus`, `RolloutStatus`,
`Forecast`, `BatchForecast` (→ one `Simulation`, not required at top level), `r2_score`, `rmse`
(→ `sindy.metrics`) and `baselines` (submodule still importable). That is 7 fewer names. The
target core surface in my scope is `fit`, `SINDy`, `DiscreteSINDy`, `simulate`, `save`, `load`,
`interpolate_control`, `ControlRangeError` and `NotFittedError`: 9 names.

**Architecture note toward 4–5k SLOC:** the biggest structural lever in my scope is §4.3. Per-
trajectory state inside one model object multiplies every method's branches; a model that always
has one Ξ (P × D), with lists for families, keeps `_Model` linear. The next lever is one result
type and one time convention, which removes the re-wrapping layers between `simulate`, `forecast`
and the context path (auditor B's module shares `Forecast`/`BatchForecast`/`RolloutStatus` and
would shrink the same way). Everything else (renames, privatization) is surface reduction with
no SLOC effect. Unverified: exact savings in forecasting.py and compat; I did not audit those
modules line by line.
