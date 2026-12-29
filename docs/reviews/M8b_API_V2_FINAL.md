# sindy API v2: final design, architecture and implementation plan

**Status:** design only. Nothing here is implemented; the package still has the v1 API.
**Baseline:** branch `rsi/continuous` at 54c2d0045 (2026-12-29). F1 is not merged. The frozen M7
contracts stay in force until a versioned v2 freeze replaces them (§9).
**Supersedes:** the open parts of `docs/reviews/M8b_API_DESIGN.md` and
`docs/reviews/M8b_API_NAMING_REVIEW.md`. Their inventories, defect list (D1–D13) and executed
"before" examples remain the evidence base. Where this document differs from them, this
document wins.
**Executive summary:** `docs/reviews/M8b_EXECUTIVE_REPORT.md`.

Contents:
1. Inputs: the settled decisions, the evidence used, and the design goals.
2. The mental model: one model type, one fitting function, three ways to use a model.
3. API reference.
4. End-to-end workflows.
5. Design review through four users' eyes: what was challenged and what changed.
6. Mapping from v1.
7. Architecture.
8. Line-count budget.
9. Contracts, verification and equivalence gates.
10. Phased implementation plan.
11. Decisions: made here, and escalated.
12. Risks.

---

## 1. Inputs

### 1.1 Settled by the user (2026-12-29), not reopened here

| # | Decision |
|---|---|
| S1 | One fitting function `sindy.fit(X, t, ...)` for continuous and discrete models. |
| S2 | `f(X)` evaluates the learned dynamics. |
| S3 | `f.simulate(x0, t)` simulates from initial conditions. |
| S4 | `f.forecast(steps=100)` continues the fitted trajectories. |
| S5 | `f.forecast(X_new, steps=100)` forecasts new observations. |
| S6 | No top-level `sindy.forecast()`. |
| S7 | Keep all three multi-trajectory modes, automatic broadcasting, and `all_pairs=True`. |
| S8 | `discrete=True` and `lags=` give time-delay models. |
| S9 | Fixed defaults; `parameter="auto"` tunes that parameter; `autotune=True` tunes broadly. |
| S10 | Explicit user settings always take precedence over tuning. |
| S11 | No implicit refitting during prediction. |
| S12 | Target 4,000–5,000 native core SLOC; compatibility counted separately. |

**Note on S7:** `all_pairs` does not exist in v1 (no occurrence in the code, tests or docs).
Today a per-trajectory model with M initial states requires M = B and pairs them; a single initial
state raises. v2 adds broadcasting of a single input and `all_pairs=True` as new behaviour (§3.7).

### 1.2 Evidence used

| Evidence | Where | What it decides here |
|---|---|---|
| M6.5a selection study (480 cases, preregistered) | results/reports/m65_findings.md, D-0030 | The rollout criterion (S2) beats the derivative criterion for `objective="discovery"`; current discovery selection is worse than no tuning under noise. Basis of escalation E1. |
| M6.5b stability study (270 cases) | same | Long validation horizons (100, 250, 500) for forecasting and history-length tuning. Basis of E1. |
| M6.5b direct vs recursive | same | Direct multi-step forecasting is not better (n.s.): it stays experimental, outside the main model. |
| M6c pilot and replication | results/reports/m6c_*.md | Context forecasting = fit on the context, then forecast from its last observed sample. v2 reproduces this with `fit(...).forecast(steps)`. |
| M4 multi-trajectory verification | results/reports/m4_*.md | `mode="independent"` equals separate fits (scalar-loop equivalence), so per-context fitting needs no separate code path. |
| M8a / F1 complexity and timing | results/reports/m8a_*.md | Refactoring alone reaches about 5,850–6,100 shipped SLOC; the extra reduction must come from removing concepts. Clock speed dominates timing noise. |
| M8a architecture proposal | research/m8a/ARCHITECTURE_PROPOSAL.md | Per-module SLOC; the list of safeguards that must not be "simplified" (§7.5). |
| M8b audits and defects D1–D13 | docs/reviews/M8b_API_NAMING_REVIEW.md §7 | Fixed in phase 1 (§10). |

### 1.3 Design goals, in priority order

1. Scientific correctness and explicit failure: no silent fallback, truncation or leakage.
2. One obvious way to do each task; names a scientist can read without the docs.
3. Fewer concepts. Every public name must earn its place.
4. Advanced capability reachable without new concepts (lists of candidates, `"auto"`, submodules).
5. Less code, as a consequence of 1–4, never at their expense.

---

## 2. The mental model

```
model = sindy.fit(X, t)          # data -> a fitted model f
f(X)                             # evaluate the learned right-hand side
f.simulate(x0, t)                # integrate (or iterate) from an initial condition
f.forecast(steps=100)            # continue the training trajectories
f.forecast(X_new, steps=100)     # continue new observations, same model, no refit
```

There is **one model type, `sindy.SINDy`**, whatever the data: continuous or discrete time,
with or without lags, inputs, several trajectories or a PDE grid. Its type tells you nothing more
than "a fitted SINDy model"; its properties (`discrete`, `lags`, `mode`, `grid`) say what kind.

### 2.1 Notation

SINDy writes the dynamics as a sparse combination of candidate functions:

```
continuous:   ẋ = Θ(x, u) Ξ
discrete:     x[k+1] = Θ(x[k], x[k-1], ..., x[k-L+1], u[k]) Ξ        (L = lags)
PDE:          u_t = Θ(u, u_x, u_xx, ...) Ξ
```

| Symbol | Code | Shape |
|---|---|---|
| X, states | `x` | `(T, D)` |
| sample times or step | `t` | `(T,)` array, or one number |
| inputs (controls, forcing) | `u` | `(T, m)` |
| library Θ, its columns are *terms* | `library`, `term_names` | `(T, P)` |
| coefficients Ξ | `coefficients()` | `(P, D)`; `(B, P, D)` per trajectory |
| nonzero pattern of Ξ | `support()` | same as Ξ, boolean |

Ξ is P × D (one row per term, one column per equation), the orientation of the formula Ẋ = Θ Ξ.
The PySINDy compatibility layer returns PySINDy's D × P.

### 2.2 Data shapes

| Data | Shape |
|---|---|
| one trajectory | `(T, D)` |
| B trajectories of equal length | `(B, T, D)`, or a list of B `(T, D)` arrays |
| trajectories of different lengths or sampling | a list of `(T_i, D)` arrays with a list of `t` |
| PDE field | `(T, *space, D)`; a single channel may drop D; `layout=` reorders other layouts |
| `t` | array of sample times, a number (uniform step), or one of either per trajectory |

A PDE field's default name is `u`, the literature's u(x, t). It is unrelated to the control
argument `u=`; field models take no controls.

### 2.3 Vocabulary: one word per concept

| Concept | Word | Not used |
|---|---|---|
| a measured variable | **state** (`state_names`) | feature, channel, y, context |
| an exogenous input | **control**, `u` (`control_names`), as in SINDYc | forcing variable, exogenous input |
| a library column | **term** (`term_names`, `keep_terms`) | feature, candidate, column |
| Ξ | **coefficients** | coef, weights |
| nonzero pattern | **support** | sparsity pattern, mask |
| one experiment / time series | **trajectory** | episode, context, sequence |
| the right-hand side as a function | **dynamics**, `f(x)` | rhs, predict_derivative |
| run the model from an initial condition | **simulate** | rollout, integrate, iterate |
| run the model past the end of observations | **forecast** | context forecast, extrapolate |
| number of future samples | **steps** | horizon (except in tuning, where it is the literature word, `horizons`) |
| past samples used by a discrete model | **lags** | history, order, window |
| automatic choice of a setting | **`"auto"`**, **autotune** | tune=True, objective-only flags |
| data held out to choose settings | **validation** | purge, sealed |
| simulated or forecast output | **`Trajectory`** | Forecast, BatchForecast, ContextForecast, RolloutStatus |

---

## 3. API reference

### 3.1 Top-level names (20 objects, 3 documented submodules)

| Group | Names |
|---|---|
| Workflow (3) | `fit`, `save`, `load` |
| Model (1) | `SINDy` (the type of every fitted model) |
| Libraries (5) | `Polynomial`, `Fourier`, `Custom`, `PDELibrary`, `WeakPDELibrary` |
| Sparse regression (5) | `STLSQ`, `SR3`, `ConstrainedSR3`, `Lasso`, `Ensemble` |
| Derivatives (3) | `FiniteDifference`, `SmoothedFiniteDifference`, `SavitzkyGolay` |
| Space (1) | `Grid` |
| Errors (2) | `NotFittedError`, `ConvergenceWarning` |
| Submodules (3) | `sindy.select` (tuning), `sindy.forecasting` (comparison forecasters and forecast errors), `sindy.pde` (spatial derivatives) |

`sindy.__version__` remains. `sindy.compat.pysindy` is the PySINDy-shaped layer (§3.15), outside
the core. Internal modules (`sindy.integrate`, `sindy.controls`, `sindy.io`) are importable but
undocumented except where a reference page links to them.

Compared with v1: 50 → 20 top-level objects. `sindy.forecast`, `DiscreteSINDy`, `HistoryModel`,
the four forecast result classes and `simulate` leave the top level (§6).

### 3.2 `sindy.fit`

```python
sindy.fit(x, t=None, *,
          u=None, x_dot=None, x_next=None,
          discrete=None, lags=None,
          library=None, optimizer=None, differentiation=None,
          mode="shared", balance_trajectories=False, sample_weight=None,
          grid=None, layout=None,
          state_names=None, control_names=None, time_unit=None,
          autotune=False, objective=None, validation=None, tuning=None) -> SINDy
```

**Data**

| Argument | Meaning |
|---|---|
| `x` | states (§2.2) |
| `t` | sample times or uniform step. Required for continuous models; optional for discrete ones (labels only, must be uniform). |
| `u` | inputs sampled with the states, `(T, m)` per trajectory |
| `x_dot` | measured derivatives (continuous only); skips differentiation |
| `x_next` | explicit next states (discrete only, lags = 1); default: shift within each trajectory |

**Model kind**

| Argument | Meaning |
|---|---|
| `discrete` | `False`: continuous time. `True`: a map x[k+1] = f(...). Default: `True` if `lags` is given, else `False`. `discrete=False` with `lags` raises: continuous delay equations are not supported. |
| `lags` | number of past samples L ≥ 1 in a discrete model (default 1), or `"auto"`, or a list of candidates. Delay windows never cross a trajectory boundary. |

**Components** (defaults are fixed, today's values)

| Argument | Default | Accepts |
|---|---|---|
| `library` | `Polynomial(2)`; `PDELibrary()` when `grid` is given | a library, a sum/product of libraries, or a list of candidate libraries |
| `optimizer` | `STLSQ(threshold=0.1, alpha=0.05)` | an optimizer or `Ensemble(...)` |
| `differentiation` | `FiniteDifference(order=2)` | a differentiator, `"auto"`, or a list of candidates. Giving it with `x_dot` or `discrete=True` raises. |

**Several trajectories**

| Argument | Meaning |
|---|---|
| `mode` | `"shared"`: one Ξ for all. `"independent"`: one Ξ per trajectory. `"shared_support"`: the same nonzero terms in every trajectory, each with its own values. |
| `balance_trajectories` | `True` gives every trajectory the same total weight (`mode="shared"`); default weighs every sample equally |
| `sample_weight` | per-sample weights, one array per trajectory |

**Space**: `grid` (a `sindy.Grid`) declares `x` as field data; `layout` (e.g. `"x t"`,
`"t y x c"`) names the axis order when it is not `(T, *space, D)`.

**Labels**: `state_names` (default `x0, x1, ...` as in v1 and PySINDy; `u` for one PDE
field), `control_names` (default `u0, u1, ...`), `time_unit` (shown in `summary()`).

**Tuning**: `autotune`, `objective`, `validation`, `tuning`; see §3.10.

**Returns:** a fitted `SINDy`.

**Errors, never silent:** a setting that does not apply to the chosen model kind raises a
`ValueError` naming the setting and the reason (for example `differentiation` with
`discrete=True`, `x_next` with a continuous model, `objective` with nothing to tune, `layout`
without `grid`).

### 3.3 The model: `SINDy`

`SINDy` objects are created by `sindy.fit` and `sindy.load`. They are immutable after fitting.
Constructing one directly is not part of the native API (the PySINDy layer offers
`SINDy(...).fit(...)`); to refit the same configuration on new data use
`sindy.fit(x2, t2, **model.settings)`.

Naming rule: **methods return new arrays or text** (`coefficients()`, `support()`,
`equations()`, `summary()`); **properties return labels, counts and records** (`term_names`,
`complexity`, `status`). This follows the M8b target experience (`model.coefficients()`); v1 had
`coefficients` and `support` as properties (§6.2).

**Reading the model**

| Member | Kind | Returns |
|---|---|---|
| `print(model)` | | the equations, one per line: `x0' = -10.000 x0 + 10.000 x1`, `x0[k+1] = ...`, `u_t = ...` |
| `.equations(precision=3)` | method | list of right-hand-side strings, one per state (per-trajectory model: one list per trajectory) |
| `.coefficients()` | method | a copy of Ξ, `(P, D)`; `(B, P, D)` for per-trajectory modes |
| `.support()` | method | boolean, same shape as `coefficients()` |
| `.summary()` | method | report: equations, settings (which were tuned, which you fixed), data, diagnostics, tuning result, warnings |
| `.term_names` | property | the P term labels (`'1', 'x0', 'x0 x1', 'x0[k-1]', 'u_xx'`) |
| `.terms` | property | machine-readable term descriptions (exponents, delays, derivative indices), for conversion to other tools |
| `.state_names`, `.control_names` | property | labels |
| `.complexity` | property | number of nonzero coefficients |
| `.discrete`, `.lags`, `.mode`, `.grid`, `.time_unit`, `.dt` | property | what kind of model this is; `dt` is the uniform step or `None` |
| `.settings` | property | dict of the resolved fit arguments (components with chosen values); `sindy.fit(x, t, **model.settings)` refits the same model without tuning |
| `.status` | property | fit diagnostics: solver status per equation, iterations, numerical rank, conditioning, rows used and dropped, fit seconds (per trajectory in `"independent"` mode) |
| `.selection` | property | the tuning report (`sindy.select.Report`), or `None` if nothing was tuned |
| `.ensemble` | property | ensemble record (`coefficients` `(n_models, P, D)`, `inclusion_probability` `(P, D)`) or `None` |
| `len(model)`, `model[i]` | | per-trajectory modes only: the number of trajectories, and trajectory i as an ordinary shared model |

**Using the model**

| Member | Returns |
|---|---|
| `model(x, u=None, *, grid=None, all_pairs=False)` | the learned dynamics evaluated on `x` (§3.4) |
| `.rhs(u=None)` | a fast `f(t, x)` for your own integrator: active terms only, polynomial fast path; `u` a callable `u(t)` |
| `.simulate(x0, t=None, *, steps=None, u=None, u_interp="linear", stop=None, all_pairs=False, method="LSODA", rtol=1e-12, atol=1e-12, max_abs=1e10, **solver_options)` | `Trajectory`, aligned with `t` (§3.5) |
| `.forecast(x=None, *, steps, t=None, u=None, u_interp="linear", all_pairs=False, method="LSODA", rtol=1e-12, atol=1e-12, max_abs=1e10, **solver_options)` | `Trajectory` of the `steps` future samples only (§3.6) |
| `.score(x, t=None, *, u=None, x_dot=None, x_next=None)` | R² of `model(x)` against the derivatives (or next states) of `x`, computed with the model's own differentiation |
| `.simulation_error(x, t=None, *, u=None)` | record `rmse`, `nrmse`, `ok`, `t_last_valid` of a simulation from `x[0]` (from the first `lags` rows for a delay model) over the times of `x` |

### 3.4 Shapes: what each method takes and returns

The unit of `model(x)`, `forecast(x)`, `score` and `fit` is a **trajectory**; the unit of
`simulate` is an **initial condition**. A batch adds one leading axis (or is a list). This is the
whole rule; the table spells it out. D = number of states, L = lags, B = trajectories in a
per-trajectory model.

| Method | One input | Output for one input | A batch of M inputs | Output |
|---|---|---|---|---|
| `fit` | trajectory `(T, D)` | | `(M, T, D)` or list of `(T_i, D)` | |
| `model(x)`, continuous | trajectory `(T, D)`, or one state `(D,)` | `(T, D)` / `(D,)`: ẋ | `(M, T, D)` or list | `(M, T, D)` or list |
| `model(x)`, discrete | trajectory `(T, D)`, T ≥ L | `(T − L + 1, D)`: x[k+1] for every window of L rows | `(M, T, D)` or list | same, per member |
| `model(x)`, PDE | field `(T, *space, D)` | u_t, same shape (on `grid=` if given, else the fitted grid) | list | list |
| `simulate` | `(D,)`; for L > 1 a window `(L, D)`, oldest row first | `Trajectory`, `.x` `(K, D)` | `(M, D)`; for L > 1 `(M, L, D)` | `.x` `(M, K, D)` |
| `forecast` | observations `(T, D)`, T ≥ L | `.x` `(steps, D)` | `(M, T, D)` or list | `.x` `(M, steps, D)` |

**One state variable (D = 1).** A 1-D array is a trajectory (`fit`, `model(x)`, `forecast`), as in
v1. For `simulate`, a scalar is one initial state, a 1-D array of length L is one window, and a
batch must be 2-D `(M, 1)` (or `(M, L, 1)`). Anything else raises with the expected shapes.

**Row counts.** `simulate` returns one row per time in `t`, row 0 being the initial condition
(with `steps=N`: N + 1 rows). `forecast(steps=N)` returns exactly N future rows.

**Different lengths.** When members have different numbers of rows (lists of trajectories of
different lengths, or `simulate` with one `t` per member), the result is a list, one array or
`Trajectory` per member. Members with the same row count but different times share one
`Trajectory` whose `.t` is `(M, K)`.

### 3.5 `simulate`: from an initial condition

```python
traj = model.simulate(x0, t)              # t: times, t[0] is the time of x0
traj = model.simulate(x0, steps=500)      # times t0, t0 + dt, ..., using the fitted step
```

- **Output:** row 0 is `x0` (its last row for a delay model), aligned with `t`, as in
  `scipy.integrate.solve_ivp`. Continuous models integrate with `method` (any `solve_ivp` method
  or `"rk4"`; `"rk4"` integrates a whole batch in one vectorized loop); discrete models iterate the
  map and accept `stop`, a predicate that ends a member early (kept from v1).
- **Inputs:** `u` is a callable `u(t)`, or samples at the output times (row j at `t[j]`),
  interpolated by `u_interp="linear"`, `"zoh"` (zero-order hold) or `"cubic"`, never extrapolated.
  A discrete map steps from `t[j]` to `t[j+1]` with `u[j]`, so it does not use the last row.
- **Failure is reported, not raised:** divergence past `max_abs`, a non-finite state or a solver
  failure ends that member; its later rows are NaN and `traj.status` says when and why.
- PDE models: `simulate` raises `NotImplementedError` (method-of-lines time stepping is not
  implemented; v1 also refuses).

### 3.6 `forecast`: continue observed data

```python
pred = model.forecast(steps=100)                # continue each training trajectory
pred = model.forecast(X_new, steps=100)         # continue new observations
pred = model.forecast(X_new, steps=100, t=t_new, u=U)
```

- **Starting point:** the last observed sample of each trajectory, or its last L samples for a
  delay model. The raw observation is used, also when the model was fitted on smoothed states.
  This is the M6c protocol, so earlier evidence carries over. Only those rows are read: nothing is
  fitted, smoothed or differentiated (S11).
- **Which trajectories `forecast(steps=...)` continues:** exactly the B trajectories passed as `x`
  to `fit`, from their last rows, whatever tuning did internally (validation segments, refits).
  Validation trajectories passed with `validation=` are not continued. The model stores the last L
  rows, last time and last input of each trajectory for this; `sindy.save` writes them, and a model
  loaded from a file without them (v1 files) raises in `forecast(steps=...)` but supports
  `forecast(X_new, ...)`.
- **Step:** forecasts are spaced by the model's step: the fitted uniform step, or, for a continuous
  model fitted on irregular samples, the uniform step of `t` given with `X_new`. If neither exists,
  `forecast` raises and points to `simulate(x0, t)` with explicit times. A **discrete model** is
  valid only at the step it was fitted with: a `t` whose step differs raises.
- **Times:** `t[-1] + dt, ..., t[-1] + steps·dt`, where `t[-1]` is the last observation time
  (given `t`, the stored training time, or `(T − 1)·dt` for `X_new` without `t`).
- **Inputs:** `u` holds the inputs at the last observation time and at each forecast time:
  `steps + 1` rows, or a callable. Row 0 is needed by interpolation (continuous) and by the first
  step x[k+1] = f(x[k], u[k]) (discrete, which does not use the last row). This is v1's alignment.
- **Output:** a `Trajectory` holding only the future samples.
- `forecast(steps=...)` on a shared model continues every training trajectory with the one Ξ;
  on a per-trajectory model each trajectory continues with its own Ξ.

### 3.7 Per-trajectory models: broadcasting and `all_pairs`

A per-trajectory model (modes `"independent"`, `"shared_support"`) holds B coefficient matrices.
`model(x)`, `simulate(x0)` and `forecast(x)` apply the same rule to their units (§3.4):

| Model | Input | Default result | `all_pairs=True` |
|---|---|---|---|
| shared (1 Ξ) | one unit | one output | same |
| shared | M units | M outputs | same |
| per-trajectory (B Ξ) | one unit | B outputs: the unit through every model | same |
| per-trajectory | B units | B outputs: model i with unit i | B × B outputs |
| per-trajectory | M ≠ B units | `ValueError` naming both counts and `all_pairs=True` | B × M outputs |

With `all_pairs=True` the model axis comes first: `.x` is `(B, M, K, D)` and `.status` arrays are
`(B, M)`. `model[i]` gives one trajectory's model as an ordinary shared model. v1's
`trajectory=[i0, i1, ...]` (any model per member, in one vectorized batch) is replaced by
`all_pairs` and `model[i]`; an arbitrary assignment is a loop over `model[i]`.

### 3.8 `Trajectory`

The result type of `simulate` and `forecast` (not exported; you never construct it).

| Member | Meaning |
|---|---|
| `.t` | times `(K,)`, or `(M, K)` when members have different times |
| `.x` | states: `(K, D)`; `(M, K, D)` for a batch; `(B, M, K, D)` with `all_pairs=True`. NaN after a member fails. |
| `.ok` | `True` if every member succeeded |
| `.status` | per member, arrays shaped like the batch: `ok`, `message`, `n_valid`, `t_last_valid`, `nfev` (right-hand-side or map evaluations), `seconds` |
| `len(traj)`, `traj[i]` | members of a batch |

### 3.9 Discrete and delay models

```python
m = sindy.fit(Xd, discrete=True)                   # x[k+1] = Θ(x[k]) Ξ
m = sindy.fit(Y, t, lags=4)                        # y[k+1] = Θ(y[k], ..., y[k-3]) Ξ, discrete implied
m = sindy.fit(Y, t, lags="auto", objective="forecasting")
```

- Delay terms are named with the sample index: `x0[k]`, `x0[k-1]`, ...; equations print
  `x0[k+1] = 1.990 x0[k] - 1.000 x0[k-1]` (v1 `HistoryModel` named the states `y0, y1, ...`).
- Modes and sample weights now work for every L (v1 `HistoryModel` had neither); inputs and
  ensembles, which `HistoryModel` already passed through, stay.
- `simulate` takes an `(L, D)` window; `forecast(X_new)` takes any observations with at least L
  rows and uses the last L.
- Not combinable with `grid=` (PDE field data): `discrete`, `lags` raise.

### 3.10 Tuning: fixed defaults, `"auto"`, candidate lists, `autotune`

**Tunable settings.** Exactly these settings may be given as `"auto"` (search the default space)
or as a list (search exactly these candidates); every other setting is a plain value:

| Setting | Meaning | `"auto"` space |
|---|---|---|
| `STLSQ(threshold=)` | threshold | the v1 threshold grid (below) |
| `STLSQ(alpha=)` | ridge strength | 0, 1e-3, 1e-2, 0.05, 0.1 (new) |
| `SR3(lam=)` | sparsity weight | the threshold grid mapped to λ (λ = threshold²/2ν for L0, threshold/ν for L1) |
| `Lasso(alpha=)` | L1 weight (here alpha is the sparsity strength, as in scikit-learn) | α_max · geomspace(1e-4, 1, 10), α_max = max abs(Θᵀẏ)/N |
| `Polynomial(degree=)` | degree | continuous and discrete: 1, 2, 3; delay models (`lags` given or `"auto"`): 1, 2 (v1 spaces; delay libraries grow as (L·D)^degree) |
| `SmoothedFiniteDifference(window_length=)` | smoothing window | 7, 11, 15, only windows ≤ T_train/4 (new) |
| `fit(differentiation=)` | differentiation method | the given (or default) method, `FiniteDifference(order=4)`, `SmoothedFiniteDifference(window_length=7)`, `SmoothedFiniteDifference(window_length=15)` (windows ≤ T_train/4) |
| `fit(lags=)` | delay length | 1, 2, 4, 8 |
| `fit(library=[...])` | library | lists only |

**Threshold grid** (v1): `n_thresholds=10` values log-spaced between max(5th percentile,
1e-4 · max) and the maximum of the absolute unregularized least-squares coefficients, computed per
(differentiation, library) on the training rows only.

**Every `"auto"` space contains the fixed default first**, then the grid (v1 puts the base
configuration at entry 0). Candidates are enumerated differentiation → library → ridge alpha →
sparsity value, duplicates removed, then thinned to `max_fits` by keeping the first entry and
evenly spaced others; ties in the selection rule go to the earlier candidate. This is exactly the
v1 pool, so v1 results are reproducible through v2 (§9).

**`autotune=True`** makes `"auto"` every tunable setting **of a component you did not pass**:
- `optimizer` not given → `STLSQ(threshold="auto")` (ridge alpha stays 0.05);
- `library` not given → `Polynomial(degree="auto")`;
- `differentiation` not given → `"auto"`;
- `lags` not given and the model is discrete → `"auto"`.

A component you pass is never changed by `autotune`, except fields you set to `"auto"` or a list
yourself (S10). This is a per-component rule: it needs no hidden "was this set?" markers, and
`STLSQ() == STLSQ(threshold=0.1)` stays true. `summary()` lists each setting as *tuned* or *fixed
by you*.

```python
sindy.fit(X, t, autotune=True)                                   # threshold, degree, differentiation
sindy.fit(X, t, autotune=True, library=sindy.Polynomial(3))      # degree 3 kept; threshold, differentiation searched
sindy.fit(X, t, optimizer=sindy.STLSQ(threshold="auto"))         # only the threshold
sindy.fit(X, t, library=sindy.Polynomial(degree=[2, 3]),
          optimizer=sindy.STLSQ(threshold=[0.05, 0.1, 0.2]))     # 2 × 3 candidates
```

**Components holding `"auto"` or a list** are specifications, not usable objects: calling
`transform`, `fit` or `term_names` on them raises and says to pass them to `sindy.fit`. If tuning
falls back (too little data), `"auto"` becomes the class default and a list its first entry.

**`objective`** (`"discovery"`, default, or `"forecasting"`) says what validation measures.
Giving `objective`, `validation` or `tuning` when nothing is tunable raises.

| Model kind, objective | Criterion | Rule | Validation horizons (steps) |
|---|---|---|---|
| continuous, `"discovery"` | v1: derivative error against a fixed reference differentiation. **E1:** multi-step simulation error | tolerance: within 5 % of the best, then fewest terms | 10, 25, 50 |
| continuous, `"forecasting"` | multi-step simulation error | `"auto"`: 1-SE with ≥ 2 validation units, otherwise tolerance | v1: 10, 25, 50. **E1:** 100, 250, 500 |
| discrete and delay, either | multi-step simulation error (v1 context tuning of maps) | as above | as above |

If E1 is not approved, `autotune` with `objective="discovery"` on noisy data issues a warning that
derivative-based selection can underfit under noise (M6.5a: F1 0.72 versus 0.83 untuned).

**`validation`**: explicit validation trajectories (same structure as `x`; for per-trajectory
modes one continuation per trajectory), or `None` for an internal split. The internal split is
v1's: with one trajectory, the last `validation_fraction` (0.25) of it; with B ≥ 2 trajectories in
`mode="shared"`, whole trajectories (the last round(0.25·B) in input order). Per-trajectory modes
split **within** each trajectory (its last 25 %), because a held-out whole trajectory has no
coefficients of its own (new; v1 refused tuning with modes).

**Safeguards (v1, unchanged):** raw observations are split before any smoothing, differentiation
or delay windows; a gap of the largest stencil reach (for delay models max L + 1) separates
training from validation; continuous candidates are scored against one fixed reference
differentiation; a failed simulation is charged the maximum error, never dropped. Delay-model
tuning keeps its own minimum validation length and error scales; the merged pipeline keeps these
kind-specific steps (§7.3).

**`tuning=sindy.select.Options(...)`** holds the rarely changed knobs with v1 defaults:
`max_fits=200`, `validation_fraction=0.25`, `split="block" | "rolling"`, `n_folds=3`,
`n_validation_blocks=1`, `criterion` (`"derivative"`, `"one_step"`, `"simulation"`,
`"stability"`, `"aic"`, `"bic"`), `rule` (`"auto"`, `"1se"`, `"tolerance"`, `"min"`),
`tolerance=0.05`, `horizons`, `n_origins=20`, `n_bootstrap=8`, `n_thresholds=10`, `seed=0`,
`refit` (`True`: refit on training + validation segments; `"all"`: refit on all of `x`; `False`:
keep the training fit). A sealed test tail is not an option of `fit` (a model must not hold data it
may not read); studies use `sindy.select.split(..., test_fraction=)`.

**Per-trajectory modes.** With `mode="independent"`, settings that keep the term set
(threshold, ridge alpha, sparsity weight, differentiation, smoothing window) are tuned for each
trajectory separately. Settings that change the term set (library, degree, lags) cannot differ
between members of one model: under `autotune` they stay at their defaults in this mode, and an
explicit `"auto"` or list on them raises with the loop that does it:
`[sindy.fit(c, t, autotune=True) for c in contexts]`. With `"shared"` and `"shared_support"` one
setting is chosen for all trajectories.

**Too little data:** if a trajectory is too short for a reliable split, the fixed defaults are
used, a warning is issued, and the report's `fallback` is `True` (per trajectory in
`"independent"` mode). Never silent.

**Report:** `model.selection` has `objective`, `criterion`, `rule`, `chosen` (the chosen
settings), `candidates`, `scores`, `n_fits`, `seconds`, `fallback`, `warnings`, `failures`
(per-trajectory arrays in `"independent"` mode), and `.choose(criterion=, rule=, tolerance=)`,
which re-ranks the same fitted candidates without refitting and returns the settings it would
choose (refit with `sindy.fit(x, t, **settings)`).

**Not tunable in v2:** PDE and weak-form fits (`"auto"`, lists or `autotune` with `grid=` raise
`NotImplementedError`, as in v1); the optimizer family; Fourier frequencies.

### 3.11 Libraries

All libraries share:
- `lib.transform(z)` → Θ, and `lib.term_names(names)`;
- `a + b` (terms side by side) and `a * b` (all pairwise products);
- `variables=` (indices or names of the states and inputs the library acts on; default all);
- `.replace(**changes)`, `.params()`.

| Signature | Terms |
|---|---|
| `Polynomial(degree=2, include_bias=True, interaction_only=False, include_interaction=True, variables=None)` | monomials up to `degree` |
| `Fourier(n_frequencies=1, include_sin=True, include_cos=True, variables=None)` | sin(k x), cos(k x), k = 1..n |
| `Custom(functions, names=None, interaction_only=True, include_bias=False, arities=None, variables=None)` | your functions of one or several variables; `names` are format strings like `"exp({})"` |
| `Custom.from_function(f, term_names, variables=None)` | one function returning all of Θ |
| `PDELibrary(function_library=None, derivative_order=2, derivatives=None, include_bias=False, include_interaction=True, method="finite_difference", order=2)` | f(u), spatial derivatives (`derivatives=["x", "xx", "yy"]` restricts them), products |
| `WeakPDELibrary(<PDELibrary args>, n_test_functions=100, window_size=None, p=4, seed=0)` | the same terms in weak form against test functions (1 − s²)^p |

`variables=` replaces v1's `Subset` class; `*` replaces `Tensor`; `from_function` replaces
`FunctionLibrary`.

### 3.12 Sparse regression

All optimizers share `.fit(theta, y, sample_weight=None)` → result with `coefficients`,
`support`, `status`; `.replace()`, `.params()`. Rank-aware solves (certified Cholesky with SVD
fallback) and explicit solver status are unchanged (contract C2/C5).

| Signature | Method |
|---|---|
| `STLSQ(threshold=0.1, alpha=0.05, max_iter=20, normalize_columns=False, threshold_units="normalized", unbias=True, keep_terms=None, initial_guess=None)` | sequentially thresholded least squares (Brunton et al. 2016); `keep_terms` are never thresholded. `threshold_units` default unchanged pending Q-08. |
| `SR3(lam=0.005, regularizer="l0", nu=1.0, tol=1e-5, max_iter=30, penalty_weights=None, normalize_columns=False, unbias=False, initial_guess=None)` | sparse relaxed regularized regression; `SR3.from_threshold(threshold, nu=1.0)` |
| `ConstrainedSR3(<SR3 args>, constraint_lhs, constraint_rhs, constraint_order="term", enforce_constraints=True)` | SR3 subject to C vec(Ξ) = d |
| `Lasso(alpha=1.0, max_iter=1000, tol=1e-4, normalize_columns=False, unbias=False, initial_guess=None)` | L1-penalized least squares |
| `Ensemble(optimizer=None, n_models=20, bagging=True, n_samples=None, with_replacement=True, library_bagging=False, n_terms_to_drop=1, aggregator="median", seed=None)` | E-SINDy (Fasel et al. 2022) |

### 3.13 Derivatives

Called as `d(x, t)` → ẋ, same shape as `x`.

| Signature | Method |
|---|---|
| `FiniteDifference(order=2, derivative_order=1, boundary="one_sided")` | finite differences on uniform or irregular grids; `order` is the accuracy order |
| `SmoothedFiniteDifference(window_length=11, polyorder=3, order=2, derivative_order=1, boundary="one_sided", regress_on_smoothed=True, smoother=None)` | Savitzky–Golay smoothing, then finite differences; `regress_on_smoothed` fits the library on the smoothed states |
| `SavitzkyGolay(left=0.5, right=0.5, degree=3, in_samples=False)` | derivative of a local polynomial fit of `degree` over a window reaching `left` before and `right` after each point (time units, or samples with `in_samples=True`) |

### 3.14 Space, persistence, errors

- `Grid(*coords, periodic=False, axis_names=None)`, `Grid.uniform(shape, spacing, ...)`.
- `sindy.save(model, path)`, `sindy.load(path, library=None, differentiation=None)`: versioned
  JSON; v1 files stay readable; models with your own Python functions need `library=` again.
- `NotFittedError`, `ConvergenceWarning`. Messages name the argument, the value, the reason and the
  fix. They contain no project-internal identifiers (FEATURE_MATRIX ids move to a `.code`
  attribute of the exception, so contract C7 still holds and the text stays readable).

### 3.15 Submodules

| Module | Contents |
|---|---|
| `sindy.select` | `Options`, `Report`, and the building blocks for studies: `split`, `candidates`, `evaluate`, `choose` |
| `sindy.forecasting` | comparison forecasters with the same `fit(x, t)` / `forecast(x=None, steps=)` contract as `SINDy`: `Persistence()`, `LinearAR(lags, alpha=0.0, intercept=True)`, and experimental `DirectForecaster(horizons, lags=1, library=None, optimizer=None)`. `windows(series, context, steps, stride=1, start=0)` cuts rolling-origin context windows with the aligned truth (the place where off-by-one leakage happens). `errors(pred, truth)` returns per-member, per-step errors `(M, steps)` (NaN after a failure), the number of valid members per step, and the failure rate over all members; averages over completed members are reported only beside the failure rate |
| `sindy.pde` | `derivative(field, grid, axis, order)` and `reorder(field, layout)` |
| `sindy.compat.pysindy` | PySINDy 2.1-shaped classes (`SINDy`, `STLSQ`, `PolynomialLibrary`, ...) over the v2 core, for migration and the replayed upstream tests |

---

## 4. End-to-end workflows

All examples: `import numpy as np, sindy`. Every v1 equivalent is in
`docs/reviews/M8b_API_DESIGN.md` §2 and runs today; the v2 code below cannot run until phase 3.

### W1. First model (first-time user)

*Goal:* "I measured three variables of the Lorenz system. What equations produced them, and does
the model reproduce the data?"

```python
model = sindy.fit(X, t, state_names=["x", "y", "z"])     # names optional (default x0, x1, x2)
print(model)
# x' = -10.000 x + 10.000 y
# y' = 27.998 x - 0.999 y - 1.000 x z
# z' = -2.667 z + 1.000 x y
model.coefficients()            # (10, 3); rows = model.term_names
sim = model.simulate(X[0], t)   # row 0 = X[0]
sim.ok, np.abs(sim.x - X).max()
```

*Walk-through check:* four concepts (fit, print, coefficients, simulate); naming the states is
optional. Nothing to configure.
If `t` is a number, it is the step. If `sim.ok` is `False`, `sim.status.message` says why.

### W2. Noisy data

*Goal:* "My data are noisy. Smooth before differentiating and let the data pick the threshold."

```python
model = sindy.fit(X, t,
                  differentiation=sindy.SmoothedFiniteDifference(window_length=15),
                  optimizer=sindy.STLSQ(threshold="auto"))
print(model.summary())           # shows the chosen threshold, the candidates, and the validation split
```

### W3. Let validation choose everything (discovery and forecasting)

```python
disc = sindy.fit(X, t, autotune=True)                           # objective="discovery"
fore = sindy.fit(X, t, autotune=True, objective="forecasting")
disc.selection.chosen, disc.selection.n_fits, disc.selection.seconds
disc.selection.choose(rule="min")    # re-rank the same candidates without refitting
```

### W4. Several experiments (dynamical-systems researcher)

*Goal:* "Five experiments with different initial conditions; the same physics."

```python
shared = sindy.fit([X1, X2, X3, X4, X5], [t1, t2, t3, t4, t5])
```

*Goal:* "Five patients: same mechanism, different rates."

```python
per = sindy.fit(Xs, ts, mode="shared_support")
per.support()                     # (5, P, D), identical support in every trajectory
per[2].equations()                # patient 2's equations
per.simulate(x0, t)               # (5, K, D): x0 run through every patient's model
per.simulate(X0s, t)              # X0s (5, D): patient i from X0s[i]
per.simulate(grid_x0, t, all_pairs=True)   # grid_x0 (20, D) -> (5, 20, K, D)
per.forecast(steps=50)            # every patient continued with their own model
```

### W5. A system with an input

```python
model = sindy.fit(X, t, u=U)                           # U (T, m), sampled with X
sim = model.simulate(x0, t_new, u=U_new)               # U_new sampled at t_new, linear
sim = model.simulate(x0, t_new, u=U_new, u_interp="zoh")
sim = model.simulate(x0, t_new, u=lambda s: np.sin(s)[None])
pred = model.forecast(steps=100, u=U_future)           # U_future (101, m): inputs at the last sample and the 100 forecast times
```

### W6. Discrete map and partial observation

```python
m = sindy.fit(Xd, discrete=True)                  # logistic map: x0[k+1] = 3.700 x0[k] - 3.700 x0[k]^2
m.simulate(0.2, steps=50)                         # D = 1: a scalar is one initial state; 51 rows

# only x of a 2-D oscillator is measured: a delay model
m = sindy.fit(x_obs, t, lags=2, library=sindy.Polynomial(1))    # x_obs (T,) or (T, 1)
print(m)                                          # x0[k+1] = 1.990 x0[k] - 1.000 x0[k-1]
m.simulate(x_obs[:2], steps=200)                  # a window of L = 2 samples, oldest first
m = sindy.fit(x_obs, t, lags="auto", objective="forecasting")
m.lags, m.selection.chosen
```

### W7. Forecasting study (time-series researcher)

*Goal:* "Train on the first part, forecast 64 steps from 200 test windows, compare with
persistence and an AR model, and count failures."

```python
model = sindy.fit(X_train, t, autotune=True, objective="forecasting")
ctx, truth = sindy.forecasting.windows(X_test, context=50, steps=64, stride=10)  # (200, 50, D), (200, 64, D)
pred  = model.forecast(ctx, steps=64)              # pred.x (200, 64, D)
ar    = sindy.forecasting.LinearAR(lags=4).fit(X_train, t)
base  = sindy.forecasting.Persistence().fit(X_train, t)
for p in (pred, ar.forecast(ctx, steps=64), base.forecast(ctx, steps=64)):
    e = sindy.forecasting.errors(p, truth)
    print(e.failure_rate, e.n_valid[[0, 15, 63]], np.nanmean(e.errors, axis=0)[[0, 15, 63]])
    # e.errors (200, 64) per member: paired comparisons between methods are possible
```

*Leakage check:* `forecast` reads only the last row (or L rows) of each window; the training
split for `autotune` was taken on raw observations before any preprocessing.

### W8. Identify on an unseen context, then forecast it

*Goal:* "Each test case gives me a short context. Learn the dynamics from the context alone and
predict the next 64 steps." (v1: `sindy.forecast(context, horizon=64, dt=dt)`.)

```python
pred = sindy.fit(context, t_ctx).forecast(steps=64)
preds = sindy.fit(contexts, dt, mode="independent").forecast(steps=64)        # (B, 64, D), one model per context
preds = sindy.fit(contexts, dt, mode="independent", autotune=True,
                  objective="forecasting").forecast(steps=64)   # threshold and differentiation tuned per context
# everything tuned per context, including degree and lags (members may differ in terms):
preds = [sindy.fit(c, dt, lags="auto", objective="forecasting").forecast(steps=64) for c in contexts]
```

The refit is visible in the code (S11). Latency per context: `model.status.seconds` (fit, per
trajectory), `model.selection.seconds` (tuning), `pred.status.seconds` (forecast, per member).

### W9. A PDE

```python
g = sindy.Grid(x)                              # 1-D grid
model = sindy.fit(u, t, grid=g)                # default PDELibrary(); u (T, X)
print(model)                                   # u_t = -1.000 u u_x + 0.100 u_xx
u_t = model(u)                                 # on the fitted grid
weak = sindy.fit(u_noisy, t, grid=g, library=sindy.WeakPDELibrary(n_test_functions=200))
```

### W10. Uncertainty from an ensemble

```python
model = sindy.fit(X, t, optimizer=sindy.Ensemble(sindy.STLSQ(), n_models=50, seed=0))
model.ensemble.inclusion_probability          # (P, D)
model.ensemble.coefficients                   # (50, P, D)
```

### W11. Constraints and protected terms

```python
opt = sindy.STLSQ(threshold=0.1, keep_terms=["x", "y"])          # never threshold x, y
opt = sindy.ConstrainedSR3(constraint_lhs=C, constraint_rhs=d)   # C vec(Ξ) = d, columns in term order
```

### W12. Save, reload, refit the same configuration

```python
sindy.save(model, "lorenz.json")
m2 = sindy.load("lorenz.json")
m3 = sindy.fit(X_other, t, **model.settings)   # tuned values are now fixed values: no re-tuning
```

### W13. Building blocks (package maintainer, method developer)

```python
lib = sindy.Polynomial(2) + sindy.Fourier(1, variables=["x"])
theta = lib.transform(X); names = lib.term_names(["x", "y"])
x_dot = sindy.SmoothedFiniteDifference()(X, t)
res = sindy.STLSQ(threshold=0.05).fit(theta, x_dot)
res.coefficients, res.status
```

### W14. Coming from PySINDy

```python
from sindy.compat import pysindy as ps
model = ps.SINDy(feature_library=ps.PolynomialLibrary(2), optimizer=ps.STLSQ(threshold=0.1))
model.fit(X, t=dt); model.print(); model.coefficients()      # D × P, PySINDy's orientation
```

---

## 5. Design review through four users' eyes

I walked through W1–W14 as each user and changed the design wherever something was confusing,
redundant or unsafe (§5.1–5.4). Two independent reviewers then reviewed the draft (§5.5); every
finding is resolved in this version.

### 5.1 First-time scientist

| Problem found in the earlier proposal | Resolution |
|---|---|
| Two ways to fit (`sindy.fit` and `SINDy(...).fit`) with two signatures to keep in sync | One: `sindy.fit`. `SINDy` is the result type. Refit with `**model.settings`. |
| Two model classes (`SINDy`, `DiscreteSINDy`) plus `HistoryModel` | One class; `discrete=` and `lags=` (S1, S8). |
| `print(model)` and `model.print()` | `print(model)` only. |
| `tune=True | "discovery" | "forecasting"` mixed a switch with a choice | `autotune=True` plus `objective=` (S9). |
| Separate `thresholds=`, `degrees=`, `differentiations=` lists in the tuning options | A list on the setting itself: `Polynomial(degree=[2, 3])`. One place per setting. |
| `"shared_terms"` (proposed rename) is not the literature term and clashes with `support()` | Keep `"shared_support"`, consistent with `support()`. |
| `Subset`, `Tensor`, `FunctionLibrary`, `.on([...])` | `variables=`, `*`, `Custom.from_function`. |
| An `(L, D)` initial window for a delay model looks like L initial states | Strict shape rule (§3.5) and an error that shows the expected shapes. |
| Tuning can be slow and the user may not know why | `summary()` and `selection` report `n_fits` and `seconds`; `max_fits` caps the work. |

### 5.2 Dynamical-systems researcher

| Question | Resolution |
|---|---|
| Is Ξ oriented like the formula? | Yes, P × D; PySINDy's D × P only in the compatibility layer. |
| Does the threshold mean what I think under column normalization? | `threshold_units` is explicit; the default stays until the separate Q-08 study (no silent change). |
| Where does a forecast start when I fitted on smoothed states? | The raw last observation (§3.6), as in the M6c evidence; documented. |
| Does a diverging simulation hide? | No: NaN after failure, per-member status, failure rate counted in `forecasting.errors`. |
| PDE simulation? | Refused explicitly, as in v1. Listed as a gap. |
| Is `autotune` trustworthy for discovery? | Not with the v1 criterion: under noise it was worse than no tuning (M6.5a). E1 proposes the evidence-backed change; until approved, the documentation says so. |
| Shared physics with per-experiment parameters? | `mode="shared_support"`, `model[i]`, broadcasting and `all_pairs`. |

### 5.3 Time-series forecasting researcher

| Question | Resolution |
|---|---|
| Can a forecast see the future or the test set? | `forecast` reads only the last L rows of what it is given; tuning splits raw data before preprocessing, with a gap (§3.10). |
| Can I forecast many windows cheaply? | `forecast(windows, steps)` with a `(W, L, D)` or `(W, T, D)` batch; `method="rk4"` runs the batch vectorized. |
| Do baselines follow the same contract? | `Persistence`, `LinearAR` and `DirectForecaster` have `fit` / `forecast(x, steps)` and return `Trajectory`. |
| Are failed forecasts dropped from my averages? | `forecasting.errors` reports the failure rate over all members first and completed-member errors separately (the frozen SINDy-Bench policy). |
| Context-based forecasting (identify on the context)? | `fit(context).forecast(steps)`; batched with `mode="independent"`; tuned per context. |
| Direct multi-step? | `sindy.forecasting.DirectForecaster`, marked experimental (M6.5b: not better). |
| History length chosen by validation? | `lags="auto"` with forecasting horizons. |

### 5.4 Numerical-computing and package maintainer

| Concern | Resolution |
|---|---|
| Class hierarchies (`_Model`, `_DelayForecaster`, `_DelaySINDy`) | Gone: one model class, plain functions per model kind (§7). |
| Return types that change with options | Always `Trajectory` from `simulate`/`forecast`; shapes follow input shapes as in NumPy. |
| Silent no-ops | Every inapplicable argument raises (§3.2). |
| Dependencies | NumPy and SciPy only; no optional backends in v2. |
| Deprecation sprawl | v1 aliases in one module (`sindy/_v1.py`), counted with compatibility, deleted after one release. |
| Frozen benchmark | Frozen protocols pin a commit and keep running on v1. v2 enters the bench through a new versioned protocol whose gate is bitwise-identical outputs (§9). |
| Hidden polymorphism in `"auto"` | "auto" and lists are validated when the component is constructed and resolved in one function (`select.resolve`); the fitted model stores only concrete values. |

### 5.5 Independent review of the draft

Two independent reviewers read the first draft and checked it against the code: one as a
first-time scientist and a dynamical-systems researcher, one as a forecasting researcher and a
package maintainer. Both found two blockers and agreed on most major points. Every finding was
checked; all are accepted and resolved in this version.

| Finding (reviewer) | Severity | Resolution |
|---|---|---|
| Per-trajectory tuning could give members different degrees or lags, which one model with one `term_names`, `lags` and `settings` cannot hold (both) | blocker | In `"independent"` mode only term-preserving settings are tuned per trajectory; term-changing settings are shared, and fully separate tuning is a loop (§3.10, W8). |
| `"auto"` without the base value, and with no specified order, cannot reproduce the M7 "selected" pool bitwise; the forecasting rule, `refit="all"` and the delay-model pipeline were misdescribed (maintainer) | blocker | "auto" = default first, then the grid; enumeration, thinning and tie order specified; `refit` takes `True`, `"all"`, `False`; per-kind spaces and steps kept; the bench adapter may pass v1's pool through `sindy.select` (§3.10, §9). |
| `forecast` inputs: "past inputs are not needed" is false; v1 needs the input at the last observation (both) | major | `u` has `steps + 1` rows from the last observation time, as in v1 (§3.6). |
| Shape rules differed silently between `model(x)` and `simulate`; D = 1 undefined; `(L, D)` → `(D,)` inconsistent (both) | major | One unit per method (trajectory or initial condition), a shape table, an explicit D = 1 rule, row counts stated (§3.4). |
| The validation split was misdescribed (v1 holds out whole trajectories when B ≥ 2), which also breaks per-trajectory modes (scientist) | major | Text corrected; per-trajectory modes split within each trajectory (§3.10). |
| "Continue the training trajectories" undefined after tuning, sealed tails and load (both) | major | Always the B trajectories passed to `fit`, from their ends; tails stored and saved; `test_fraction` removed from `fit` (§3.6, §3.10). |
| "Unset" for `autotune` was ambiguous and needed hidden markers (both) | major | Per-component rule: a component you pass is never auto-tuned except fields you mark (§3.10). |
| Discrete models: no step check; "discovery" meant a derivative criterion for maps (scientist) | major | Step check; maps always use the simulation criterion, as v1 context tuning did (§3.6, §3.10). |
| v1 capabilities lost without mention: cubic interpolation, `stop=`, the fast `rhs`, a PDE model on another grid, index-array `trajectory=`, asymmetric Savitzky–Golay windows (both) | major | Kept, except index-array assignment, which is replaced by `all_pairs`/`model[i]` and listed (§3.3, §3.5, §3.7, §6). |
| Breaking changes the aliases cannot cover: `coefficients` property → method, `forecast(x0)` now means something else (both) | major | Listed in §6.2 with a transition `FutureWarning` and the migration guide. `coefficients()` stays a method (the M8b target experience); the reviewers preferred properties. |
| SLOC estimate optimistic: merges remove less under bitwise identity, new capability under-costed, the phase-2 gate counts both APIs (maintainer) | major | Budget revised to ≈ 4,550–5,000; v1 wrappers live in `_v1.py` from phase 2; the core gate moves to phase 3 (§8, §10). |
| Four import cycles, not two; `fit` in `model.py` keeps one by design (maintainer) | minor | `fit` moves to `_api.py` above `model` and `select` (§7). |
| Forecasting tools: `errors` hid failures and gave no per-member errors; no window helper; per-member latency lost (maintainer) | minor | `errors` returns per-member errors and valid counts; `forecasting.windows`; `seconds` per member (§3.15, §3.8). |
| "input" vs `control_names`; PDE field `u` vs control `u` (scientist) | minor | The word is **control** (SINDYc); the field name `u` is documented. |
| Default names `x, y, z` changed v1 term names (both) | minor | Already reverted to `x0, x1, ...` before the reviews finished. |
| `sparse_ind` → `keep_terms` is a complement, not a rename (scientist) | minor | Stated in §6.1. |
| E1: long horizons untested for history tuning on non-chaotic systems (errata E5); warn if E1 is rejected (scientist) | minor | Added to E1 and §3.10. |
| E1 after the API_v2 freeze would freeze twice (maintainer) | nit | E1 is decided before phase 3 and the freeze happens once (§10). |
| `Ensemble(seed=None)` not reproducible by default (scientist) | nit | Default `seed=0` (§6.2). |
| Typos, threshold-grid bound, missing executive report, submodule names for the snapshot | nit | Fixed. |

---

## 6. Mapping from v1

### 6.1 Top-level names (all 50)

| v1 | v2 |
|---|---|
| `fit` | `fit`: `t` second positional; `dt=` → `t`; `tune=`/`objective=` → `autotune=`/`objective=`; `budget=` → `tuning=Options(max_fits=)`; `feature_names` → `state_names`; `weights="trajectories"` → `balance_trajectories=True` |
| `SINDy` | `SINDy` (result type): `forecast(x0, steps)` → `simulate(x0, steps=)`; `predict_derivative(x)` → `model(x)` (fields: `model(u, grid=)`); `rollout_error` → `simulation_error`; `rhs()` kept; `print()` → `print(model)`; `trajectory=i` → `model[i]`, index arrays → `all_pairs` or a loop; `coefficients`, `support` properties → methods; `include_initial` removed (simulate includes row 0, forecast excludes it) |
| other v1 model members | `params()` → `.settings`; `kind` → `.discrete`; `n_controls` → `len(model.control_names)`; `field_info` → `.grid` and `summary()`; `HistoryModel.delay_names`/`n_features` → `term_names`/`len(term_names)` |
| `DiscreteSINDy` | `sindy.fit(x, discrete=True)`; `predict_next(x)` → `model(x)`; `forecast` → `simulate` |
| `HistoryModel` | `sindy.fit(y, t, lags=L)` (default state names `y0, ...` → `x0, ...`) |
| `forecast` | `sindy.fit(context, t).forecast(steps=)`; `kind="history"` → `lags=`; batch → `mode="independent"` |
| `Forecast`, `BatchForecast`, `ContextForecast`, `BatchContextForecast`, `RolloutStatus` | `Trajectory` and `Trajectory.status` |
| `DirectForecaster` | `sindy.forecasting.DirectForecaster` |
| `baselines` (module) | `sindy.forecasting` (`Persistence`, `LinearAR(lags=)`; was `order=`) |
| `forecasting` (module) | `sindy.forecasting` (new contents) |
| `simulate` | internal `sindy.integrate.solve` (used by `model.simulate`) |
| `save`, `load` | unchanged |
| `Polynomial`, `Fourier`, `Lasso`, `Grid`, `NotFittedError`, `ConvergenceWarning` | unchanged (`Grid(names=)` → `axis_names=`) |
| `Custom` | `Custom` (+ `from_function`, `variables=`) |
| `FunctionLibrary` | `Custom.from_function` |
| `Tensor` | `a * b` |
| `Subset` | `variables=` |
| `parameterized` | `sindy.libraries.parameterized` |
| `PDELibrary` | `PDELibrary` (`multiindices` → `derivatives`) |
| `WeakPDELibrary` | `WeakPDELibrary` (`n_windows` → `n_test_functions`, `window` → `window_size`) |
| `STLSQ` | `STLSQ` (`sparse_ind`, the terms that ARE thresholded, → its complement `keep_terms`, by name or index; `threshold`/`alpha` accept `"auto"` or lists) |
| `SR3` | `SR3` (`weights` → `penalty_weights`; `regularizer="weighted_l1"` etc. → the plain name plus `penalty_weights`; `l0_weight` → `from_threshold`) |
| `ConstrainedSR3` | `ConstrainedSR3` (`project_output` → `enforce_constraints`; `constraint_order="feature"` → `"term"`; `inequality_constraints` stays refused natively, available through `sindy.compat.pysindy` as in v1) |
| `Ensemble` | `Ensemble` (`library_ensemble` → `library_bagging`, `n_subset` → `n_samples`, `n_candidates_to_drop` → `n_terms_to_drop`; default `seed=None` → `seed=0`) |
| `FiniteDifference`, `SmoothedFiniteDifference` | unchanged names (`d` → `derivative_order`) |
| `SavitzkyGolay` | `SavitzkyGolay` (`order` → `degree`, `iwindow` → `in_samples`; `left`/`right` kept, so asymmetric windows remain) |
| `finite_difference` | `sindy.differentiation.finite_difference` |
| `to_canonical` | `fit(layout=)`, `sindy.pde.reorder` |
| `interpolate_control` | internal (`u_interp="linear" | "zoh" | "cubic"`) |
| `ControlRangeError` | `sindy.controls.ControlRangeError` (subclass of `ValueError`) |
| `reorder_constraints` | `sindy.compat.pysindy.reorder_constraints` |
| `FitStatus`, `SolverStatus` | reached as `model.status` (classes internal) |
| `r2_score`, `rmse` | `model.score`, `sindy.forecasting.errors` |
| `select` (module) | `select` (`Options`, `Report`, `split`, `candidates`, `evaluate`, `choose`) |
| `pde`, `ensemble`, `weak` (modules) | `pde` documented; `ensemble`, `weak` internal |
| `__version__` | unchanged |

### 6.2 Behaviour changes (not just names)

| Change | Why | Evidence gate |
|---|---|---|
| `fit(u, t, grid=g)` defaults to `PDELibrary()` | v1 silently fits a meaningless pointwise model (D1) | new test; no frozen case uses the old behaviour |
| A single initial state broadcasts over a per-trajectory model; `all_pairs` | S7 | new tests; v1 raised, so no result changes |
| Explicit components are no longer searched by tuning | S10. v1 `tune=True` still varied the degree of a user-given `Polynomial`, the threshold of a user-given `STLSQ`, and added three differentiations to a user-given one | the M7 "selected" baseline passes explicit components and relies on that v1 behaviour; the v2 bench adapter writes the same search explicitly (`threshold="auto"`, `degree=[case degree]`, `differentiation=[given, FD4, SFD7, SFD15]`) and must reproduce it bitwise (§9) |
| `mode="independent"` + tuning tunes term-preserving settings per trajectory | v1 refused tuning with modes | new tests. v1 context tuning (`sindy.forecast(..., tune=True)`) is reproduced per context by the loop `[sindy.fit(c, ...) for c in contexts]` with v1's pool given through `sindy.select` (§9.3) |
| Delay models gain modes and sample weights | unification | new tests; `lags=L` with defaults equals v1 `HistoryModel(L)`: verify bitwise |
| Unsupported-feature messages drop internal ids from the text | readability; id kept in `.code` | C7 test reads `.code` |
| E1 (if approved): discovery criterion and forecasting horizons | M6.5 evidence | M7.1 re-freeze of the selected and history settings |
| `model.forecast(x0, steps)` (v1: simulate from an initial state) now continues observations `x` | S4, S5. Cannot be aliased: the same call means something else | during the transition release the first `forecast(x, ...)` call per session issues a `FutureWarning` pointing to `simulate`; the migration guide leads with it |
| `coefficients`, `support` become methods | the M8b target experience; methods return copies of arrays | v1 code `np.asarray(model.coefficients)` gets an object array: listed first in the migration guide; frozen adapters run at their pinned commit |
| `Ensemble(seed=)` default `None` → `0` | reproducible by default, like `select` | ensembles with an explicit seed unchanged; frozen cases pass seeds |
| Per-trajectory modes can be tuned; their validation split is within each trajectory | v1 refused; a held-out whole trajectory has no coefficients of its own | new tests |
| `test_fraction` leaves `fit` (stays in `sindy.select.split`) | a fitted model must not hold data it may not read | no frozen case uses it through `fit` |
| A discrete model refuses `forecast` data at a different step | v1 silently produced wrong forecasts for resampled data | new test |

---

## 7. Architecture

### 7.1 Principles

- **Data flows one way:** raw input → one normalized batch → rows (Θ, target, weights) →
  coefficients → a fitted model → predictions. Each step is a function; there is one class for the
  model and frozen dataclasses for components and records.
- **One normalization layer.** Every public entry point (`fit`, `model(x)`, `simulate`,
  `forecast`, `score`, tuning) turns its inputs into the same `Batch` once, by the shape rules of
  §3.4; nothing downstream re-validates.
- **Model kinds are data, not subclasses.** Continuous, discrete/delay and field models differ in
  three functions: how rows are built, how one step is taken, and how terms are named.
- **Tuning is configuration search over the same fit.** `select` resolves `"auto"`/lists into an
  ordered candidate pool and calls the same row-building and fitting functions. The pipeline is
  shared (split → candidates → fit → score → choose → refit); the steps that differ per model kind
  (reference differentiation and derivative scores for continuous models; purge, minimum
  validation length and error scales for delay models) stay as small kind-specific functions, so
  v1 results stay bitwise reproducible.
- **No upward imports.** `_api.fit` sits above `model` and `select`; `model` never imports
  `select`; `pde` and `weak` provide row builders and never import `model`.

### 7.2 Modules (v2)

| Module | Responsibility | Replaces |
|---|---|---|
| `__init__.py` | re-exports | |
| `_api.py` | `fit`: argument checks per model kind, `autotune` resolution, dispatch to `select.tune` or a single fit | `model.fit`, `SINDy.fit`, `DiscreteSINDy.fit`, `HistoryModel.fit` signatures |
| `_data.py` | `Batch` (trajectories, times, controls, weights, names), the §3.4 shape rules, broadcasting and `all_pairs` | `_validate.py`, the input helpers of `model.py`, `forecasting._prepare/_regular_step` |
| `model.py` | `SINDy`; row builders for continuous and discrete/delay data; `fit_rows` (modes); `__call__`, `rhs`, `simulate`, `forecast`, `score`, display | `model.py`, `forecasting.HistoryModel` |
| `integrate.py` | `solve` (adaptive with guards, rk4), `rk4_batch`, `iterate`, `Trajectory` | `simulate.py` |
| `controls.py` | control interpolation (linear, zoh, cubic) | unchanged |
| `libraries.py` | libraries, `variables=`, `+`, `*`, tunable-field validation | `libraries.py` |
| `differentiation.py` | finite differences, smoothing, Savitzky–Golay | unchanged algorithms |
| `optimizers.py` | STLSQ, SR3, ConstrainedSR3, Lasso, certified solves | unchanged algorithms |
| `ensemble.py` | E-SINDy | unchanged algorithm |
| `pde.py`, `weak.py` | grids, spatial derivatives, field rows, weak form | unchanged algorithms; field-fit glue goes through `Batch` |
| `select.py` | `resolve`, `split`, `candidates`, `evaluate`, `choose`, `tune`, `Options`, `Report` | `select.py` including `tune_context`/`_tune_map`, `forecasting._tune` |
| `forecasting.py` | `Persistence`, `LinearAR`, `DirectForecaster`, `windows`, `errors` | `baselines.py`, `forecasting.DirectForecaster` |
| `io.py` | save/load, including delay models and the stored trajectory ends | `io.py` |
| `compat/pysindy.py`, `_v1.py` | outside the core budget | |

### 7.3 Data flow

```
_api.fit(x, t, ...)
  ├─ checks: settings that do not apply to this model kind raise
  ├─ _data.collect(x, t, u, weights, names)              -> Batch
  ├─ select.resolve(components, lags, autotune, mode)     -> one config, or an ordered pool
  ├─ pool:   select.tune(Batch, pool, objective, validation, options)
  │            split raw Batch -> rows on training segments -> fit each candidate
  │            -> score on validation (kind-specific scores) -> choose -> refit -> Report
  └─ config: model.build(Batch, config)
               rows: continuous (differentiate, Θ(x,u)) | discrete (delay windows) | field (pde/weak)
               fit_rows(rows, optimizer, mode) -> Ξ (P,D) or (B,P,D), status
               -> SINDy(config, Ξ, names, status, trajectory ends, selection)

model(x) / simulate / forecast
  ├─ _data: units -> members (unit i, Ξ_i) by §3.7
  ├─ step: continuous rhs (active terms, polynomial fast path) | discrete map
  └─ integrate.solve / rk4_batch / iterate -> Trajectory
```

### 7.4 What disappears

`_Model` base class; `DiscreteSINDy`; `HistoryModel`, `_DelayForecaster`, `_DelaySINDy`;
`sindy.forecast`, `ContextForecast`, `BatchContextForecast`, `Latency`; `Forecast`,
`BatchForecast`, `RolloutStatus` as public types (→ `Trajectory`); `select.tune_context`,
`select._tune_map` and `forecasting._tune` as separate entry points (their kind-specific steps
move into the shared pipeline); the four duplicated fit signatures; the `include_initial`,
`trajectory=` and `control=` arguments; dead code D7–D9.

### 7.5 Kept on purpose (looks reducible, is not)

From the M8a architecture review, unchanged: the certified Gram/Cholesky gate with SVD fallback;
the ConstrainedSR3 feasibility and blow-up diagnostics; the adaptive integrator guards; the
weak-form moment-corrected quadrature and byte-bounded cache; the separate single-member rk4
(bitwise identity); every selection leakage safeguard (purge from stencil reach, fixed reference
differentiation, failure charging, fold-local scales); the polynomial fast path of the right-hand
side; explicit validation messages.

### 7.6 Complexity targets

- No function above cyclomatic complexity 25 (v1: 82 in `select.tune`, 55 in `_tune_map`; F1
  reached 32) and none above 60 SLOC.
- No import cycles. v1 has four (model ↔ pde, model ↔ select, select ↔ forecasting, optimizers ↔
  ensemble, the last two through lazy imports).
- Every public function documents its shapes; every option that does not apply raises.

---

## 8. Line-count budget

SLOC = non-blank, non-comment, non-docstring lines, measured by the M8a tool
(`results/m8a/*/eval/g3_complexity.md`). v1 figures are from the A5 tree (the current head differs by
under 20 lines). v2 figures are estimates. They were revised upwards after the independent review,
which showed that bitwise reproduction keeps kind-specific tuning steps and that the new capability
costs more than first estimated.

| v2 module | v1 source | v1 SLOC | v2 estimate | Main changes |
|---|---|---:|---:|---|
| `__init__.py` | | 32 | 25 | 20 names |
| `_api.py` | the four fit signatures | (in model/forecasting) | 120–160 | one `fit`, per-kind checks, autotune resolution |
| `_data.py` | `_validate.py` + input helpers | ≈225 | 220–260 | shape rules, broadcasting, `all_pairs` (new) |
| `model.py` | `model.py` + `HistoryModel` | ≈950 | 680–780 | one class; discrete and delay rows share code; `forecast`; trajectory ends |
| `integrate.py` | `simulate.py` | 210 | 195–210 | `Trajectory` replaces three result classes |
| `controls.py` | | 92 | 90 | |
| `libraries.py` | | 335 | 305–325 | `variables=` replaces `Subset`; tunable-field checks |
| `differentiation.py` | | 201 | 180–195 | Tier-1 tidy |
| `optimizers.py` | | 767 | 705–740 | Tier-1 tidy; safeguards kept |
| `ensemble.py` | | 204 | 180–195 | |
| `pde.py` | | 442 | 395–425 | field glue through the common batch |
| `weak.py` | | 276 | 265–275 | algorithm untouched |
| `select.py` | `select.py` + `forecasting._tune` | ≈1,080 | 900–1,000 | one pipeline with kind-specific steps; resolve; per-trajectory tuning |
| `forecasting.py` | `baselines.py` + `DirectForecaster` | ≈270 | 230–280 | + `windows`, `errors` |
| `io.py` | | 126 | 135–160 | delay models, trajectory ends |
| **native core** | | **5,246** | **≈4,600–5,100** | central ≈ 4,850 |
| `compat/pysindy.py` | | 1,231 | 1,150–1,300 | maps PySINDy onto v2 (counted separately) |
| `_v1.py` (one release) | | 0 | 150–250 | v1 wrappers and aliases with `DeprecationWarning`, then deleted |

**Where it comes from** (central): one model class and one fit path ≈ −300; context forecasting
and its result types ≈ −170; tuning entry points merged ≈ −120; input layer ≈ −60; library and
result-type merges ≈ −60; M8a Tier-1 tidies ≈ −250; new capability (broadcasting, `all_pairs`,
candidate lists and resolution, per-trajectory tuning, trajectory ends in `io`, `windows`,
`errors`, per-kind argument checks) ≈ +400. Nothing is dropped: §6 maps every v1 capability.

**Verdict.** The 4,000–5,000 target is reachable with the central estimate, but not with a wide
margin: the upper end of the range is above it. Phase 3 therefore ends with a measured gate
(core ≤ 5,000). If it is missed, phase 3b applies the remaining reductions in this order before
the freeze: the evaluation table and report code in `select.py`; shared SR3/ConstrainedSR3
iteration code in `optimizers.py`; the M8a Tier-2 proposals. Safeguards are not candidates. An
independent estimate from the review puts the core at 4,600–5,000 (central ≈ 4,800).

---

## 9. Contracts, verification and equivalence gates

1. **Versioned freeze, once.** v2 is frozen as `docs/contracts/API_v2.json` and CONTRACTS-v1.0
   (C1–C9 carried over; C7 now reads the exception's `.code`). The snapshot includes the public
   submodule names (`sindy.select`, `sindy.forecasting`, `sindy.pde`,
   `sindy.libraries.parameterized`, `sindy.differentiation.finite_difference`,
   `sindy.controls.ControlRangeError`). E1 is decided before the freeze, so defaults are frozen
   only once. The M7 freeze (API_v1, CONTRACTS-v0.5) remains as historical evidence, and frozen
   protocols keep running at the commits they pin.
2. **Numerical identity gate (phases 2 and 3).** The M7 baseline protocols (2,180 default, 2,180
   selected, 180 history cases) re-run through the new code must be bitwise identical to the M7
   baselines, except where a change is listed in §6.2 and approved. A new bench adapter calls v2
   (the frozen adapters are not edited). It reproduces the "selected" setting by writing v1's search
   explicitly (`threshold="auto"`, `degree=[case degree]`, `differentiation=[given, FD4, SFD7,
   SFD15]`, the same `max_fits`), or, where the public form cannot express a v1 detail, by passing
   v1's pool to `sindy.select.tune(pool=...)`.
3. **Equivalence tests written before the code (phase 0), red until implemented:**
   - `sindy.fit(x, t, lags=L)` ≡ `HistoryModel(L).fit(x, dt)` (coefficients, forecasts);
   - `sindy.fit(c, t).forecast(steps=H, u=...)` ≡ `sindy.forecast(c, horizon=H, dt=..., u=, u_future=)`
     for kinds state, discrete and history, untuned;
   - v1 tuned context forecasts ≡ the per-context loop with `refit="all"` and v1's pool through
     `sindy.select` (v1 context tuning used `refit="all"`, the forecasting objective, history
     base L = 4 and the degree space (1, 2));
   - `sindy.fit(cs, t, mode="independent").forecast(steps=H)` ≡ the v1 untuned batch context
     forecast;
   - `sindy.fit(x, t, autotune=True)` ≡ v1 `tune=True` with default components;
   - `model(x)` ≡ v1 `predict_derivative`/`predict_next`; `simulate` ≡ v1 `forecast(...,
     include_initial=True)`;
   - every M8b "before" example has a v2 counterpart with identical numbers.
4. **Negative controls.** The M5 and M6 negative controls run against v2. Phase 0 hardens their
   anchors (they key on source text and broke three bit-identical M8a refactors) so that they key
   on behaviour.
5. **Independent review and re-review** at the end of phases 2 and 3 (and 4 if E1 is approved), as
   for every milestone.

---

## 10. Phased implementation plan

Each phase ends with the full suite, CI, the identity gate where it applies (§9.2), SLOC and
complexity recorded in `results/trajectory/`, and a checkpoint tag. Nothing is pushed without
approval.

| Phase | Content | Public API | Gate | Review |
|---|---|---|---|---|
| **0. Groundwork** | Harden negative-control anchors; write the §9.3 equivalence tests and the v2 examples as executable specs that are expected to fail; write the v2 bench adapter; measure baseline SLOC and complexity | v1 unchanged | suite green except the new specs | lead |
| **1. Defects** | Fix D1–D13 on v1 (D1 default PDE library, D2 library `+` type check, D3–D5 and D10–D13 docs and messages, D6 module shadowing, D7–D9 dead code) | v1 + the D1 fix | identity gate; new test for D1 | lead + reviewer spot check |
| **2. Internal restructuring** | `_data.Batch`; `_api.fit`; one model core with row builders (continuous, discrete/delay, field); `integrate.py`; one tuning pipeline with kind-specific steps; no import cycles. v1 classes become thin wrappers in `_v1.py` | v1 still served, from `_v1.py` | identity gate; cc ≤ 25; core SLOC measured (no gate yet) | independent review + re-review |
| **3. v2 surface** | `fit(x, t, discrete=, lags=, autotune=, objective=)`, `model(x)`, `rhs`, `simulate`, `forecast(x=None, steps=)`, broadcasting and `all_pairs`, `Trajectory`, `"auto"` and candidate lists, per-trajectory tuning, `forecasting` module, `select.Options`/`Report`, trajectory ends in `io`; E1 defaults if approved; compat layer rebased on v2; API_v2 freeze | v2; v1 names warn | identity gate through v2 (with the approved §6.2 changes); §9.3 specs green; replayed upstream tests no worse; **core ≤ 5,000 SLOC** (else 3b) | independent review + re-review |
| **3b. Reduction (only if needed)** | the §8 reductions, in order | none | core ≤ 5,000; identity gate | reviewer spot check |
| **4. E1 re-freeze (only if E1 approved)** | M7.1: re-run the selected and history baseline settings under a new protocol id frozen before the run; report against v1 selection | none | protocol frozen before the run | independent review |
| **5. Documentation** | README, quickstart, tutorials and guides rewritten on v2; every example executed in CI; migration guide v1 → v2 leading with the §6.2 changes | | docs CI | lead |
| **6. Cleanup (next release)** | delete `_v1.py` | v2 only | suite | lead |

Effort, from M3–M8 experience on this machine: phase 0 ≈ 0.5 day, 1 ≈ 0.5 day, 2 ≈ 2 days,
3 ≈ 3 days, 4 ≈ 1 day plus the re-run, 5 ≈ 1 day, of agent time, plus lead-side identity runs
(≈ 65 min each). All within the existing subscription; no paid compute.

---

## 11. Decisions

### 11.1 Made here (routine engineering, naming, organization, search spaces)

| # | Decision | Reason |
|---|---|---|
| R1 | One class `SINDy` for every model kind; no public constructor-based fitting | S1; one way to fit; ≈ −300 SLOC |
| R2 | `lags` implies `discrete=True`; `discrete=False` with `lags` raises | continuous delay equations are not supported; explicit wins (S10) |
| R3 | One unit per method (trajectory, or initial condition for `simulate`), with the §3.4 shape table and a D = 1 rule | no ambiguity between a window, a trajectory and a batch |
| R4 | `forecast` starts from the raw last observation(s) of the trajectories passed to `fit` (or of `X_new`), with `steps + 1` control rows; a discrete model refuses another step | M6c and v1 alignment carry over; no hidden smoothing (S11) |
| R5 | Broadcasting rule of §3.7; `all_pairs` puts the model axis first | S7; one rule for `model(x)`, `simulate`, `forecast` |
| R6 | A tunable setting is a value, `"auto"` (default first, then the grid) or a list; `autotune` makes `"auto"` every tunable setting of a component you did not pass | S9, S10; one place per setting; v1 pool reproducible |
| R7 | `objective` and `validation` top level; everything else in `select.Options`; `refit` ∈ {True, "all", False}; `test_fraction` only in `select.split` | the two choices people make; a model never holds sealed data |
| R8 | `"independent"` tunes term-preserving settings per trajectory; term-changing settings are shared or tuned by a loop | one model must have one term set |
| R9 | `"shared_support"` kept (not renamed) | literature term; matches `support()` |
| R10 | `Trajectory` is the only output type (a list of them for members of different lengths) | fewer types |
| R11 | `sindy.forecasting` holds the comparison forecasters, `windows` and `errors`; direct forecasting experimental | one home for forecasting-study tools (M6.5b) |
| R12 | `coefficients()`, `support()`, `equations()`, `summary()` methods; `term_names`, `complexity`, `status` properties; `print(model)`; `model(x)` plus a fast `rhs` | the M8b target experience; methods return new arrays, properties labels and records |
| R13 | Compatibility stays in-tree as `sindy.compat.pysindy`, counted separately; v1 wrappers in `_v1.py` for one release | S12 allows separate accounting; no second distribution |
| R14 | Exception ids move from message text to `.code` | readable messages; C7 still testable |
| R15 | PDE tuning and PDE simulation stay refused | not implemented in v1; no evidence base |
| R16 | Default state names stay `x0, x1, ...`; the word for `u` is "control"; `Ensemble(seed=0)` by default | no gratuitous change; SINDYc's term; reproducible by default |

### 11.2 Escalated: need your decision

**E1. Evidence-based tuning defaults (scientific).** Adopt the M6.5 results for v2: the
continuous discovery objective uses the multi-step simulation criterion (S2) instead of the
derivative criterion, and the forecasting objective and `lags="auto"` use validation horizons
(100, 250, 500). Evidence: M6.5a contrast C3 (+0.138 F1, p = 0.0004) with no per-system F1
regression; M6.5b B1/B2 reject in favour of long horizons. Under noise the v1 discovery rule is
worse than not tuning (F1 0.72 vs 0.83 untuned). Caveat (errata E5): for history-length tuning,
horizons 250 and 500 were not tested on a non-chaotic system. Cost: a versioned M7.1 re-freeze of
the selected and history baseline settings (phase 4), decided before the v2 freeze.
**Recommendation: approve**, with the history-horizon part conditional on a small
non-chaotic check inside phase 4. If not approved, `autotune` keeps the v1 criteria and warns as in
§3.10.

**E2. Replace the frozen v1 public API with a versioned v2 freeze (compatibility/product).**
Removes 30 top-level names, the public `SINDy(...).fit` path, `DiscreteSINDy`, `HistoryModel` and
`sindy.forecast` from the native API, with one release of warning wrappers, and makes the
behaviour changes listed in §6.2. Two of them cannot be aliased: `model.forecast(x0, steps)` now
continues observations instead of simulating from an initial state, and `coefficients`/`support`
become methods. Frozen protocols keep running at their pinned commits; v2 is gated on bitwise
identity with the approved exceptions. **Recommendation: approve.**

**E3. Authorization to implement** phases 0–3 (3b if needed, 4 if E1 is approved), with
independent review and re-review at the end of phases 2 and 3, local commits only, no push.

---

## 12. Risks

| Risk | Mitigation |
|---|---|
| The unified model breaks bitwise identity in subtle places (row order, sample weights, delay windows, pool order) | equivalence specs first (phase 0); identity gate in phases 2 and 3; delay rows reuse v1 `delay_windows`; pool order specified (§3.10) |
| The core lands above 5,000 SLOC | measured gate at the end of phase 3, with named reductions (phase 3b); no safeguard is a candidate |
| Negative-control anchors break again | hardened in phase 0 before any refactor |
| v1 users hit the two un-aliasable changes | transition `FutureWarning` on `forecast`; migration guide leads with both; release notes |
| `"auto"` inside nested components (e.g. `Ensemble(STLSQ(threshold="auto"))`) | allowed one level deep; validated at construction; a list of ensembles is refused |
| Per-trajectory tuning is slow for many trajectories | `max_fits` applies per trajectory; the report shows totals and seconds |
| Removing `sindy.forecast` loses the one-call context forecast | `fit(context).forecast(steps)` is one line; the migration guide shows it |
| Users relied on v1 tuning varying explicit components | §6.2 lists it; the same search is written with `"auto"` or lists |
