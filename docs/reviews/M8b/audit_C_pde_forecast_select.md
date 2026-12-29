> **Appendix to docs/reviews/M8b_API_NAMING_REVIEW.md.** Working inventory written by an independent read-only auditor (2026-12-28, baseline `rsi/continuous` 55b8ef168). Where the main review decides differently, the main review governs. Lead corrections are marked **[lead]**.

# M8b audit C: PDEs, forecasting, model selection

Auditor C. Baseline: rsi/continuous at HEAD 55b8ef168, read-only. Files: `src/sindy/{pde,weak,forecasting,select}.py`,
the routing in `src/sindy/model.py` (`fit`, `SINDy.fit(grid=)`, `field_info`), the result types in
`src/sindy/simulate.py` as far as forecasting returns them, and the docs, tutorials and examples
listed in the charter. Claims were checked against the code and short `sindy-dev` snippets (see
"Verified by running" at the end). Items I did not run are marked *(unverified)*.

Frozen-contract note: every public name below is in `docs/contracts/API_v1.json`. That includes the
weak-form helpers (`bump`, `axis_vector`, ...), all of `sindy.select.__all__` plus `tune_context`,
`sindy.pde.{as_field, fit_fields, ...}` and `sindy.forecasting.delay_windows`. Every "Rename",
"Merge", "Remove" or "Make private" here is therefore a **proposal for API v2**: the old name stays
as a deprecated alias for at least one minor version. Nothing in v1 is broken silently.
External users found: `sindy-bench` imports `sindy.select.evaluate`, `select.select`, `Split`/`Fold`,
`tune_context`, `sindy.select._unit_scores`/`_scales`, `sindy.forecasting.delay_windows` and
`sindy.pde.derivative_along`. `sindy.compat.pysindy` uses `pde.derivative_along`, `derivative_name`,
`Grid`, `PDELibrary` and `weak.WeakPDELibrary`. Anything made private still needs an import path
for those two consumers (`sindy.select._core`, `sindy.pde._ops` or similar).

---------------------------------------------------------------------------------------------------

## 0. Key decisions proposed (short)

1. **`HistoryModel` → `DiscreteSINDy(lags=L)`** (merge into the existing class). Alias: `TimeDelaySINDy`.
   Scientists call this a time-delay (delay-embedding) SINDy, or a NARX / nonlinear autoregressive
   model. In code it is already `DiscreteSINDy` on delay coordinates (`_DelaySINDy(DiscreteSINDy)`,
   forecasting.py:201-216). With `lags=1` it *is* `DiscreteSINDy` (docstring forecasting.py:233). If the
   team prefers a separate class, name it `DelaySINDy`, not `HistoryModel`.
2. **One forecast result type.** `Forecast` absorbs `BatchForecast`, `ContextForecast`,
   `BatchContextForecast` and `Latency`. Batch or single is visible from `states.ndim`. Optional fields
   `model`, `selection` and `timing` (a dict) cover the context path. That is five classes down to one.
3. **Drop the word "context" from the scientist-facing API.** `sindy.forecast(context, horizon)` is
   "fit on this recent data, then forecast N steps ahead". It is the same as
   `sindy.fit(x, dt).forecast(x[-1], steps=N)` plus timing and batch bookkeeping that serve the
   benchmark. Proposal: v2 removes `sindy.forecast` from the top level and moves it to
   `sindy.forecasting.fit_and_forecast` (or into sindy-bench), with `horizon` renamed to `steps`. The
   top-level name `sindy.forecast` collides conceptually with `model.forecast`, which has a different
   signature.
4. **`kind="state" | "discrete" | "history"` → `model="continuous" | "discrete" | "delay"`.** That matches
   `SINDy.kind == "continuous"` and `DiscreteSINDy.kind == "discrete"` (model.py:648, 907). Today the
   same model is "state" in one place and "continuous" in another.
5. **Slim the `tune` surface.** `sindy.fit(X, dt, tune=True)` stays. `objective=` folds into
   `tune="discovery" | "forecasting"`. About 20 pass-through options move into one advanced object,
   `sindy.select.TuneOptions(...)` (or `tune=dict(...)`), grouped as split, candidates and rule.
   `sindy.select` keeps only `tune`, `SelectionReport` and `select` (re-score a saved report). `Split`,
   `Fold`, `Segment`, `split`, `reach`, `purge_for`, `candidate_pool`, `evaluate`, `CRITERIA`,
   `TOLERANCE`, `MAX_ERROR` and `tune_context` become private.
6. **Overloaded words need one meaning each:**
   - `window`: a forecast input, a weak integration box, and DirectForecaster's training-sample count.
   - `reach`: a delay target offset and a differentiation stencil half-width.
   - `order`: accuracy order, number of lags in `LinearAR`, and derivative order.
   - `kind`, `method` and `horizon(s)`: several meanings each (§2).
7. **PDE trap:** `sindy.fit(u, dt=dt, grid=grid)` with the default library silently fits a *pointwise
   ODE* model (`Polynomial(2)` per grid point) and prints `(u)' =  0.000`. Verified, §4. With `grid=`
   and no library, the default should be `PDELibrary()`. Equations should print `u_t = ...`, not `(u)' = ...`.
8. **Weak-form internals go private.** That covers `bump`, `bump_integral` (dead in src),
   `trapezoid_weights` (duplicates `Grid.axis_weights`), `axis_vector`, `quadrature_degree`, `GROWTH`,
   `weak_rows`, `windows` and `window_sizes`. `WeakPDELibrary` keeps PySINDy's name. Its argument
   names are aligned with the weak-SINDy literature in §1.

---------------------------------------------------------------------------------------------------

## 1. Review table

Legend for the action column: K = keep, R = rename, M = merge, X = remove, P = make private (keep
an import path for bench/compat). Each R/M/X/P is a v2 proposal with a deprecation alias.

### 1.1 Modules

| Kind | Current name | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| module | `sindy.pde` | Grid metadata, spatial derivatives, strong PDE library, field-fit glue | "PDE tools" | `sindy.pde` | K | Clear and standard. The glue functions should leave it (P). |
| module | `sindy.weak` | `WeakPDELibrary` + quadrature/test-function numerics | "weak SINDy" | fold the class into `sindy.pde`; module private (`sindy._weak`) | M/P | One PDE namespace. The user never needs the module, only the class. The module was public only to expose numerics. |
| module | `sindy.forecasting` | delay models, direct forecaster, context forecast, result types | "forecasting" | `sindy.forecasting` (experimental and benchmark-protocol items only) | K (shrunk) | Its own docstring says it exists only so it doesn't shadow `sindy.forecast` (forecasting.py:18). If the delay model moves into `DiscreteSINDy`, almost nothing user-facing remains. |
| module | `sindy.select` | validation-based selection (tune, split, pool, criteria, rule) | "model selection / hyperparameter tuning / cross-validation" | `sindy.select` (3 public names) | K (shrunk) | The name is fine. Its 14-name `__all__` exposes the research harness. |

### 1.2 `sindy.pde`

| Kind | Current name | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| class | `Grid` (pde.py:42) | rectilinear coordinates per spatial axis, periodic flags, axis names | "spatial grid / mesh" | `Grid` | K | Short and standard. |
| arg | `Grid(*coords)` | 1-D coordinate arrays (also accepts one list of arrays, pde.py:54) | "x, y coordinates" | same | K | The list form is a second way to say the same thing (minor). |
| arg | `periodic=False` | bool or per-axis tuple | "periodic boundary" | same | K | |
| arg | `names=None` | axis names, default x, y, z / x0.. | "axis labels" | `axis_names` | R (low) | `names` next to `feature_names` is ambiguous. The model already uses `axis_names` in `PDELibrary.names(input_names, axis_names)`. |
| classmethod | `Grid.uniform(shape, spacing, periodic, origin, names)` | uniform grid | "uniform grid with N points, spacing dx" | same | K | `spacing` vs SINDy's `dt`: fine (a vector per axis). |
| property | `Grid.ndim`, `.shape`, `.spacing`, `.coords`, `.periodic`, `.names` | as named; `spacing` is None per non-uniform axis | same | same | K | NumPy-like. `spacing` returning None for non-uniform axes is documented. |
| method | `Grid.period(axis)` | n·h of a periodic axis | "domain length" | same | K | |
| method | `Grid.axis_index(axis)` | name/int → index validation | (internal) | `_axis_index` | P | Validation helper. No user task needs it. |
| method | `Grid.axis_weights(axis)`, `Grid.cell_weights()` | trapezoid (or h on periodic) quadrature weights | "integration weights" | `Grid.quadrature_weights()` (one method, optional `axis=`) | M | Two methods for one concept. `axis_weights` reimplements `weak.trapezoid_weights` (pde.py:125-135 vs weak.py:81-86). |
| method | `Grid.transpose(order)` | permute axes | "reorder axes" | `_transpose` | P (low) | No tutorial, guide or example uses it *(unverified for tests)*. |
| method | `Grid.params()` | dict for repr/serialization | (internal) | keep, document as the repo-wide config protocol | K | The same `params()` protocol exists on every component. |
| repr | `Grid(x: 64 pts [0, 6.18501] periodic)` | | | same | K | Readable. |
| function | `to_canonical(u, layout)` (pde.py:170; also top-level) | transpose an array named by letters "btxyzc" into (b, t, *space, c); adds c | "reorder my array to (time, space, channel)" | `sindy.pde.reorder(u, "xtc")`, or a `layout="xtc"` argument of `fit` | R + remove from top level | "Canonical" is internal jargon (plan §6.2). The letters are good. A `layout=` fit argument would remove a step from the PySINDy-migration workflow. |
| arg | `layout` letters b, t, c, x, y, z | | | same | K | Matches the einsum-style convention scientists know. |
| function | `as_field(x, grid, name)` | validate/convert one field | (internal) | `_as_field` | P | Validation helper. Leaked only because `weak` imports it. |
| function | `as_fields(x, grid, name)` | → (list of fields, multi flag) | (internal) | `_as_fields` | P | Returns an internal tuple shape. |
| function | `derivative_along(f, grid, axis, d=1, method, order=2, array_axis)` | d-th spatial derivative along one axis (FD or spectral) | "∂u/∂x on my grid" | `sindy.pde.derivative(f, grid, axis="x", d=1, method=..., accuracy=2)` | R | "along" is fine but verbose. **`order` here is accuracy and `d` is derivative order**, while `PDELibrary.derivative_order` is derivative order: two names for one concept, and one name (`order`) for two concepts in one module. See §2. |
| arg | `array_axis` | override array position | | `axis_position` or keep | K (low) | Only compat uses it (pysindy.py:1034). |
| function | `partial(f, grid, alpha, method, order)` | mixed derivative ∂^α by repeated `derivative_along` | "∂²u/∂x∂y" | merge into `derivative(f, grid, alpha=(1, 1))` | M | Shadows `functools.partial` (confusing in user code). Two functions for one concept. |
| constant | `AXIS_NAMES`, `METHODS` | defaults / allowed strings | | `_AXIS_NAMES`, `_METHODS` | P | Not in docs. |
| class | `PDELibrary` (pde.py:320) | strong-form library: f(u), ∂^α u, products | "PDE library (PySINDy)" | `PDELibrary` | K | PySINDy name, widely known. |
| arg | `function_library=None` (→ `Polynomial(3, include_bias=False)`) | pointwise library | "the nonlinear terms" | same | K | PySINDy name. Note the default degree 3 differs from SINDy's default `Polynomial(2)` (documented, but an inconsistency). |
| arg | `derivative_order=2` | max total derivative order |α| | "highest spatial derivative" | same | K | Clear. Use the same name in `derivative()` (see above). |
| arg | `multiindices=None` | explicit α set, e.g. `[(2, 0), (0, 2)]` | "only u_xx and u_yy" | `derivatives=` that also accepts strings `["xx", "yy"]` | R | Multi-index is math jargon. Scientists write u_xx. Strings are unambiguous given axis names. |
| arg | `include_bias=False`, `include_interaction=True` | constant column; f·∂u products | "constant term", "products like u u_x" | same | K | PySINDy names. |
| arg | `method="finite_difference" \| "spectral"` | spatial differentiation | "how spatial derivatives are computed" | `spatial_method` (or `differentiation=`) | R (low) | `method` also means ODE integrator in `SINDy.forecast(method="LSODA")` (model.py:720). |
| arg | `order=2` | FD **accuracy** order | "stencil accuracy" | `accuracy` | R | See §2. |
| method | `PDELibrary.derivatives(ndim)` | α list | (protocol) | `_derivatives` or keep | P (low) | Used only by `weak` and names. |
| method | `.terms(d, ndim)`, `.names(input_names, axis_names)` | canonical terms; display names | (library protocol) | same | K | Part of the library protocol (C2). The signature differs from ODE libraries' `terms(d)` / `names(input_names)`: the PDE variant needs the grid. Acceptable. |
| method | `.derivative_fields(u, grid)` | {α: ∂^α u} | (internal) | `_derivative_fields` | P | |
| method | `.transform_field(u, grid)` | Θ on one field | "evaluate the library on a field" | `transform(u, grid=)` | R (low) | Same concept as `Library.transform`. A `grid=` keyword would unify. Duck-typing (`hasattr(lib, "transform_field")`, pde.py:445) would become an explicit flag. |
| method | `.params()`, `.replace` | config protocol | | same | K | |
| function | `derivative_name(channel, alpha, axis_names)` | "u_xx" formatter | (internal) | `_derivative_name` | P | Only compat uses it. |
| function | `fit_fields`, `predict_fields`, `score_fields` (pde.py:448-571) | implementation of `SINDy.fit/predict_derivative/score` on fields; take `model` as first arg | (internal) | `_fit_fields`, ... | P | They are methods of SINDy written as functions. Public exposure invites misuse (`fit_fields(model, ..., mode=, weights=, ...)` has 11 required keywords). |
| property | `SINDy.field_info` (model.py:319) | dict `{form: "strong"\|"weak"\|"pointwise", weak: [per-trajectory info], n_rows}` | "how the PDE was fitted / weak-form details" | `model.pde_info` (or fold into `model.status`) | R (low) | "field" is our internal word for PDE data. Scientists say PDE. |
| field value | `field_info["form"] = "pointwise"` | non-PDE library applied at every grid point | | `"pointwise"` | K | But see the §4 default-library trap. |
| property | `SINDy.grid` | fitted Grid | | same | K | |
| arg | `SINDy.fit(..., grid=None)` | declares PDE field data | "this is a PDE on this grid" | same | K | Good and explicit. Discoverable through `sindy.fit(u, dt, grid=...)` because `**fit_kw` passes it on (verified). Neither `sindy.fit`'s docstring nor the README shows it *(README unverified)*. |
| display | `model.print()` → `(u)' = -0.500 u_x` | lhs for PDE models | "u_t = -0.5 u_x" | `u_t = ...` | R | Matches the PDE notation of docs/pde.md (u_t = Θ Ξ) and the term names (`u_x`). `(u)'` is ODE notation. |

### 1.3 `sindy.weak`

| Kind | Current name | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| class | `WeakPDELibrary` (weak.py:202) | weak-form library: same terms as `PDELibrary`, rows are ∫θφ_k | "weak SINDy / WSINDy library" | `WeakPDELibrary` | K | PySINDy name. Messenger & Bortz (WSINDy) and Reinbold/Gurevich use "weak form". Keep. |
| arg | `n_windows=100` | number K of test-function supports (integration boxes) per trajectory | "number of test functions / subdomains" | `n_test_functions` \| keep `n_windows` | R (open) | Literature: Messenger & Bortz call the rows test functions φ_k; Gurevich et al. say "integration domains"; PySINDy says `K` ("number of subdomains"). "window" collides with forecasting windows (§2). One test function per box, so `n_test_functions` counts rows exactly. |
| arg | `window=None` | points per box along (t, *space): int or tuple; default about n/10, at least 2p+1 | "subdomain size (in grid points)" | `window_size` \| `subdomain_size` | R | The singular noun holds sizes, which reads like "a window". It should say "size". Units are points (documented); PySINDy uses half-widths `H_xt` in coordinates. |
| arg | `p=4` | exponent of ψ(s) = (1 − s²)^p | "test-function exponent / smoothness" | `p` | K | Matches the math (docs/pde.md, Messenger's p) under the notation-code consistency principle. The docstring should say "polynomial test function (1 − s²)^p". |
| arg | `seed=0` | placement RNG | "random seed" | same | K | Consistent with `select.tune(seed=)`. |
| arg | `method`, `order` (as PDELibrary) | pointwise derivatives of semi-weak terms | | as PDELibrary (`spatial_method`, `accuracy`) | R | Same fix as PDELibrary. |
| property | `.strong` | the equivalent `PDELibrary` | "strong-form version" | `.strong_form` | R (low) | A bare adjective is unclear. |
| method | `.terms`, `.names`, `.params`, `.replace` | delegate to strong | | same | K | |
| method | `.window_sizes(shape)` | resolved box sizes | (inspection) | `_window_sizes` | P | Already reported in `field_info["weak"][i]["window_points"]`. |
| method | `.windows(shape)` | K index boxes | (inspection) | `_windows` | P | Same, reported in `field_info`. Two ways to get the same data. |
| method | `.weak_rows(u, t, grid)` | (Θ_w, y_w, info) for one trajectory | "weak linear system" | `_weak_system` (or a documented `weak_system`) | P | Library-protocol hook. Also used as a duck-type marker (`hasattr(lib, "weak_rows")`, pde.py:445, select.py:945). |
| info key | `info["window_points"]`, `"window_extent"`, `"windows"`, `"test_function"`, `"quadrature"`, `"quadrature_degrees"{n_vectors,min_K,n_capped,n_trapezoid}`, `"term_forms"` | weak diagnostics | | rename with the args (`subdomain_points`...); `quadrature_degrees` → `quadrature` (one dict) | R (low) | `n_vectors` and `n_capped` are internal numerics terms. Two keys (`quadrature` prose, `quadrature_degrees` numbers) describe one thing. |
| function | `bump(s, p, d)` | d-th derivative of (1 − s²)^p | (numerics) | `_test_function` | P | Not a user task. "bump" is informal. Literature says test function. |
| function | `bump_integral(p)` | ∫(1 − s²)^p | (numerics) | — | X | No caller in src or sindy-bench; **[lead]** used by one test (tests/sindy/test_m5b_weak.py:47), so it is unused by the package, not dead in the repository. |
| function | `trapezoid_weights(c)` | composite trapezoid weights | (numerics) | reuse a shared `_trapezoid` with `Grid.axis_weights` | P/M | Duplicate implementation. |
| function | `axis_vector(c, p, m)` | moment-corrected quadrature weights for ∫u ∂^mψ | (numerics) | `_quadrature_weights` | P | The name says nothing. "vector" of what? Docs (pde.md) cite it by name, so update them. |
| function | `quadrature_degree(c, p, m)` | (K used, K_max) | (numerics) | `_quadrature_degree` | P | Tests only. |
| constant | `GROWTH = 4.0` | noise-amplification cap | | `_MAX_WEIGHT_GROWTH` | P | Public by accident (no underscore). It also leaks into a warning text ("> 4x"). |

### 1.4 `sindy.forecasting`

| Kind | Current name | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| class | `HistoryModel(lags, library, optimizer)` (forecasting.py:228) | sparse discrete-time map y_{k+1} = Θ([y_k..y_{k−L+1}, u_k])Ξ; built on `DiscreteSINDy` | "time-delay SINDy", "delay-embedding model", "nonlinear autoregressive (NARX) SINDy" | **`DiscreteSINDy(lags=L)`**; alternatively a separate `DelaySINDy` / `TimeDelaySINDy` | M (or R) | "History" says nothing about the mathematics. Every literature term (delay coordinates, Takens embedding, HAVOK, NARX) uses "delay" or "lag". It is mechanically `DiscreteSINDy` with lagged inputs (forecasting.py:201-216), and `lags=1` *is* `DiscreteSINDy`. Merging removes one concept and one class with 10 delegating properties (forecasting.py:268-295). |
| arg | `lags` | L, number of past samples in the delay vector (L=1: no extra delays) | "number of delays / lags / embedding dimension" | `lags` | K | Statistics/time-series term. Keep, and use it everywhere (not `order`: see `LinearAR(order=)`, §2). |
| method | `HistoryModel.fit(y, dt, t, *, u, feature_names, control_names)` | | | `fit(x, dt, t, ...)` | R (arg) | First argument `y` here, `x` in `SINDy.fit`/`DiscreteSINDy.fit`. Same concept, two names. |
| default | feature names `y0, y1..` (forecasting.py:115) | | | `x0, x1..` (as SINDy) | R | Equations print `(y0)[k+1] = 1.990 y0[k] + -1.000 y0[k-1]` (verified). The same data gives `x0` names in SINDy. |
| property | `.coefficients`, `.support`, `.term_names`, `.status`, `.complexity`, `.n_features` | delegates to the inner DiscreteSINDy | | inherited from DiscreteSINDy | M | Free after the merge. (Property vs method `coefficients()`: follow whatever the core auditor decides for SINDy.) |
| method | `.equations(precision)`, `.summary()`, `__repr__` | | | inherited | M | |
| method | `.delay_names()` | `['y0[k]', 'y0[k-1]', ..., 'u0[k]']` | "names of the lagged inputs" | `_delay_names` (term_names already show them) | P | Redundant with `term_names`. |
| property | `.dt`, `.feature_names`, `.n_controls` | from `_DelayForecaster._meta` | | inherited | M | |
| method | `.predict_next(windows, u)` | one-step prediction from (L, D)/(M, L, D) windows | "one-step-ahead prediction" | `predict_next` | K | Consistent with `DiscreteSINDy.predict_next` (model.py:947). |
| method | `.forecast(window, steps, *, u, max_abs)` | recursive rollout from exactly the last L rows | "forecast N steps from the recent data" | `forecast(x_recent, steps, ...)` accepting **any T ≥ L rows** (uses the last L) | R (arg) + relax | Requiring exactly L rows (verified error with 3 rows for L=2) forces users to slice `y[-L:]`. Passing the observed series and letting the model take what it needs is simpler and also works for `lags=1`/DiscreteSINDy. |
| arg | `max_abs=1e10` | divergence bound | "blow-up threshold" | same | K | Consistent with model.forecast. |
| class | `_DelayForecaster`, `_DelaySINDy` | shared base classes | | merged into DiscreteSINDy | X | They exist to emulate DiscreteSINDy. |
| class | `DirectForecaster(horizons, lags, library, optimizer)` | EXPERIMENTAL: one sparse regression per horizon h, z_k → y_{k+h} | "direct multi-step forecasting" | `sindy.forecasting.DirectForecaster` (off top level), or `DirectMultiStepSINDy` | P from top level | Experimental features should not sit in `sindy.*` (`__init__.py` exports it). The literature term is "direct multi-step strategy" (Ben Taieb et al.). |
| arg/attr | `DirectForecaster.horizons` | fitted horizons in steps | "lead times" | `horizons` | K | But see the `horizon(s)` overload, §2. |
| property | `DirectForecaster.n_windows` | {h: number of training delay windows} | "training samples per horizon" | `n_samples` | R | Collides with `WeakPDELibrary.n_windows` (a different concept). |
| method | `DirectForecaster.forecast(window, steps=None)`, `.equations(horizon)`, `.coefficients` (dict) | | | same | K | `coefficients` returns a dict here and an array everywhere else. Acceptable for an experimental class. |
| function | `forecast(context, horizon, dt, t, *, u, u_future, kind, lags, tune, library, optimizer, differentiation, **fit_kw)` (forecasting.py:672) | per context: fit (or tune) a model on the context only, forecast `horizon` steps after it, time it | "fit on this window of data, then predict the next N steps" | `sindy.forecasting.fit_and_forecast(x, steps, ...)`; off top level | R + P from top level | (a) "context" is machine-learning vocabulary (in-context / foundation-model forecasting), not scientists'. (b) It duplicates `sindy.fit(...).forecast(...)`. (c) `sindy.forecast` vs `model.forecast`: same verb, different signatures (`horizon` vs `steps`). (d) The latency/batch semantics are benchmark-protocol (M7 adapter) machinery. |
| arg | `context` | (T, D) or batch | "data / recent observations" | `x` | R | Same as every other fit entry point. |
| arg | `horizon` | number of future steps | "steps ahead" | `steps` | R | `model.forecast(x0, steps=)` uses `steps`. |
| arg | `kind="state" \| "discrete" \| "history"` | which model to fit | "continuous / discrete / delay model" | `model="continuous" \| "discrete" \| "delay"` | R | "state" vs `SINDy.kind == "continuous"` (model.py:648). "history" goes away with HistoryModel. `kind` is overloaded (§2). |
| arg | `u_future` | known controls at the forecast times (horizon, n_u) | "future inputs" | `u_future` | K | Clear. |
| arg | `tune=False` | context-internal selection | | same as `sindy.fit(tune=)` | K | |
| arg | `**fit_kw` incl. `n_bootstrap` | passes to fit or to tune depending on kind/tune | | explicit `tune=TuneOptions(n_bootstrap=0)` | R | Today `n_bootstrap` is legal only for (tune, "state"): forecasting.py:629 has a three-way rule. An options object removes it. |
| constant | `KINDS`, `DEFAULT_LAGS = 4` | | | `_KINDS`, `_DEFAULT_LAGS` | P | Docs quote `DEFAULT_LAGS`. Document the value instead. |
| class | `ContextForecast(t, states, status, model, latency, kind, tuned, fallback, message, selection)` | result of one context forecast | "the forecast (and the fitted model)" | `Forecast` with optional `model`, `selection`, `timing` | M | Same core triple as `Forecast` (t, states, status) plus metadata. `kind` duplicates `type(model)`. `tuned` is `selection is not None and not selection.fallback`. `fallback`/`message` duplicate `selection.fallback`/`selection.warnings`. A `.forecast` property converts it back to `Forecast` (forecasting.py:506). That is a sign of one type too many. |
| class | `BatchContextForecast(members)` | tuple of ContextForecast with stacked properties | | `Forecast` with `states` (B, H, D), `model` → `models` tuple | M | Mirrors `BatchForecast`. A third batch wrapper. |
| class | `Latency(fit, tune, rollout)` + `.total`, `.as_dict()` | wall-clock seconds | "timing" | `Forecast.timing: dict` (`{"fit": s, "tune": s, "forecast": s, "total": s}`) | M/X | "Latency" is systems/benchmark vocabulary. A frozen dataclass adds no behaviour over a dict. |
| field | `ContextForecast.t` (absolute) vs `HistoryModel.forecast().t` (relative to the window end) | time origin differs between paths | | one convention, documented on `Forecast` | — | Users comparing the two paths get shifted time axes. |
| class | `ExperimentalWarning` | first-use warning | "experimental feature warning" | same, reachable as `sindy.ExperimentalWarning` *or* only in `sindy.forecasting` | K | A dedicated warning category lets users filter it. Not needed at top level. |
| function | `delay_windows(y, lags, reach=1)` | (Z, target, k) delay-embedding matrix of one trajectory | "time-delay embedding / Hankel-like matrix" | `sindy.forecasting.delay_embedding(x, lags, horizon=1)` or private | R/P | `reach` here is the target offset (a horizon). In `sindy.select.reach` it is a stencil half-width. Same word, different quantity. Bench imports it, so keep an import path. |
| result | `Forecast` (simulate.py:31) | (t, states, status) | "forecast" | `Forecast` (the single type) | K + extend | Lacks `.ok`, while `BatchForecast`, `ContextForecast` and `BatchContextForecast` have it (verified `hasattr(f, "ok") == False`). |
| result | `BatchForecast` (simulate.py:168) | M members on one grid | | merge into `Forecast` (`states.ndim == 3`; `len()`, indexing) | M | |
| result | `RolloutStatus(ok, message, t_last_valid, n_valid, nfev)` | per-member outcome | "did the simulation blow up, and when" | `ForecastStatus`, or flatten into `Forecast.ok / .message / .n_valid` | R (cross-scope) | "Rollout" is RL/ML vocabulary. Scientists say simulation/integration. Coordinate with the simulate auditor. |

### 1.5 `sindy.select` and `sindy.fit(tune=True)`

| Kind | Current name | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| arg | `sindy.fit(..., tune=False)` (model.py:1040) | route to `select.tune` | "automatically choose threshold/degree/differentiation" | `tune=False \| True \| "discovery" \| "forecasting" \| TuneOptions` | K (extend) | "Tune" is a well-understood ML/stat word for hyperparameter selection. Accepting the objective string folds two arguments into one. |
| arg | `objective=None` → "discovery" | which criterion family | "what I want the model for" | fold into `tune=` | M | `objective="forecasting"` without `tune=True` is an error today (verified), so the two arguments are not independent. |
| arg | `validation=None` | explicit validation data (array, list, or dict {x, dt\|t, u}) | "held-out validation trajectories" | `validation=` | K | Clear. The dict form is a second protocol. Allow `validation=(x_val, t_val)` or pass `t` via `TuneOptions` *(open)*. |
| arg | `budget=None` (→ 200) | max candidate training fits (configs × folds), **excludes** bootstrap refits | "how much compute" | `max_fits` (into TuneOptions) | R+M | The name suggests total cost, but the guide says it "does not bound the total cost" (selection.md §2). The name should say what it counts. |
| arg | `horizons=None` (→ 10, 25, 50 steps) | validation rollout horizons | "forecast horizon I care about" | `forecast_steps` (TuneOptions) | R+M | `horizon` and `horizons` mean three things (§2). |
| arg | `refit=True \| False \| "all"` | data for the final fit | "refit on all data" | `refit="train+validation" \| "all" \| False` (TuneOptions) | R | Mixed bool/str type. `True` is the less obvious of the two "all"-like options. |
| function | `select.tune(x, dt, t, *, …31 keyword args…)` (select.py:910) | full pipeline | "tune SINDy" | `select.tune(x, dt=, t=, objective=, validation=, options=TuneOptions(...))` | K (slim) | 34 parameters. Groups: split (5), candidates (7), scoring (6), rule (3), fit pass-through (5), bookkeeping (3), plus `lags`, which exists only to raise. |
| arg | `lags=None` | always raises `_LAGS_MSG` if given (select.py:936) | | — | X | A parameter whose only behaviour is an error. Unknown kwargs already raise. |
| args | `library`, `optimizer`, `differentiation`, `u`, `feature_names`, `control_names`, `time_unit` | base configuration / fit pass-through | | same | K | |
| arg | `valid_fraction=0.25` | fraction of samples (one trajectory) or trajectories (several) used for validation | "validation fraction" | `validation_fraction` | R | Abbreviation inconsistent with `validation=`. Also has a dual unit (samples vs trajectories). |
| arg | `test_fraction=0.0` | "sealed" tail never read | "hold out a test set" | `test_fraction` | K | Drop "sealed" from user-facing text (benchmark jargon). |
| arg | `scheme="block" \| "rolling"` | single-trajectory split layout | "holdout vs rolling-origin cross-validation" | `split="holdout" \| "rolling"` | R | "Rolling origin" is forecasting-literature standard. "Block" is the less informative of the two (it means chronological holdout). `split` is free once the function `split` goes private. |
| arg | `n_folds=3` | rolling origins | "number of CV folds" | same | K | |
| arg | `n_valid_blocks=1` | cut the validation range into k units | "number of validation blocks" | `n_validation_blocks` | R | Same abbreviation issue. |
| arg | `pool=None` | explicit candidate list of config dicts | "candidates to compare" | `candidates=` | R | "Pool" is our jargon. Scientists say candidate models/settings. |
| arg | `criterion=None` | override objective's criterion | "selection score" | same | K | |
| values | criterion `"derivative" \| "one_step" \| "rollout" \| "stability" \| "aic" \| "bic"` | | | `"derivative"`, `"one_step"`, `"forecast"` (alias of rollout), `"support_stability"`, `"aic"`, `"bic"` | R (2 values) | **"stability" misleads dynamicists**: it is bootstrap support reproducibility, not Lyapunov/linear stability of the model. "rollout" → "forecast" (the error of a multi-step forecast). |
| arg | `rule="auto" \| "1se" \| "tolerance" \| "min"` | eligibility rule | "one-standard-error rule" | same | K | `1se` is standard (glmnet `lambda.1se`). The error text should accept or suggest `"1se"` when given `"1-se"` (verified: plain rejection). |
| arg | `tolerance=TOLERANCE (0.05)` | relative tolerance | | same | K | |
| arg | `reference=None` (→ `SavitzkyGolay(4, 4, 3)`) | fixed differentiation for validation derivatives | "derivative estimate used for scoring" | `validation_differentiation` \| `reference_differentiation` | R | A bare `reference` could mean reference *model* or reference *data*. |
| args | `n_thresholds=10`, `thresholds`, `alphas`, `degrees` | candidate axes | "threshold grid", "ridge strengths", "polynomial degrees" | same (in TuneOptions) | K | Natural words. Today, if passed to `sindy.fit` without `tune=True`, the error is "SINDy.fit() got an unexpected keyword argument 'degrees'" (verified, §3). |
| arg | `differentiations=None` | differentiation candidates | "differentiation methods to try" | same (TuneOptions) | K (low) | Clumsy plural, but parallel with `degrees`/`alphas`. |
| arg | `n_origins=20` | forecast start points per validation unit | "number of forecast start points" | `n_forecast_starts` \| keep | R (low) | "Origin" is forecasting jargon but standard there. |
| arg | `n_bootstrap=8` | stability refits per candidate | "bootstrap resamples" | same (TuneOptions) | K | |
| arg | `seed=0` | bootstrap seed | | same | K | |
| arg | `**unsupported` | catches `mode`/`weights`/`grid`/others to raise | | normal TypeError + targeted message | K (internal) | A variable named `unsupported` that silently accepts `mode="shared"`. |
| function | `split(lengths, *, ...)` | build a `Split` from lengths | (harness) | `_split` | P | Research harness. Bench builds its own Split. |
| class | `Split(kind, folds, purge, lengths, test, n_train_trajectories)`, `.n_units`, `.describe()`, `.as_dict()` | index ranges | | `_Split` | P | Users see it only as `report.split` (a dict). `Split.kind` is yet another `kind`. |
| class | `Fold(train, valid, gap)` | one arrangement | | `_Fold` | P | |
| class | `Segment(traj, start, stop)`, `.n` | sample range | | `_Segment` | P | `.n` is a cryptic property name. |
| function | `reach(differentiation, h_min)` | samples a differentiation reads on either side | "stencil half-width" | `_stencil_reach` | P | Collides with `delay_windows(reach=)`. |
| function | `purge_for(pool, h_min)` | purge from a pool | | — | X | No caller in src or sindy-bench; **[lead]** one test calls it (tests/sindy/test_m6b_selection.py:131). `tune` computes the purge inline and differently: it includes `reach(reference)`, and `purge_for` does not (select.py:982 vs 246-254). Dead and inconsistent. |
| function | `candidate_pool(data, train_segments, *, ...)` | build candidates | | `_candidate_pool` | P | Takes the private `_Data` type as its first argument, so it cannot be called meaningfully from outside. |
| function | `evaluate(pool, data, sp, ...)` | fit + score all candidates | | `_evaluate` | P (bench path) | Same `_Data` problem. Bench uses it. |
| function | `select(results, criterion, rule, tolerance)` | apply a rule to a report/table | "re-select with a different rule" | `SelectionReport.choose(criterion, rule, tolerance)` (+ keep `select.select` alias) | M | Method on the report is more discoverable. Reuse across equal pools is the documented use. |
| function | `tune_context(context, *, kind, dt, u, lags, library, optimizer, differentiation, fit_kw, horizons)` | selection inside one context for `sindy.forecast(tune=True)` | | `_tune_context`; delay/discrete tuning folded into `tune(model="discrete", lags=None)` | P/M | Its `fit_kw` dict argument is a second kwargs protocol. Two tuning engines (`evaluate` vs `_tune_map`) exist only because maps are not SINDy (§5). |
| constants | `CRITERIA`, `TOLERANCE`, `MAX_ERROR`; private `ABS_TOL`, `MIN_TRAIN`, `MIN_VALID`, `IC_RHO_MAX`, `DEFAULT_HORIZONS`, `DEFAULT_BUDGET`, `UNKNOWN_REACH`, `DEFAULT_REFERENCE`, `OBJECTIVES` | | | all `_`-prefixed; values in docs | P | `CRITERIA` maps each name to itself plus a sense flag. `MAX_ERROR` is recorded in `settings`. Several "private" constants lack underscores (they are not in `__all__`, but `from sindy.select import MIN_TRAIN` works). |
| class | `SelectionReport` | result record on `model.selection` | "tuning report" | `SelectionReport` (or `TuningReport`, to match `tune`) | K | Fine. Fields below. |
| field | `.objective`, `.criterion`, `.rule` | | | same | K | |
| field | `.pool` | candidate configs | | `.candidates` | R | Matches the `candidates=` argument. |
| field | `.table` | one dict per candidate with all scores | "scores table" | `.scores` | R (low) | "table" says the format, not the content. Offer `.to_pandas()` only if pandas is optional (C9 policy) *(open)*. |
| field | `.chosen`, `.chosen_config` | index; config dict | | `.chosen_index`, `.chosen` (config) | R (low) | An int called `chosen` next to a dict called `chosen_config` is a common confusion. |
| field | `.selection` (dict: best_index, bound, se, tolerance, n_eligible, n_units, pool_info) | details of the rule | | `.decision` | R | `model.selection.selection["bound"]` (used in tutorial 04) stutters. |
| field | `.split` (dict), `.settings`, `.refit`, `.fallback`, `.failures`, `.warnings`, `.n_fits`, `.wall_time`, `.coefficients` | | | same; `wall_time` → `seconds` (low) | K | |
| row key | `"sparsity"` | the optimizer's threshold / lam / alpha | "threshold" | `"sparsity_parameter"` \| `"threshold"` | R | "Sparsity" usually means the fraction of zeros. Here it is a regularization value. |
| row keys | `"n_terms"`, `"pareto"`, `"jaccard"`, `"ic_applicable"`, `"ic_rho1"`, `"aicc"`, `"*_units"`, `"rollout_by_horizon"`, `"rollout_failures"`, `"rollout_members"`, `"solver_state"` | | | rollout_* → forecast_*; `*_units` → `*_per_block` | R (low) | "Units" (validation units) is internal vocabulary. |
| method | `.summary_lines()` | list of lines | | `.summary()` → str (as `model.summary()`) | R | Consistent with every model's `summary()`. |
| method | `.as_dict()` | JSON-ready | | same | K | Same name across the package (`RolloutStatus.as_dict`, `Latency.as_dict`). |
| summary text | `chosen #49: finite_difference[o=4], polynomial(2), stlsq(threshold=0.3594, alpha=0.05)` | `_short` (select.py:516) | | `FiniteDifference(order=4), Polynomial(2), STLSQ(threshold=0.359)` | R | Lowercase params `type` strings with `[o=4]`/`(w=7)` codes are a third spelling of class names. Use the class reprs. |
| summary text | `block split, 1 fold(s), 1 validation unit(s), ..., purge 17` | `Split.describe` | | `chronological holdout: 283 train / 17 gap / 100 validation samples` | R | "purge" (finance-CV jargon, López de Prado) → "gap". The guide already says "gap" in places. |

---------------------------------------------------------------------------------------------------

## 2. Redundant APIs, unnecessary abstractions, inconsistent conventions

### 2.1 Redundant (two ways to do the same thing)

| What | Where | Proposal |
|---|---|---|
| `HistoryModel(lags=1)` ≡ `DiscreteSINDy` | forecasting.py:233 docstring; `_DelaySINDy(DiscreteSINDy)` :201 | One class: `DiscreteSINDy(lags=L)`. |
| `sindy.forecast(context, horizon=N, dt=dt)` ≡ `sindy.fit(context, dt=dt).forecast(context[-1], steps=N)` (plus absolute times and timing) | forecasting.py:672-717 vs 646-657 | One scientist path (`fit` then `forecast`). The context helper goes off the top level. |
| Five forecast result types | simulate.py:31,168; forecasting.py:473,488,511 | One `Forecast`. |
| `ContextForecast.tuned`/`.fallback`/`.message` vs `selection.fallback`/`.warnings` | forecasting.py:496-499 | Keep only `selection`. |
| `ContextForecast.kind` vs `type(model)` / `model.kind` | forecasting.py:495 | Drop. |
| `ContextForecast.forecast` property (rebuilds a `Forecast`) | forecasting.py:506 | Disappears with the merge. |
| `pde.partial` vs `pde.derivative_along` | pde.py:299 vs 248 | One `derivative(f, grid, axis=…, d=…)` that also accepts `alpha=`. |
| `Grid.axis_weights` vs `weak.trapezoid_weights` (same trapezoid) | pde.py:125; weak.py:81 | Shared private helper. |
| `WeakPDELibrary.windows()/window_sizes()` vs `field_info["weak"][i]["windows"/"window_points"]` | weak.py:250-276, 380 | Keep the info dict, make the methods private. |
| `info["quadrature"]` (prose) vs `info["quadrature_degrees"]` (numbers) | weak.py:386-389 | One `quadrature` dict. |
| `select.select(report, ...)` vs report method | select.py:812 | `SelectionReport.choose(...)`. |
| `purge_for(pool)` vs the inline purge in `tune` | select.py:246 vs 974-983 | Remove `purge_for`. They disagree (the reference reach is missing in `purge_for`). |
| `tune` (state, via `evaluate`) vs `_tune_map` (maps): two complete scoring engines, each with its own rollout error, horizon clipping, pool thinning and fallback rules | select.py:724-796 + 910-1096 vs 1174-1311 | One engine that scores any model through its own `forecast()` (§5). |
| Budget thinning written twice | select.py:405-412 vs 1251-1255 | One helper. |
| `validation=` as array/list **or** dict {x, dt\|t, u} | select.py:885-907 | Two input protocols. Accept a `(x, t)` tuple, or just let `t`/`dt` default to the training sampling. |
| `**fit_kw` on `sindy.fit` carries both SINDy.fit options and ~20 tune options | model.py:1040-1060 | Tune options in one object. Errors become clear (§3). |
| `field_info` (PDE) vs `status` (FitStatus) vs `summary()` for fit diagnostics | model.py:319 | One diagnostics home (cross-scope; coordinate with the core auditor). |

### 2.2 Unnecessary abstractions / invented terms

- **"Paths" taxonomy** (docs/guide/forecasting.md: "state path", "history path", "context path",
  "direct"). Scientists choose a *model type* (continuous-time ODE, discrete-time map, time-delay
  map), not a path. The guide should be organized by model type. "Context" should appear only in the
  benchmark protocol.
- **`Latency`** dataclass: a dict suffices (§1.4).
- **`Segment`/`Fold`/`Split`** with `as_dict` each: users see them only as dicts in `report.split`.
  Plain tuples or dicts internally.
- **"Sealed" test tail** (select.py docstrings and messages, selection.md §1): benchmark-governance
  vocabulary. Scientists say "test set".
- **"Frozen defaults" / "frozen-default fallback"** (forecasting.py:690; select.py:1018, 1220):
  governance vocabulary (frozen settings in a preregistration). Users read "frozen" as
  "immutable". Say "default settings".
- **"Purge"** (select.py throughout; summary text): finance cross-validation jargon. Say "gap".
- **"Validation unit"**: say "validation block or trajectory".
- **"Kind"** used as the model selector (§2.3).

### 2.3 Inconsistent conventions (same concept, different names; same name, different concepts)

| Word | Meanings found | file:line | Proposal |
|---|---|---|---|
| `window` | (a) last L observations passed to `HistoryModel.forecast(window, ...)`; (b) weak integration box size `WeakPDELibrary(window=)`; (c) count of weak boxes `n_windows`; (d) number of delay *training samples* `DirectForecaster.n_windows`; (e) `SmoothedFiniteDifference(window_length=)` | forecasting.py:311, 410; weak.py:205-206; select.py:371 | (a) → `x_recent` (any length ≥ L); (b) → `window_size`/`subdomain_size`; (c) → `n_test_functions`; (d) → `n_samples`; (e) keep (SciPy name). |
| `reach` | (a) target offset in `delay_windows(reach=)`; (b) stencil half-width in `select.reach()` | forecasting.py:46; select.py:203 | (a) → `horizon` (or `lead`); (b) private `_stencil_reach`. |
| `order` | (a) accuracy order in `derivative_along`, `PDELibrary`, `WeakPDELibrary`, `FiniteDifference`; (b) number of lags in `baselines.LinearAR(order=)`; (c) `derivative_order` = derivative order; (d) `d` = derivative order in `derivative_along` | pde.py:248, 338; baselines.py:44; weak.py:223 | v2: `accuracy=` for stencil accuracy and `d=` / `derivative_order=` for derivative order in native APIs. `LinearAR(lags=)`. compat keeps PySINDy's `order`/`d`. |
| `kind` | forecast model selector ("state"/"discrete"/"history"); `SINDy.kind` ("continuous"/"discrete"); `Split.kind` ("trajectories"/"block"/"rolling"/"explicit"); pool-entry `"kind"`; `ContextForecast.kind` | forecasting.py:37; model.py:648, 907; select.py:97, 1197 | `model=` for the selector, with values equal to `SINDy.kind`. Split → `split["scheme"]`. |
| `method` | spatial differentiation ("finite_difference"/"spectral"); ODE integrator ("LSODA"/"rk4") | pde.py:337; model.py:720 | `spatial_method=` (or `differentiation=`) in the PDE libraries. |
| `horizon` / `horizons` | number of forecast steps (`sindy.forecast(horizon=)`); validation rollout lengths (`tune(horizons=)`); fitted lead times (`DirectForecaster(horizons=)`); vs `steps` in `model.forecast` | forecasting.py:672; select.py:911; forecasting.py:357; model.py:720 | `steps` for "how far to forecast" everywhere. `forecast_steps` for the validation lengths. Keep `horizons` only for the direct forecaster. |
| state variable arg | `x` (SINDy.fit, tune), `y` (HistoryModel.fit, DirectForecaster.fit, delay_windows), `context` (forecast), `u` (PDE fields; but `u` is also controls!) | forecasting.py:245; pde.py:414 | `x` for data everywhere (PDE docs may still write u in math). Note: in `SINDy.fit(x, ..., u=...)` with `grid=`, the field is `x` and `u` means controls, while `PDELibrary.transform_field(u, ...)` calls the field `u`. Since PDE fields refuse controls, keep `u` for controls only and call the field `x` in code. |
| default names | `x0..` (SINDy), `y0..` (HistoryModel), `u` (PDE) | forecasting.py:115; pde.py:459 | `x0..` for ODE/delay. `u` for PDE fields is defensible (u_t notation). |
| validation spelling | `validation=`, `valid_fraction`, `n_valid_blocks`, `Fold.valid` | select.py:910-917 | `validation_*`. |
| `coefficients` | array (P, D) everywhere, dict {h: Ξ_h} on DirectForecaster | forecasting.py:401 | Acceptable for an experimental class. Document it. |
| `.ok` | on BatchForecast, ContextForecast, BatchContextForecast, but **not** on Forecast | simulate.py:31 | Add `.ok` (the merged type has it). |
| `summary()` vs `summary_lines()` | models vs SelectionReport | select.py:484 | `summary()`. |
| lhs display | `(u)' =` for PDEs, `(y0)[k+1] =` for delay maps | model print; forecasting.py:325 | `u_t =` for PDE; `x0[k+1] =` (no parentheses) for maps. |
| time origin | `ContextForecast.t` absolute; `HistoryModel.forecast().t` relative to the window end; `model.forecast` relative to x0 | forecasting.py:664 vs 181 | One rule. Proposal: relative to the last observation unless the caller passes `t`. |
| internal IDs in user text | FEATURE_MATRIX IDs, plan §, review IDs, milestone names in error messages and `info` | §3 | Remove from runtime strings and keep them in docs. |

---------------------------------------------------------------------------------------------------

## 3. Error and warning messages

Quoted from the code. The proposed rewrites keep the information but drop internal jargon and IDs.

| # | file:line | Current | Problem | Proposed |
|---|---|---|---|---|
| 1 | model.py:1058 | `['objective'] only apply with tune=True` (verified) | Python list repr; grammar; no fix offered | `objective='forecasting' only applies when tuning: pass tune=True (or tune='forecasting')` |
| 2 | (TypeError from SINDy.fit via sindy.fit) | `SINDy.fit() got an unexpected keyword argument 'degrees'` (verified for `sindy.fit(x, dt, degrees=(1,2))`) | Names the wrong function. Doesn't say it is a tuning option. | `degrees= is a tuning option; pass tune=True` (check the tune option names in `sindy.fit` before forwarding) |
| 3 | select.py:931 | `tune=True does not support ['mode'] (supported: u, feature_names, control_names, time_unit and the selection options of sindy.select.tune)` | List repr; long | `tune=True cannot be combined with mode='independent'; tuning fits one shared model` |
| 4 | select.py:929 | `tune=True is not implemented for PDE fields (grid=); select PDE settings explicitly (FEATURE_MATRIX PR-15)` | Internal ID | `tune=True is not available for PDE data (grid=); choose the library and threshold explicitly` |
| 5 | select.py:946 | `tune=True is not implemented for PDE / weak libraries` | Duplicates #4 | Same text as #4 |
| 6 | select.py:1018 | `frozen-default fallback: too few samples for a reliable split (need >= {min_tr} training and >= {min_va} validation samples per unit); fitted the base configuration on all non-test data without selection` | "frozen-default", "unit", "base configuration" | `not enough data to tune (need >= N training and >= M validation samples); fitted the default settings on all data instead` |
| 7 | select.py:1220 | `frozen-default fallback: context of {n} samples too short ...` | Same | Same as #6, with "the data (n samples)" |
| 8 | select.py:217, 231 | `{X} declares no reach: assuming 10 samples for the purge` | "reach", "purge" | `cannot tell how many neighbouring samples {X} uses; assuming 10 when separating training and validation data (set a 'reach' attribute to silence this)` |
| 9 | select.py:844 | `the one-standard-error rule needs >= 2 independent validation units; use rule='tolerance'` | "units" | `rule='1se' needs at least 2 validation trajectories or blocks (n_validation_blocks=); use rule='tolerance'` |
| 10 | select.py:853 | `rule must be 'auto', '1se', 'tolerance' or 'min', got '1-se'` | Fine; could suggest | Add `; did you mean '1se'?` when the normalized string matches |
| 11 | select.py:444 | `no sparsity axis for {X}; pass pool= explicitly (STLSQ, SR3 and Lasso are supported)` | "sparsity axis", "pool" | `cannot build a threshold grid for {X} (supported: STLSQ, SR3, Lasso); pass candidates= explicitly` |
| 12 | select.py:227 | `SavitzkyGolay reach in samples needs the smallest sample step` | Internal | Unreachable from tune (h_min is always passed) *(unverified)*. Make it an assertion. |
| 13 | select.py:339-343 `_LAGS_MSG` | `history-length selection is for delay models (sindy.HistoryModel), not for the state-space SINDy ... or sindy.select.tune_context(context, kind='history', lags=None, ...)` | Points users at a private-to-be hook. The argument only exists to raise this. | Remove the `lags` parameter. Generic unknown-kwarg error. After the merge, `DiscreteSINDy(lags=None)` tuning is the supported path. |
| 14 | select.py:957 | `validation= was given, so scheme='rolling' would be ignored: ...` | Good content, long | Keep, shortened: `scheme='rolling' has no effect with validation= (all of x trains; each validation trajectory is scored)` |
| 15 | forecasting.py:563 | `tune=True needs context-internal validation-based selection (sindy.select, selection stream B of M6), which is not available; ...` | Milestone jargon. **Dead path** (`tune_context` exists). | Remove `_tune`'s hook indirection; call the function directly. |
| 16 | forecasting.py:343 | `{what} is experimental (plan §7.1): its interface and behaviour may change, and it has not been validated against recursive rollout at equal budgets yet.` | Plan reference; "rollout", "budgets" | `{what} is experimental: its interface may change, and its accuracy relative to iterating a one-step model has not been established.` |
| 17 | forecasting.py:629 | `n_bootstrap applies to context tuning of kind="state" only (tune=True; the stability refits of sindy.select.tune); kind="discrete"/"history" tuning runs no stability refits and tune=False runs no selection` | Three-way rule in prose | Disappears with `TuneOptions`. Otherwise `n_bootstrap is only used when tuning a continuous-time model (tune=True, model='continuous')`. |
| 18 | forecasting.py:157 | `window must hold the last 2 observation(s) in time order: shape (2, 1) or (M, 2, 1), got (3, 1)` | Clear, but the restriction is avoidable | Accept ≥ L rows (use the last L). Keep the error for < L: `need at least L=2 recent samples, got 1`. |
| 19 | forecasting.py:587 | `a context forecast counts its horizon in steps and needs a regular grid, but t is irregular; fit with sindy.fit(context, t=t) and call model.forecast(x0, t=target_times) instead` | "context" | Replace "context forecast" with "forecasting N steps ahead". |
| 20 | pde.py:64 | `grid axis {k}: coordinates must be 1-D (rectilinear grids only; curvilinear grids are not supported, PDE-06)` | Internal ID | Drop `, PDE-06`. |
| 21 | pde.py:217 | `{name}: contains non-finite values; missing data and partial fields are not supported (FEATURE_MATRIX DAT-08)` | Internal ID | Drop `(FEATURE_MATRIX DAT-08)`. |
| 22 | pde.py:454, 456 via `_validate.unsupported` | `controls with PDE field data is not supported (FEATURE_MATRIX PDE/CTL).` | Internal ID, grammar ("is") | `controls (u=) cannot be used with PDE data (grid=)` (applies package-wide to `unsupported()`: cross-scope) |
| 23 | model.py forecast for PDE (verified) | `forecast is not supported for PDE models (method-of-lines integration of a fitted PDE is not implemented; FEATURE_MATRIX PDE-07 note, docs/pde.md). Use predict_derivative(field) ...` | ID | Drop the ID. Keep the rest (good guidance). |
| 24 | pde.py:203 | `{name} has shape {s}: missing the channel axis; pass {name}[..., None] for one channel (fields are (T, x, D) ...; reorder other layouts with sindy.to_canonical (e.g. ... to_canonical(u, 'xtc')))` | Good. Mentions the to-be-renamed function. Better: accept a missing channel axis for single-channel fields, as ODE paths accept 1-D x. | Accept `(T, *space)` as one channel (the error then disappears). Contract C1 says the channel axis is required for PDE, so this is a v2 contract proposal. |
| 25 | weak.py:376 | `{n} of {N} weak quadrature vectors fell back to plain trapezoid (moment correction would amplify the weights > 4x); consider a smaller p or larger windows` | Numerics jargon ("quadrature vectors", "moment correction") | `weak form: {n} of {N} integrals use plain trapezoid weights because the windows are too short for p={p}; accuracy may drop. Use a smaller p or larger window_size.` |
| 26 | weak.py:337 | `p=3 is below the derivative order 4 moved onto the test function; boundary terms would not vanish (use p >= 4)` | Acceptable | Keep. Optionally `p (test-function exponent) must be >= 4, the highest derivative order in the library`. |
| 27 | weak.py:264 | `window size {wk} along axis {k} must be between 2p+1 = {lo} and the {n} available points (...)` | "axis k" is an index; the Grid has names | Use `axis 't'`/`'x'` (names known from the grid). |
| 28 | pde.py:466 | `x_dot cannot be combined with a weak-form library: the weak target -∫u ∂_t φ is formed from the field itself` | Fine | Keep. |
| 29 | forecasting.py:433 | `steps=40 exceeds the largest fitted horizon 32; use HistoryModel for recursive rollout` | Will name the old class | `...; use DiscreteSINDy(lags=L) to iterate a one-step model` |

---------------------------------------------------------------------------------------------------

## 4. Simplification opportunities (before → after)

### 4.1 PDE: the simplest call should fit a PDE

Verified today: with the default library, `grid=` gives a pointwise ODE fit with zero terms.

```python
# before (works, but only with an explicit PDE library; the default silently does the wrong thing)
lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=2)
model = sindy.SINDy(lib, sindy.STLSQ(threshold=0.05, alpha=1e-5)).fit(u[..., None], dt=dt, grid=sindy.Grid(x, periodic=True))
model.print()                        # (u)' = -0.500 u_x + 0.100 u_xx
sindy.fit(u[..., None], dt=dt, grid=grid).print()   # (u)' =  0.000   <- pointwise Polynomial(2)

# after
model = sindy.fit(u, t, grid=sindy.Grid(x, periodic=True))     # default PDELibrary(); (T, X) = one channel
model.equations()                    # ['u_t = -0.500 u_x + 0.100 u_xx']
model = sindy.fit(u, t, grid=grid, library=sindy.WeakPDELibrary())   # weak form: one argument
```

PySINDy layout:

```python
# before
model = sindy.SINDy(lib, opt).fit(sindy.to_canonical(u_xt, "xt"), dt=dt, grid=grid)
# after
model = sindy.fit(u_xt, t, grid=grid, layout="xt")
```

### 4.2 Time-delay (partially observed) models

```python
# before
hist = sindy.HistoryModel(lags=2)
hist.fit(y, dt=dt, feature_names=["x"])
pred = hist.forecast(y[-2:], steps=200)
c = dict(zip(hist.term_names, hist.coefficients[:, 0]))      # 'x[k]', 'x[k-1]'

# after (one class, consistent argument names; any recent history >= L rows)
model = sindy.DiscreteSINDy(lags=2).fit(x_obs, dt=dt, feature_names=["x"])
model.equations()                    # ['x[k+1] = 1.990 x[k] - 1.000 x[k-1]']
pred = model.forecast(x_obs, steps=200)                        # uses the last 2 samples
```

### 4.3 Forecasting after fitting on recent data ("context")

```python
# before
pred = sindy.forecast(context, horizon=64, dt=dt)               # ContextForecast
pred.states; pred.model; pred.latency.total; pred.status.ok
batch = sindy.forecast(contexts, horizon=64, dt=dt)             # BatchContextForecast

# after (scientist path: the same two verbs as everywhere)
model = sindy.fit(x_recent, dt=dt)
pred = model.forecast(x_recent[-1], steps=64)                   # Forecast; pred.ok
# benchmark / many independent windows (advanced, off top level):
from sindy.forecasting import fit_and_forecast
preds = fit_and_forecast(contexts, steps=64, dt=dt, model="continuous")   # Forecast, states (B, 64, D),
preds.models; preds.timing                                     # timing = {"fit": ..., "forecast": ...}
```

### 4.4 Tuning

```python
# before
model = sindy.fit(X, dt=dt, objective="forecasting", tune=True, horizons=(100,), budget=100,
                  degrees=(2, 3), n_bootstrap=0, valid_fraction=0.3, n_valid_blocks=3)
model.selection.selection["bound"]; model.selection.chosen_config; model.selection.summary_lines()

# after
model = sindy.fit(X, dt=dt, tune="forecasting")                # common case: one argument
opts = sindy.select.TuneOptions(forecast_steps=(100,), max_fits=100, degrees=(2, 3),
                                n_bootstrap=0, validation_fraction=0.3, n_validation_blocks=3)
model = sindy.fit(X, dt=dt, tune="forecasting", tune_options=opts)   # or tune=opts with opts.objective
rep = model.selection
rep.decision["bound"]; rep.chosen; print(rep.summary())
rep.choose(criterion="derivative")                             # re-select on the same candidates
```

### 4.5 Tuning a delay model

```python
# before (only via the context path or a hook that is not in __all__)
pred = sindy.forecast(context, horizon=64, dt=dt, kind="history", tune=True)   # lags=None tunes L
L = pred.selection.settings["lags_chosen"]
# after
model = sindy.fit(x, dt=dt, model="discrete", lags=None, tune="forecasting")   # L chosen from 1, 2, 4, 8
model.lags
```

(Open: whether `sindy.fit` should take `model=`/`lags=` at all, or tuning a delay model should be
`sindy.select.tune(sindy.DiscreteSINDy(lags=None), x, dt)`. The second keeps `sindy.fit`
continuous-only, which is simpler.)

### 4.6 Spatial derivatives

```python
# before
ux = sindy.pde.derivative_along(u, grid, "x", d=1, method="finite_difference", order=4)
uxy = sindy.pde.partial(u, grid, (1, 1))
# after
ux = sindy.pde.derivative(u, grid, "x", accuracy=4)
uxy = sindy.pde.derivative(u, grid, alpha=(1, 1))
```

### 4.7 Docs and tutorials

- Tutorials 02/03/10 and the forecasting guide teach HistoryModel/DirectForecaster/context as
  equal "paths". Proposed order: (1) `sindy.fit(...).forecast(...)`, (2) `DiscreteSINDy(lags=L)`
  for partial observations, (3) the advanced and experimental helpers at the end.
- Tutorial 03 prints `one.latency.as_dict()` and asserts `lat.fit > 0 and lat.tune == 0`. Those are
  benchmark concerns that a first-time user does not need. Move them to a bench test.
- Tutorial 04 uses `rep.selection['bound']` and `r['sparsity']` (both renamed above) and a printed
  `differentiation {cfg['differentiation']}` that shows a raw params dict. `rep.summary()` covers it.
- Tutorial 08 and examples/pde_burgers.py print `"(u)' ="` by hand. They should rely on the
  package's `u_t =` display. Both build `SINDy(lib, opt).fit(...)`. `sindy.fit(u, dt=dt, grid=grid,
  library=lib, optimizer=opt)` is the documented one-call form elsewhere and should be shown here.
- docs/pde.md cites `sindy.weak.axis_vector` and `GROWTH` in user-facing text. Move those to a
  numerics appendix once they are private.
- docs/guide/selection.md (244 lines) mixes the user guide with the protocol record (pilot
  measurements, review IDs). Split it into a short user page and a methods appendix.

---------------------------------------------------------------------------------------------------

## 5. SLOC impact

Current logical SLOC (non-blank, non-comment, excluding docstrings; measured with `ast`):
`pde.py` 442, `weak.py` 276, `forecasting.py` 505, `select.py` 1060. Total **2,283**, about a third
of the package's src (physical `src/sindy/*.py` without compat is 7,055 lines). `select.py` alone
is the largest single lever.

| Proposal | Module | Est. lines removed | Notes |
|---|---|---|---|
| Merge HistoryModel into `DiscreteSINDy(lags=)`; drop `_DelayForecaster` wrappers, `_DelaySINDy`, `_fit_delay_map`, 10 delegating properties, separate summary/repr | forecasting.py (→ model.py +~40) | −150 net ≈ −110 | DiscreteSINDy gains a lag-embedding step in fit/forecast/predict_next. |
| Collapse `ContextForecast`, `BatchContextForecast`, `Latency` into `Forecast` (+ `BatchForecast` merge in simulate.py) | forecasting.py, simulate.py | −80 | |
| Move `forecast()` context helper (+ `_one_context`, `_context_step`, `_absolute_message` regex, `_tune` hook) out of the package (to sindy-bench) or shrink it to a ~25-line loop over `fit`+`forecast` | forecasting.py | −150 (move) / −100 (shrink) | The absolute-time message rewriting (forecasting.py:593-605) is a regex over another function's message, which is fragile. |
| Move `DirectForecaster` to `sindy.experimental` or sindy-bench | forecasting.py | −120 from core | Experimental (PR-11). Its status is an open M6 question. |
| One tuning engine: score every candidate through `model.forecast()` / `predict_derivative()` regardless of model type; delete `_tune_map`, `_map_model`, `_map_rows` | select.py | −150 | `_tune_map` (select.py:1174-1311) re-implements split, fallback, pool, thinning, horizon clipping and rollout scoring. |
| Remove `purge_for` (dead), `lags` plumbing and `_LAGS_MSG`, `**unsupported` juggling | select.py | −30 | |
| Replace `Segment`/`Fold`/`Split` dataclasses + `as_dict`/`describe` with tuples and one formatter | select.py | −50 | |
| Drop AIC/BIC/AICc + applicability test, or move to the bench | select.py | −35 | The guide says "on clean data AIC/BIC are always n/a" and wrong models are "rejected by this check". No tutorial uses them. Keeping them is a scientific-value call for the team. |
| `TuneOptions` dataclass replacing the 34-argument signature, the "ignored options" check and the settings echo | select.py | −40 (net, after +20 for the dataclass) | `settings` becomes `asdict(options)`. |
| One budget-thinning helper; `select` as a report method | select.py | −15 | |
| Weak: remove `bump_integral` (dead), `trapezoid_weights` (shared helper), custom `_WeightCache` LRU (~40 lines) → `functools.lru_cache` on a rounded-bytes key (~8) | weak.py | −40 | Keeps the byte bound only if needed. A count bound plus rounding was the pre-R2-2 design; check memory before changing (*unverified* that the count bound suffices). |
| PDE: merge `partial` into `derivative`; private `as_field(s)`; `Grid.transpose`/`axis_index` private; `to_canonical` → `layout=` (same size) | pde.py | −15 | `fit_fields`/`predict_fields`/`score_fields` (~120) duplicate SINDy's ODE glue (`_times`, `_per_trajectory`, row stacking). Routing fields through the same row builder could save another −50 *(unverified estimate)*. |
| Default `PDELibrary` with `grid=` | model.py/pde.py | +3 | Behaviour fix, not a reduction. |

**Total for this scope: about −750 to −900 logical lines** (2,283 → roughly 1,400–1,550), about
−600 of it without moving anything out of the package. Together with the other auditors' cuts,
this is consistent with a 4,000–5,000 SLOC core, because these four modules are the
fastest-growing ones (M5–M6 additions) and carry the most duplication (two tuning engines, five
result types, two delay-model hierarchies).

**Public names that could become private or leave the top level**

- Top level `sindy.*`, remove or move: `HistoryModel` (→ `DiscreteSINDy(lags=)`), `DirectForecaster`
  (→ `sindy.forecasting`), `forecast` (→ `sindy.forecasting.fit_and_forecast`), `ContextForecast`,
  `BatchContextForecast`, `BatchForecast` (merged), `to_canonical` (→ `sindy.pde`), `weak` (module),
  `forecasting` (module export not needed in `__all__`). Top level `__all__` goes from 50 to 41 names
  (9 removed by this scope).
- `sindy.pde`, keep: `Grid`, `PDELibrary`, `WeakPDELibrary`, `derivative`, `reorder`. Private:
  `as_field`, `as_fields`, `partial`, `derivative_name`, `fit_fields`, `predict_fields`,
  `score_fields`, `AXIS_NAMES`, `METHODS`.
- `sindy.weak`, private: everything except the class (`bump`, `bump_integral`, `trapezoid_weights`,
  `axis_vector`, `quadrature_degree`, `GROWTH`).
- `sindy.forecasting`, keep: `fit_and_forecast`, `DirectForecaster`, `ExperimentalWarning`.
  Private: `delay_windows` (or a renamed public `delay_embedding`), `Latency`, `KINDS`,
  `DEFAULT_LAGS`.
- `sindy.select`, keep: `tune`, `TuneOptions`, `SelectionReport` (+ `select` alias). Private:
  `split`, `Split`, `Fold`, `Segment`, `reach`, `purge_for` (delete), `candidate_pool`, `evaluate`,
  `tune_context`, `CRITERIA`, `TOLERANCE`, `MAX_ERROR`, and the unprefixed module constants.
  `__all__` goes from 14 names to 3–4.

Bench/compat impact of privatization: sindy-bench uses `evaluate`, `select`, `Split`/`Fold`,
`tune_context`, `delay_windows` and two `_`-functions already. compat uses `derivative_along` and
`derivative_name`. Give them one documented internal import path (e.g. `sindy.select._core`) and
mark it "unstable, for the benchmark".

---------------------------------------------------------------------------------------------------

## Verified by running (sindy-dev, read-only snippets)

- `sindy.fit(u, dt, grid=Grid(x, periodic=True))` with the default library: `field_info["form"] ==
  "pointwise"`, terms `['1', 'u', 'u^2']`, prints `(u)' =  0.000`.
- `sindy.fit(u, dt, grid=g, library=PDELibrary(..., method="spectral"), optimizer=...)` works
  (`grid=` passes through `**fit_kw`) and prints `(u)' = -0.500 u_x`.
- PDE model `.forecast` raises NotImplementedError citing "FEATURE_MATRIX PDE-07 note".
- `sindy.fit(u, dt, grid=g, tune=True)`: NotImplementedError citing "FEATURE_MATRIX PR-15".
- `HistoryModel(lags=2).fit(y, dt)`: equations `' 1.990 y0[k] + -1.000 y0[k-1]'`. The summary header
  is "HistoryModel (discrete-time map on causal delay coordinates)". `forecast(y[-3:])` raises
  (exactly L rows required). Its `Forecast` has no `.ok`.
- `sindy.forecast(..., kind="delay")` → `kind must be one of ('state', 'discrete', 'history')`.
- `sindy.fit(x, dt, objective="forecasting")` → `['objective'] only apply with tune=True`;
  `refit=False` → `['refit'] only apply with tune=True`; `degrees=(1, 2)` without tune → TypeError
  from `SINDy.fit()`; `tune=True, mode="independent"` → NotImplementedError listing `['mode']`;
  `rule="1-se"` rejected without a suggestion.
- `tune=True, n_bootstrap=0` on 400 samples: 121 candidates, 122 fits, rule "tolerance". The
  summary shows `finite_difference[o=4], polynomial(2), stlsq(threshold=0.3594, alpha=0.05)` and
  `... purge 17`.
- grep: `purge_for` and `bump_integral` have no callers in src or sindy-bench. **[lead]** Each is called by one test (test_m6b_selection.py:131, test_m5b_weak.py:47).
