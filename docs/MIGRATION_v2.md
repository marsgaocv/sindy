# Migrating from API v1 to v2

API v2 keeps the numerical algorithms and defaults; it changes names and call shapes. One later
change of tuning defaults is listed under [Changed defaults](#changed-defaults).
v1 names still work for one release and emit a `FutureWarning` that names the replacement,
except where the table says "changed" (those behave differently and do not warn). To find
remaining v1 calls, run your code with `python -W error::FutureWarning`.

## Fitting

| v1 | v2 |
|---|---|
| `sindy.fit(x, dt=0.01)` | `sindy.fit(x, 0.01)` (`t` is the step or the sample times) |
| `sindy.fit(x, t=times)` | `sindy.fit(x, times)` |
| `feature_names=[...]` | `state_names=[...]` |
| `weights="trajectories"` | `balance_trajectories=True` |
| `sindy.fit(x, dt=dt, tune=True)` | `sindy.fit(x, dt, autotune=True)`, or one setting as `"auto"` / a list: `optimizer=sindy.STLSQ(threshold="auto")` |
| `budget=`, `horizons=`, `refit=`, `n_bootstrap=` (with `tune=True`) | `tuning=sindy.select.Options(max_fits=, horizons=, refit=, n_bootstrap=)` |
| `sindy.DiscreteSINDy().fit(x)` | `sindy.fit(x, discrete=True)` (`x_next=` for explicit next states) |
| `sindy.HistoryModel(lags=L).fit(y, dt=dt)` | `sindy.fit(y, dt, lags=L)`; `lags="auto"` tunes L |
| `SINDy(...).fit(u, dt=dt, grid=g)` without a library: pointwise `Polynomial(2)` | changed for `sindy.fit(u, t, grid=g)`: the default library is `PDELibrary()` (the old default fitted no spatial derivative) |

## Using a model

| v1 | v2 |
|---|---|
| `model.coefficients` (property) | changed: `model.coefficients()` (method); same for `model.support()` |
| `model.print()`: `(x0)' = ...` | `print(model)`: `x0' = ...`; maps and delay models `x0[k+1] = ...` (`model.print()` and `model.equations()` use the new format too) |
| `model.predict_derivative(x)`, `model.predict_next(x)` | `model(x)` (both still exist) |
| `model.forecast(x0, steps=N)`: N future rows, the first one dt after x0 | changed: `model.simulate(x0, steps=N)` returns N + 1 rows, row 0 is x0. `model.forecast` now continues observed data: `model.forecast(steps=N)` or `model.forecast(X_new, steps=N, t=...)`. Watch for one silent case: a v1 batch of initial states `forecast(X0, steps)` with X0 of shape (M, D) is now read as one trajectory of M rows and continued from its last row |
| `f.states` | `f.x` (`f.states` still works); also `f.ok` |
| delay models name states `y0, y1, ...` (`y0[k-1]`) | changed: `x0, x1, ...` (`x0[k-1]`) |
| Lasso duality gap in `model.status.solver.objective` | changed: `model.status.solver.duality_gap` |
| refit with the same settings: copy the components by hand | `sindy.fit(x2, t2, **model.settings)` |
| `sindy.r2_score`, `sindy.rmse` | `model.score(x, t)`, `model.simulation_error(x, t)` |

## Context forecasting and baselines

| v1 | v2 |
|---|---|
| `sindy.forecast(context, horizon=H, dt=dt)` | `sindy.fit(context, dt).forecast(steps=H)` |
| `sindy.forecast(context, horizon=H, dt=dt, tune=True)` | `sindy.fit(context, dt, autotune=True, objective="forecasting").forecast(steps=H)`; the v1 function, with its latency record and context selection, is `sindy.forecasting.forecast` |
| `sindy.DirectForecaster`, `sindy.ContextForecast` | `sindy.forecasting.DirectForecaster`, `sindy.forecasting.ContextForecast` |
| `sindy.baselines.LinearAR(...).coefficients` | changed: `.coefficients()`; and `import sindy.baselines` is now needed (no warning) |

## Moved names

The top level now has 20 names: `fit`, `save`, `load`, `SINDy`, `Polynomial`, `Fourier`, `Custom`,
`PDELibrary`, `WeakPDELibrary`, `STLSQ`, `SR3`, `ConstrainedSR3`, `Lasso`, `Ensemble`,
`FiniteDifference`, `SmoothedFiniteDifference`, `SavitzkyGolay`, `Grid`, `NotFittedError`,
`ConvergenceWarning`, plus the submodules `sindy.select`, `sindy.forecasting` and `sindy.pde`.

| v1 | v2 |
|---|---|
| `sindy.simulate(rhs, x0, t)` | changed: `sindy.simulate.simulate(rhs, x0, t)` (`sindy.simulate` is now the module; no warning) |
| `sindy.Forecast`, `BatchForecast`, `RolloutStatus` | `sindy.simulate.Forecast`, ... (the results of `simulate` / `forecast`) |
| `sindy.FitStatus`, `sindy.SolverStatus` | `model.status`, `model.status.solver` |
| `sindy.FunctionLibrary` | `sindy.Custom` |
| `sindy.Tensor`, `sindy.Subset` | `library_a * library_b`, `library.on(variables)` |
| `sindy.parameterized` | `sindy.libraries.parameterized` |
| `sindy.reorder_constraints` | `sindy.optimizers.reorder_constraints` |
| `sindy.finite_difference` | `sindy.differentiation.finite_difference` |
| `sindy.interpolate_control`, `sindy.ControlRangeError` | `sindy.controls.interpolate`, `sindy.controls.ControlRangeError` |
| `sindy.to_canonical` | `sindy.pde.to_canonical` |

The full list of moved names is `_V1` in `src/sindy/__init__.py`. The PySINDy compatibility
layer `sindy.compat.pysindy` is unchanged.

## Changed defaults

Tuning (`autotune=True`, `"auto"` or candidate lists) now scores candidates by their validation
simulation error with new default horizons. Untuned fits and every setting you pass
explicitly are unchanged.

| setting | before | now | previous behaviour |
|---|---|---|---|
| `objective="discovery"` (default) | error of the fitted derivatives (`criterion="derivative"`) | simulation error over 10, 25 and 50 steps (`criterion="rollout"`) | `tuning=sindy.select.Options(criterion="derivative")` |
| `objective="forecasting"` | simulation error over 10, 25 and 50 steps | over 100, 250 and 500 steps; horizons that the validation data cannot hold with 20 rollout origins are dropped with a check message (10, 25, 50 if none fits) | `tuning=sindy.select.Options(horizons=(10, 25, 50))` |
| delay models (`lags="auto"`), discrete models, v1 `sindy.forecasting.forecast(..., tune=True)` | simulation error over 10, 25 and 50 steps | unchanged | — |

On noisy data the new discovery rule keeps weak true terms that the derivative rule dropped.
The selection report names the criterion and horizons (`selection: objective=discovery,
criterion=simulation error over 10/25/50 steps ("rollout"), ...`), and
`model.selection.as_dict()` carries `"schema": 2`. Details and measurements:
`docs/guide/selection.md`.

## Deprecation policy

v1 names and keyword arguments are accepted for one release with a
`FutureWarning` and are then removed. Behaviour changes marked "changed" above take effect now.
