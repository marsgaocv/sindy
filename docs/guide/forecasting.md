# Forecasting

Four forecast paths (MASTER_PLAN §7.1; FEATURE_MATRIX PR-08..PR-12, PR-20). Every path returns
**future samples only**: the first returned sample is one step after the last observation.

```python
import sindy

model = sindy.fit(X, dt=0.01)                              # state path
pred = model.forecast(x0, steps=100)

hist = sindy.HistoryModel(lags=4).fit(Y, dt=0.01)          # history path
pred = hist.forecast(Y[-4:], steps=100)

pred = sindy.forecast(context, horizon=64, dt=0.01)        # context path

direct = sindy.DirectForecaster(horizons=range(1, 33), lags=2).fit(Y, dt=0.01)  # experimental
pred = direct.forecast(Y[-2:])

base = sindy.baselines.Persistence().fit(Y, dt=0.01)       # baselines (same interface)
ar = sindy.baselines.LinearAR(order=4, alpha=0.0).fit(Y, dt=0.01)
```

## The paths

| path | model | input to `forecast` | time |
|---|---|---|---|
| state | `SINDy` (integrated) or `DiscreteSINDy` (iterated) | last full state `x0` (D,) or (M, D) | continuous (`steps` × dt or target times `t`) or step index |
| history | `HistoryModel(lags=L)`: y_{k+1} = Θ([y_k, …, y_{k-L+1}, u_k]) Ξ | last L observations in time order, (L, D) or (M, L, D) | discrete time on a regular grid |
| context | `sindy.forecast(context, horizon, ...)`: identify on the context, then forecast | the context (T, D), or a batch (B, T, D) / list | as the chosen `kind` |
| direct (experimental) | `DirectForecaster(horizons, lags)`: y_{k+h} = Θ(z_k) Ξ_h, one regression per h | last L observations | discrete time on a regular grid |

Return types: one member gives a `Forecast(t, states, status)`, M members a
`BatchForecast(t, states (M, K, D), status tuple)`; the context path returns a
`ContextForecast` (or `BatchContextForecast`) carrying the forecast, the identified model, the
per-member status, latency and the tuning/fallback record.

### State
`SINDy.forecast` integrates the fitted right-hand side (only active terms are evaluated);
`DiscreteSINDy.forecast` iterates the fitted map. Tests compare the forecast with an independent
`solve_ivp` integration of the fitted coefficients (with and without controls) and with exact
linear maps (`tests/sindy/test_m6a_forecasting.py`).

### History (delay coordinates)
`HistoryModel(lags, library=None, optimizer=None)` regresses the next observation on the causal
delay vector z_k = [y_k, y_{k-1}, …, y_{k-L+1}] (and u_k with controls). It reuses
`DiscreteSINDy` for the sparse regression, so coefficients, `term_names`
(`'y0[k]'`, `'y0[k-1]'`, …), `equations()`, `status` and `summary()` behave as for the other
models. `summary()` reports L, D and the feature count P together with its growth in L (for
`Polynomial(2)`, P = (LD+1)(LD+2)/2).

- **Windows within trajectories**: windows are built per trajectory (and per split) before
  rows are stacked; a window never spans two trajectories. `sindy.forecasting.delay_windows`
  is the single builder.
- **Regular grid**: `dt` (scalar) or a uniform `t`; no sampling means discrete time (step
  indices). Irregular `t` raises a `ValueError` naming the alternatives (resample, or the state
  path with target times). All trajectories must share one step.
- **Partial observation**: fit on the observed channels only. A linear system of dimension n
  observed in one coordinate is an exact linear recursion in n delays (Cayley–Hamilton), e.g.
  `lags=2` for a damped oscillator.
- **Controls**: `fit(y, dt, u=U)`; `forecast(window, steps, u=U_future)` with `U_future` of
  shape (steps, n_u) where row j is the control at the source of step j (row 0 belongs to the
  newest window sample). Missing or wrongly shaped future controls raise.
- Defaults are the package defaults (`Polynomial(2)`, `STLSQ()`); they are not tuned for
  delay models.

### Context
`sindy.forecast(context, horizon, dt=None, t=None, *, u=None, u_future=None, kind="state",
lags=None, tune=False, library=None, optimizer=None, differentiation=None, **fit_kw)`

For each context independently: fit a model of the chosen `kind` (`"state"`: SINDy;
`"discrete"`: DiscreteSINDy, no dt; `"history"`: HistoryModel, default `lags=4` with
`tune=False`) on the context
**only**, then forecast `horizon` steps after its last sample. Times are absolute
(`t_last + j·dt`; step indices for `"discrete"`). With controls, `u` covers the context and
`u_future` (horizon, n_u) gives the known controls at the forecast times.

- `tune=False` (default) uses frozen settings: the components given, else the package defaults.
  Nothing is selected on the data.
- `tune=True` calls context-internal validation-based selection (`sindy.select.tune_context`, M6b). Selection sees only the context. When the context is too short
  for a reliable split, the frozen defaults are used and `fallback=True` with a `message`.
- History length with `kind="history"`: `tune=True, lags=None` selects L from (1, 2, 4, 8) on
  the context (pairs too large for the training block are skipped); the chosen L is
  `pred.model.lags` and `pred.selection.settings["lags_chosen"]` (the L values searched are in
  `settings["lags"]`). An explicit `lags=L` fixes L; `tune=False, lags=None` uses
  `DEFAULT_LAGS = 4`. `sindy.fit(tune=True)` does not select L (it fits state-space models)
  and refuses `lags=`.
- `latency` (`fit`, `tune`, `rollout`, `total`, seconds by `time.perf_counter`) is measured per
  context and includes identification; with `tune=True` the refit is part of `tune`.
- A batch of contexts returns a `BatchContextForecast` (one model per context; per-member
  status, latency and fallback). It equals the loop over contexts.

### Direct multi-step (experimental)
`DirectForecaster(horizons, lags=1, library=None, optimizer=None)` fits one sparse regression
per horizon h on the history features. It warns (`ExperimentalWarning`) on first use. For h=1
it equals `HistoryModel`. Every horizon needs at least 2·P training windows, otherwise `fit`
raises. `forecast(window, steps=None)` returns the predictions at every fitted horizon h ≤
steps. No controls. Its comparison with recursive rollout at equal information and tuning
budget belongs to the M6 pilot and is not established here.

### Baselines
`sindy.baselines.Persistence()` (y_{k+j} = y_k) and `sindy.baselines.LinearAR(order, alpha=0.0,
intercept=True)` (ridge least squares on the delay window, unpenalized intercept, windows within
trajectories, solved by SVD least squares on the augmented system `[Z; √α I]`, never the normal
equations). Both use the `fit / forecast(window, steps)` interface and return types of
`HistoryModel`.

## Failure reporting
A forecast is never silently truncated. A member whose state becomes non-finite or leaves
`|x| <= max_abs` (default 1e10) is NaN from that sample on; its `RolloutStatus` has `ok=False`,
a message, `n_valid` (valid future samples) and `t_last_valid` (time, or step index, of the
last valid sample; for a context, absolute, and so are the times in a context's status
message: "at t=…" is absolute and "at step k" adds "after the context end (t=…)"). Other
members of a batch are unaffected. For the direct forecaster the status marks the first
invalid horizon.

## Limitations
- History and direct models are discrete-time maps on a regular grid; irregular sampling is
  refused (use the state path with target times).
- The direct forecaster is experimental and has no controls.
- Horizons are in steps; irregular continuous forecasts need target times (`model.forecast(x0,
  t=...)`).
- `tune=True` depends on the selection module (M6b); without it the call raises
  `NotImplementedError`.
- History models are not saved by `sindy.save` yet.
