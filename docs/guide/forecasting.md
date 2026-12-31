# Simulation and forecasting

A fitted model offers two ways to look ahead:

- `model.simulate(x0, t)` or `model.simulate(x0, steps=N)` starts from an initial condition.
  Row 0 of the result is `x0`; there are N + 1 rows.
- `model.forecast(steps=N)` continues observed trajectories from their last raw observation
  (nothing is refitted, smoothed or differentiated). It returns only the N future rows, at times
  t[-1] + dt, ..., t[-1] + N·dt. With no data argument it continues the trajectories given to
  `fit`; `model.forecast(X_new, steps=N, t=...)` continues new observations.

The examples on this page share this setup:

```python
import numpy as np
from scipy.integrate import solve_ivp
import sindy

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])               # damped oscillator x' = A x
dt = 0.01
t = np.arange(0, 10, dt)
x = solve_ivp(lambda _, v: A @ v, (0, t[-1]), [2.0, 0.0], t_eval=t, rtol=1e-12, atol=1e-12).y.T
y = x[:, :1]                                            # only the first coordinate observed
```

## The model kinds

| fit | model | `simulate` starts from | time |
|---|---|---|---|
| `sindy.fit(x, t)` | continuous: x' = f(x), integrated | a state (D,) or (M, D) | `t`, or `steps` × the fitted dt |
| `sindy.fit(x, discrete=True)` | map x[k+1] = f(x[k]), iterated | a state (D,) or (M, D) | step indices, or multiples of `t` if given to `fit` |
| `sindy.fit(y, t, lags=L)` | delay model y[k+1] = f(y[k], ..., y[k-L+1]) | a window of the last L states (L, D) or (M, L, D); with `lag_step=s`, the last (L-1)s + 1 states | as for maps; regular grid only |
| `sindy.fit(u, t, grid=g)` | PDE u_t = f(u, ∂u), method of lines | one field (*space, D) | `t`, or `steps` × the fitted dt; periodic grids (`docs/pde.md`) |

```python
model = sindy.fit(x, dt, optimizer=sindy.STLSQ(threshold=0.05),
                  differentiation=sindy.FiniteDifference(order=4))
sim = model.simulate([0.5, -1.0], steps=200)   # times 0 ... 2.0, row 0 = [0.5, -1.0]
fc = model.forecast(steps=100)                 # times 10.0 ... 10.99 (t[-1] = 9.99)
batch = model.simulate([[0.5, -1.0], [1.0, 0.0]], steps=200)   # .x has shape (2, 201, 2)

delay = sindy.fit(y, dt, lags=2)               # partial observation: exact 2-term recursion
print(delay)                                   # x0[k+1] =  1.998 x0[k] + -0.998 x0[k-1]
pred = delay.forecast(steps=100)               # continue y
pred2 = delay.simulate(y[:2], steps=100)       # from a window; row 0 is the newest row y[1]

ahead = model(x[-1])                           # the learned right-hand side at one state
assert sim.ok and fc.ok and batch.x.shape == (2, 201, 2) and pred.ok
```

Results: one member gives a `Forecast` with `.t`, `.x` (alias `.states`), `.ok` and `.status`;
several members give a `BatchForecast` (`.x` of shape (M, K, D), a status per member, `len()`
and indexing). `np.asarray(result)` gives `.x`. Options of `simulate`: `u=` and `u_interp=` (inputs, `docs/guide/controls.md`),
`method=` (any `solve_ivp` method or `"rk4"`; default LSODA, rtol = atol = 1e-12; for PDE models RK45, rtol = 1e-6, atol = 1e-8), `stop=` (a
predicate that ends a discrete member), `max_abs=`. For large batches see `docs/guide/trajectories.md`
(`method="rk4"`, `all_pairs=True` and the pairing rule).

### Continuous models
`simulate` integrates the fitted right-hand side (only active terms are evaluated). It agrees
with an independent `solve_ivp` integration of the fitted coefficients, with and without
controls. A model fitted on irregular samples has no
uniform step: `forecast` then needs new observations with a uniform `t`, or use
`simulate(x0, t)` with explicit times.

### Discrete and delay models
A map iterates x[k+1] = f(x[k]). It is valid only at its fitted step: `t` with another step
raises. With inputs, `u[j]` is used for the step from row j to row j + 1 (`steps` rows; for
`forecast`, `steps + 1` rows are also accepted and the last one is unused).

A delay model regresses the next observation on the causal delay vector
z_k = [y_k, y_{k-1}, …, y_{k-L+1}] (and u_k with inputs). Its terms are named `x0[k]`,
`x0[k-1]`, … (`state_names=` renames them), and `summary()` reports L, D and the feature count P
(for `Polynomial(2)`, P = (LD+1)(LD+2)/2).

- **Windows within trajectories**: windows are built per trajectory (and per split) before rows
  are stacked; a window never spans two trajectories (`sindy.forecasting.delay_windows`).
- **Regular grid**: `t` a scalar step or uniform times; no `t` means step indices. Irregular
  times raise a `ValueError`. All trajectories share one step.
- **Partial observation**: a linear system of dimension n observed in one coordinate is an
  exact linear recursion in n delays (Cayley–Hamilton), so `lags=2` suffices for the oscillator.
- **Spacing the lags**: `lag_step=s` uses z_k = [y_k, y_{k-s}, …, y_{k-(L-1)s}], so a window
  covers (L-1)s + 1 samples (`model.window_rows`) while the model still steps one sample ahead.
  Use it when the sampling is fine compared with the dynamics: 8 consecutive lags at dt = 0.01
  span only 0.08 time units. Terms are then named `x0[k-5]`, `x0[k-10]`, …; windows passed to
  `simulate`, `predict_next` or `forecast(x)` need `window_rows` rows. The default `lag_step=1`
  uses consecutive samples.
- **Tuning L**: `lags="auto"` chooses L from (1, 2, 4, 8) by simulation error over 10, 25 and
  50 steps on validation data, `lags=[2, 4]` from the given values (`docs/guide/selection.md`;
  longer horizons: `tuning=sindy.select.Options(horizons=...)`). With `lag_step=s` the same L values are searched
  at that spacing (s itself is not tuned). Defaults are the package defaults
  (`Polynomial(2)`, `STLSQ()`).
- Delay models support `mode="shared"` only, and `all_pairs` and `stop` do not apply.
- **Saving**: `sindy.save` stores delay models with their lags, spacing and last windows
  (`docs/guide/saving.md`).

```python
spaced = sindy.fit(y, dt, lags=3, lag_step=10)      # samples k, k-10, k-20
print(spaced.window_rows, spaced.term_names[:4])    # 21 ['1', 'x0[k]', 'x0[k-10]', 'x0[k-20]']
print(spaced.coefficient("x0", "x0[k-10]"))         # one coefficient by name
more = spaced.simulate(y[:spaced.window_rows], steps=100)
assert more.ok and more.x.shape == (101, 1)
```

### Times of a forecast from new data
When you pass new observations, `forecast(X_new, steps=N)` does not know when they were
recorded: it measures times from the **first sample of the window you pass**, at the fitted
step. A 100-sample window with dt = 0.01 gives forecast times starting at 1.00, a 4-sample
window of the same data starts at 0.04, whatever their position in the original record. Pass
the window's own sample times as `t=` to get absolute times. This holds for delay models and
for continuous models alike; `forecast(steps=N)` without data continues the fitted
trajectories at their own times.

```python
window = y[300:400]                                     # samples at t = 3.00 ... 3.99
rel = delay.forecast(window, steps=3)                   # times 1.00, 1.01, 1.02
absolute = delay.forecast(window, steps=3, t=t[300:400])   # times 4.00, 4.01, 4.02
assert np.allclose(rel.t, [1.0, 1.01, 1.02]) and np.allclose(absolute.t, [4.0, 4.01, 4.02])
assert np.allclose(rel.x, absolute.x)                   # same states, only the times differ
```

Several models, several windows, `all_pairs=True` and the faster `method="rk4"` for large
batches: `docs/guide/trajectories.md`.

### Context forecasting
Identify a model on a short context and forecast after its end: fit on the context only, then
continue it.

```python
context = x[:500]
pred = sindy.fit(context, dt).forecast(steps=64)       # times 5.0 ... 5.63
tuned = sindy.fit(context, dt, autotune=True, objective="forecasting").forecast(steps=64)
assert pred.x.shape == tuned.x.shape == (64, 2)
```
The validation part of a 500-sample context cannot hold the default forecasting horizons of 250
and 500 steps with 20 rollout origins; those are dropped and `sindy.fit` warns (see
`model.selection.checks`). If no long horizon fits, 10, 25 and 50 steps are used.

The v1 function remains as `sindy.forecasting.forecast(context, horizon, dt=...,
kind="state" | "discrete" | "history", tune=...)`. It returns a `ContextForecast` that also
records the per-context latency (`fit`, `tune`, `rollout`, `total`) and, with `tune=True`, the
context-internal selection (`sindy.select.tune_context`: chronological split, rollout
criterion, refit on the whole context) and its short-context fallback. A batch of contexts
returns a `BatchContextForecast`, one model per context.

### Direct multi-step (experimental)
`sindy.forecasting.DirectForecaster(horizons, lags=1, library=None, optimizer=None)` fits one
sparse regression per horizon h on the delay features. It warns (`ExperimentalWarning`) on first
use. For h = 1 it equals the delay model. Every horizon needs at least 2·P training windows,
otherwise `fit` raises. `forecast(window, steps=None)` returns the predictions at every fitted
horizon h ≤ steps. No inputs. Its comparison with recursive rollout at an equal information and
tuning budget is not established.

```python
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore", sindy.forecasting.ExperimentalWarning)
    direct = sindy.forecasting.DirectForecaster(horizons=range(1, 33), lags=2).fit(y, dt)
d = direct.forecast(y[-2:])                    # 32 rows, horizons 1 ... 32
```

### Baselines
`sindy.baselines.Persistence()` (y[k+j] = y[k]) and `sindy.baselines.LinearAR(order,
alpha=0.0, intercept=True)` (ridge least squares on the delay window, unpenalized intercept,
windows within trajectories, solved by SVD least squares on `[Z; √α I]`, never the normal
equations). Both use `fit(y, dt)` and `forecast(window, steps)`, where `window` holds the last
observations in time order; `LinearAR.coefficients()` is a method. `sindy.baselines` is a
submodule that is not imported by `import sindy`:

```python
import sindy.baselines
base = sindy.baselines.Persistence().fit(y, dt).forecast(y[-1:], steps=50)
ar = sindy.baselines.LinearAR(order=2).fit(y, dt)
p_ar = ar.forecast(y[-2:], steps=50)
```

## Failure reporting
A result is never silently truncated. A member whose state becomes non-finite, leaves
`|x| <= max_abs` (default 1e10) or whose solver fails is NaN from that sample on; its status has
`ok=False`, a message, `n_valid` (valid samples) and `t_last_valid` (time, or step index, of the
last valid sample). Other members of a batch are unaffected. For the direct forecaster the
status marks the first invalid horizon.

## Limitations
- Delay and direct models are discrete-time maps on a regular grid; irregular sampling is
  refused (use a continuous model with `simulate(x0, t)`).
- The direct forecaster is experimental and has no inputs.
- PDE models (`grid=`) are simulated from an initial field on periodic grids only, and have no
  `forecast` (`docs/pde.md`).
- The direct forecaster and the baselines are not saved by `sindy.save` (`docs/guide/saving.md`).
