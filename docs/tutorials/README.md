# Executable tutorials

One short, self-contained script per workflow. Each script uses only NumPy, SciPy and `sindy`,
fixes its seeds, prints its key results and ends with `assert`s that check every claim it
makes against an analytic or tightly integrated truth computed inside the script. Each runs in
a few seconds.

| script | workflow |
|---|---|
| [`01_state_forecast.py`](01_state_forecast.py) | state path: fit Lorenz with `sindy.fit(X, dt)`, `print(model)`, `model.summary()`, `model.simulate(x0, steps=...)` from a held-out initial state against the true trajectory |
| [`02_history_forecast.py`](02_history_forecast.py) | history path: damped oscillator observed in x only, `sindy.fit(y, dt, lags=2)` recovers the exact delay recursion and `model.forecast(steps=...)` continues it; a one-lag map (`discrete=True`) cannot |
| [`03_context_forecast.py`](03_context_forecast.py) | context path: `sindy.fit(context, dt).forecast(steps=64)` for one context and a batch (`mode="independent"`), `autotune=True, objective="forecasting"`, short-context fallback, per-stage latency from `sindy.forecasting.forecast` |
| [`04_discovery_selection.py`](04_discovery_selection.py) | `objective="discovery"`, `autotune=True`, `validation=`: recovers a weak term the default threshold misses; the selection block and table; on noisy data simulation error keeps the weak term, the derivative-error criterion drops it |
| [`05_forecasting_selection.py`](05_forecasting_selection.py) | `objective="forecasting"` (simulation error over long horizons, reduced to fit the validation data) on noisy Duffing: held-out forecast error of default, forecasting-selected and discovery-selected fits, `Persistence` and `LinearAR` baselines |
| [`06_controls.py`](06_controls.py) | forced oscillator with input u: `model.simulate(x0, t, u=...)` with linear, zero-order-hold and callable inputs; missing or out-of-range controls raise |
| [`07_discrete.py`](07_discrete.py) | `sindy.fit(X, discrete=True)` on the Hénon map, `model.simulate` by iteration (single and batch), loss of accuracy under chaos |
| [`08_pde.py`](08_pde.py) | 1-D advection-diffusion with an analytic solution: strong form (spectral) and weak form via `sindy.fit(u, dt, grid=...)`, term recovery on clean and 5 % noisy fields, `model(u)` |
| [`09_compat.py`](09_compat.py) | the PySINDy-shaped layer `sindy.compat.pysindy` running a classic PySINDy snippet without PySINDy or scikit-learn |
| [`10_direct_experimental.py`](10_direct_experimental.py) | experimental `sindy.forecasting.DirectForecaster`: its warning, and one comparison with recursive rollout of the delay model `sindy.fit(y, dt, lags=2)` |

## Running them

From the repository root, with the `sindy-dev` environment (or any Python with NumPy and SciPy):

```bash
PYTHONPATH=src python docs/tutorials/01_state_forecast.py      # one tutorial
for f in docs/tutorials/*.py; do PYTHONPATH=src python "$f" || break; done   # all of them
```

A script exits with a non-zero code if any of its checks fails. The Standard and Full test suites
run every tutorial in a subprocess (`tests/docs/test_tutorials.py`, marker `standard`):

```bash
./h test --suite standard
```

Guides with the details behind each workflow: [forecasting](../guide/forecasting.md),
[selection](../guide/selection.md), [controls](../guide/controls.md),
[variants](../guide/variants.md), [PDEs](../pde.md).
