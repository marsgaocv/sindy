# sindy (research repository)

Status: **M6** (forecasting and validation-based selection) in verification on `work/m6`; M5 is the last pushed checkpoint. Package `sindy`: NumPy/SciPy, float64; ODE, multi-trajectory, controls, discrete, PDE/weak forms, variants, forecasting (state, history, context, direct experimental) and selection.
Governing plan: `MASTER_PLAN.md`. Agent rules: `AGENTS.md`. Milestone ledger: `research/PROGRESS.md`.

## Package quick start
Install: `pip install .` (dependencies: numpy>=2.0, scipy>=1.11 only). Full example:
`examples/quickstart.py`.

```python
import sindy
model = sindy.SINDy(library=sindy.Polynomial(degree=2),
                    optimizer=sindy.STLSQ(threshold=0.05),
                    differentiation=sindy.FiniteDifference(order=4)).fit(x, dt=0.01, feature_names=["x", "y"])
model.print()                 # (x)' = -0.100 x +  2.000 y ...
model.coefficients            # (P, D) array; model.terms / model.term_names label the rows
print(model.summary())        # solver state, rank/cond per target, rows dropped, smoothing
f = model.forecast([0.5, -1.0], steps=500)   # Forecast(t, states, status); failure → NaN rows + status
sindy.save(model, "m.json"); m2 = sindy.load("m.json")
```
Other building blocks: `Fourier`, `Custom`, `lib1 + lib2`; `SR3` (l0/l1/l2), `Lasso`;
`SmoothedFiniteDifference`; `simulate(rhs, x0, t, method=...)`. Unsupported features raise an error
naming their FEATURE_MATRIX capability ID. A PySINDy-v2.1.0-shaped layer is in `sindy.compat.pysindy`.

Forecasting and validation-based selection (M6; guides `docs/guide/forecasting.md`,
`docs/guide/selection.md`):
```python
model = sindy.fit(X, dt=0.01, objective="discovery", tune=True, validation=X_valid)
print(model.summary())                                   # ends with the selection block
hist = sindy.HistoryModel(lags=2).fit(Y, dt=0.01)        # delay coordinates (partial observation)
pred = hist.forecast(Y[-2:], steps=100)                  # window: the last `lags` observations
ctx = sindy.forecast(context, horizon=64, dt=0.01)       # identify on the context, then forecast
```

## Tutorials
`docs/tutorials/` holds ten executable scripts, one per workflow: state, history and context
forecasting, discovery and forecasting selection, controls, discrete maps, PDEs, the PySINDy
compatibility layer and the experimental direct forecaster. Each one checks its own claims with
`assert`s. Run one with `PYTHONPATH=src python docs/tutorials/01_state_forecast.py`; the
Standard suite runs them all. Index: `docs/tutorials/README.md`.

## Runner (plan §3 runner contract → actual commands)
`./h` runs `python -m harness` inside the `sindy-dev` conda env.

| Plan command | Actual |
|---|---|
| `python -m harness doctor` | `./h doctor [--write-locks]` — env probes with module provenance, lock drift, GPUs, sandbox, journal validation |
| `python -m harness status` | `./h status` — ledger, runs (flags `stale`/`interrupted`), NEXT.md |
| `python -m harness test --suite quick` | `./h test --suite quick\|standard\|full` |
| `python -m harness bench --protocol P --adapter A` | `./h bench --protocol experiments/X.yaml --adapter A` (adapters: `harness/adapters.yaml`) |
| `python -m harness compare --base B --candidate C` | `./h compare --base B --candidate C` |
| `python -m harness resume --run R` | `./h resume --run R`; unresumable runs: `./h abandon --run R --reason ...` |
| `python -m harness report --run R` | `./h report --run R` |
| (CI) | `./h ci` = `./h validate` + quick tests |

Exit codes for `bench`/`resume`: 0 all cases completed, 1 some failed, 2 rejected config, 3 interrupted.
See `docs/reproducibility.md` for environments and recovery.
