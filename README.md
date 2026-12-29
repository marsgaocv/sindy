# sindy (research repository)

Status: **M8b** (API v2) on `rsi/continuous`; M7 is the last pushed checkpoint. Package `sindy`:
NumPy/SciPy, float64; ODEs, multiple trajectories, controls, discrete maps, delay models, PDEs and
weak forms, forecasting and validation-based tuning.
Governing plan: `MASTER_PLAN.md`. Agent rules: `AGENTS.md`. Milestone ledger: `research/PROGRESS.md`.

## Package quick start
Install: `pip install .` (dependencies: numpy>=2.0, scipy>=1.11 only). Coming from API v1:
`docs/MIGRATION_v2.md`. Full example: `examples/quickstart.py`.

```python
import numpy as np
from scipy.integrate import solve_ivp
import sindy

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])               # damped oscillator x' = A x
t = np.arange(0, 10, 0.01)
x = solve_ivp(lambda _, v: A @ v, (0, 10), [2.0, 0.0], t_eval=t, rtol=1e-12, atol=1e-12).y.T

model = sindy.fit(x, t)          # t: the time step (0.01) or the sample times
print(model)
```
```text
x0' =  2.006 x1
x1' = -1.994 x0
```
The default threshold (0.1) drops the weak damping terms. Give the components explicitly, or let
them be chosen on validation data:
```python
model = sindy.fit(x, t, optimizer=sindy.STLSQ(threshold=0.05),
                  differentiation=sindy.FiniteDifference(order=4))
print(model)                     # also: model.summary(), model.equations()
tuned = sindy.fit(x, t, autotune=True)       # threshold, degree and differentiation tuned
tuned = sindy.fit(x, t, optimizer=sindy.STLSQ(threshold="auto"))   # tune one setting only
```
```text
x0' = -0.100 x0 +  2.000 x1
x1' = -2.000 x0 + -0.100 x1
```
Both tuned fits print the same equations. Use the model:
```python
model.coefficients()             # (6, 2) array; rows labelled by model.term_names
model(x)                         # the learned right-hand side dx/dt on states (T, D) or (D,)
sim = model.simulate([0.5, -1.0], steps=500)   # from an initial state; row 0 is x0
sim.t, sim.x, sim.ok             # 501 times 0 ... 5.0, states (501, 2), True
fc = model.forecast(steps=100)   # continue the fitted trajectory: times 10.0 ... 10.99
sindy.save(model, "m.json"); m2 = sindy.load("m.json")
```
Other forms of `fit`: `sindy.fit(x, discrete=True)` for a map x[k+1] = f(x[k]);
`sindy.fit(y, t, lags=2)` for a delay model on partial observations; `u=` for inputs;
`sindy.fit([x1, x2], t)` for several trajectories (`mode="independent"` gives one model per
trajectory, `model[i]`); `grid=sindy.Grid(...)` for PDE fields. Building blocks: `Polynomial`,
`Fourier`, `Custom`, `lib1 + lib2`; `STLSQ`, `SR3`, `ConstrainedSR3`, `Lasso`, `Ensemble`;
`FiniteDifference`, `SmoothedFiniteDifference`, `SavitzkyGolay`. Unsupported features raise an
error naming their FEATURE_MATRIX capability ID. A PySINDy-v2.1.0-shaped layer is in
`sindy.compat.pysindy`.

Guides: `docs/guide/forecasting.md`, `docs/guide/selection.md` (tuning), `docs/guide/controls.md`,
`docs/guide/variants.md`, `docs/pde.md`.

## Tutorials
`docs/tutorials/` holds ten executable scripts, one per workflow: state, delay and context
forecasting, discovery and forecasting tuning, controls, discrete maps, PDEs, the PySINDy
compatibility layer and the experimental direct forecaster. Each one checks its own claims with
`assert`s. Run one with `PYTHONPATH=src python docs/tutorials/01_state_forecast.py`; the
Standard suite runs them all, and `tests/docs` also runs every code block of this README and of
`docs/guide/`. Index: `docs/tutorials/README.md`.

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
