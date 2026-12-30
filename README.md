# sindy

`sindy` discovers governing equations from time-series data with sparse regression (SINDy:
sparse identification of nonlinear dynamics). Give it measured trajectories and it returns a
small set of readable equations, x' = f(x), that you can print, simulate from new initial
conditions and use to forecast. It handles ODEs, many trajectories at once, inputs (controls),
discrete maps, delay models for partially observed systems, PDEs in strong and weak form, and
validation-based tuning of its settings. It uses NumPy and SciPy only, in float64.

## Install

```text
pip install .                  # the package: numpy>=2.0, scipy>=1.11
pip install matplotlib          # only for the scripts in examples/
```

Coming from API v1: `docs/MIGRATION_v2.md`.

## Quick start

```python
import numpy as np
from scipy.integrate import solve_ivp
import sindy

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])               # damped oscillator x' = A x
t = np.arange(0, 10, 0.01)
x = solve_ivp(lambda _, v: A @ v, (0, 10), [2.0, 0.0], t_eval=t, rtol=1e-12, atol=1e-12).y.T

model = sindy.fit(x, t)                          # t: the time step (0.01) or the sample times
print(model)                                     # the discovered equations
sim = model.simulate([0.5, -1.0], steps=500)     # from a new initial state: sim.t, sim.x
fc = model.forecast(steps=100)                   # continue the data past t = 9.99
```
```text
x0' = 2.006 x1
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
x0' = -0.100 x0 + 2.000 x1
x1' = -2.000 x0 - 0.100 x1
```

**Caution: tuning on noisy data.** With noisy data, the default tuning objective
(`autotune=True`, which means `objective="discovery"`) can drop true terms. In our tests
`objective="forecasting"` was more reliable; compare both. `sindy.fit` warns when the two
criteria select different terms (`docs/guide/selection.md`).

Use the model:
```python
C = model.coefficients()         # (6, 2): rows labelled by model.term_names, one column per state
C[model.term_names.index("x1"), 0]             # the x1 coefficient of the x0' equation: 2.0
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

## Common tasks

Each example is a standalone script that prints its results, checks them against the truth
and saves a figure (`python examples/01_lorenz.py`, after `pip install matplotlib`).

| task | example | guide |
|---|---|---|
| Discover the Lorenz equations and forecast | `examples/01_lorenz.py` | `docs/guide/forecasting.md` |
| One model from 100 trajectories | `examples/02_multi_trajectory.py` | `docs/guide/trajectories.md` |
| 100 models × 20 initial conditions (`all_pairs=True`) | `examples/03_all_pairs.py` | `docs/guide/trajectories.md` |
| Only x of Lorenz observed: delay model, `lags="auto"` | `examples/04_partial_lorenz.py` | `docs/guide/forecasting.md` |
| Automatic tuning on noisy data | `examples/05_autotune_noisy.py` | `docs/guide/selection.md` |
| Burgers PDE, strong and weak form | `examples/06_burgers_pde.py` | `docs/pde.md` |
| Save, reload, keep forecasting | `examples/07_save_load_forecast.py` | `docs/guide/saving.md` |

Other guides: `docs/guide/controls.md` (inputs), `docs/guide/variants.md` (constrained and
weighted SR3, ensembles, parameterized libraries). `docs/tutorials/` holds ten more scripts
that check their own claims (index: `docs/tutorials/README.md`).

## Notebooks

Each of the seven examples is also a standalone Jupyter notebook with background, plots and
discussion, saved with its outputs: `examples/01_lorenz.ipynb`, `02_multi_trajectory.ipynb`,
`03_all_pairs.ipynb`, `04_partial_lorenz.ipynb`, `05_autotune_noisy.ipynb`,
`06_burgers_pde.ipynb`, `07_save_load_forecast.ipynb`. To run them: `pip install . matplotlib
jupyter`, then `jupyter notebook` from `examples/` (figures go to `examples/figures/nb_*.png`).

## Research repository

This repository is also the research record of the package: status **M8** on
`rsi/continuous`, M7 the last pushed checkpoint. Governing plan: `MASTER_PLAN.md`; agent
rules: `AGENTS.md`; milestone ledger: `research/PROGRESS.md`; environments and recovery:
`docs/reproducibility.md`; tests: `docs/TESTING.md` (`tests/docs` runs every code block of
this README and of `docs/guide/`).

`./h` runs the research harness (`python -m harness`) inside the `sindy-dev` conda env:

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
