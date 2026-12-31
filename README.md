# sindy

`sindy` discovers governing equations from time-series data with sparse regression (SINDy:
sparse identification of nonlinear dynamics). Give it measured trajectories and it returns a
small set of readable equations, x' = f(x), that you can print, simulate from new initial
conditions and use to forecast. It handles ODEs, many trajectories at once, inputs (controls),
discrete maps, delay models for partially observed systems, PDEs in strong and weak form, and
validation-based tuning of its settings. It uses NumPy and SciPy only, in float64.

## Install

```bash
pip install git+https://github.com/marsgaocv/sindy.git     # needs numpy>=2.0, scipy>=1.11
```

To run the tutorials locally in a reproducible environment (tested with Python 3.11):

```bash
git clone https://github.com/marsgaocv/sindy.git && cd sindy
python -m venv .venv && source .venv/bin/activate
pip install numpy==2.4.6 scipy==1.17.1 matplotlib==3.11.2 jupyter
pip install .
jupyter notebook examples/
```

Coming from API v1: [docs/MIGRATION_v2.md](docs/MIGRATION_v2.md).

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

**How tuning scores candidates.** Each candidate is simulated from validation states and
compared with the validation data (simulation error): over 10, 25 and 50 steps for the default
`objective="discovery"`, over 100, 250 and 500 steps for `objective="forecasting"`. On noisy data
tuning can still pick a poor model; read the warnings and `model.selection.table`, and check
the model on data it has not seen (`docs/guide/selection.md`).

Use the model:
```python
C = model.coefficients()         # (6, 2): rows labelled by model.term_names, one column per state
model.coefficient("x0", "x1")    # one coefficient by name: the x1 term of the x0' equation, 2.0
model.coefficients(as_dict=True) # {"x0": {"x0": -0.1, "x1": 2.0}, "x1": {...}}: nonzero terms
model(x)                         # the learned right-hand side dx/dt on states (T, D) or (D,)
sim = model.simulate([0.5, -1.0], steps=500)   # from an initial state; row 0 is x0
sim.t, sim.x, sim.ok             # 501 times 0 ... 5.0, states (501, 2), True
fc = model.forecast(steps=100)   # continue the fitted trajectory: times 10.0 ... 10.99
sindy.save(model, "m.json"); m2 = sindy.load("m.json")
```

Other forms of `fit`: `sindy.fit(x, discrete=True)` for a map x[k+1] = f(x[k]);
`sindy.fit(y, t, lags=2)` for a delay model on partial observations (`lag_step=s` spaces the
lags s samples apart); `u=` for inputs;
`sindy.fit([x1, x2], t)` for several trajectories (`mode="independent"` gives one model per
trajectory, `model[i]`); `grid=sindy.Grid(...)` for PDE fields (`model.simulate(u0, t)` integrates the
learned PDE on periodic grids). All of these models can be saved with `sindy.save`. Building blocks: `Polynomial`,
`Fourier`, `Custom`, `lib1 + lib2`; `STLSQ`, `SR3`, `ConstrainedSR3`, `Lasso`, `Ensemble`;
`FiniteDifference`, `SmoothedFiniteDifference`, `SavitzkyGolay`. Unsupported features raise an
error that says so. A PySINDy-v2.1.0-compatible layer is in `sindy.compat.pysindy`.

## Tutorials

Seven notebooks walk through the main workflows, each with the scientific question, a short
derivation, plots against the ground truth and an honest discussion of limitations. They are
saved with their outputs, so they can be read directly on GitHub; the Colab button runs them in
the browser with nothing to install. Each also exists as a plain Python script that checks its
own results. Numbers follow the files in `examples/`; the sections below group the notebooks by
purpose.

<p align="center"><img src="examples/figures/nb_01_lorenz_attractor.png" width="720"
alt="Lorenz attractor: ground truth (left) and the SINDy model simulated from the same initial
state (right)"></p>

### Getting started

| Notebook | Colab | Script |
|---|---|---|
| [1. Discover the Lorenz equations and forecast](examples/01_lorenz.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marsgaocv/sindy/blob/main/examples/01_lorenz.ipynb) | [`01_lorenz.py`](examples/01_lorenz.py) |
| [2. One model from 100 short trajectories](examples/02_multi_trajectory.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marsgaocv/sindy/blob/main/examples/02_multi_trajectory.ipynb) | [`02_multi_trajectory.py`](examples/02_multi_trajectory.py) |

### Advanced tutorials

| Notebook | Colab | Script |
|---|---|---|
| [4. Only x observed: delay models and lag selection](examples/04_partial_lorenz.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marsgaocv/sindy/blob/main/examples/04_partial_lorenz.ipynb) | [`04_partial_lorenz.py`](examples/04_partial_lorenz.py) |
| [5. Automatic tuning on noisy data](examples/05_autotune_noisy.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marsgaocv/sindy/blob/main/examples/05_autotune_noisy.ipynb) | [`05_autotune_noisy.py`](examples/05_autotune_noisy.py) |
| [6. Burgers' PDE in strong and weak form](examples/06_burgers_pde.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marsgaocv/sindy/blob/main/examples/06_burgers_pde.ipynb) | [`06_burgers_pde.py`](examples/06_burgers_pde.py) |

### Practical usage

| Notebook | Colab | Script |
|---|---|---|
| [3. Simulate 100 models × 20 initial conditions](examples/03_all_pairs.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marsgaocv/sindy/blob/main/examples/03_all_pairs.ipynb) | [`03_all_pairs.py`](examples/03_all_pairs.py) |
| [7. Save a model, reload it, keep forecasting](examples/07_save_load_forecast.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marsgaocv/sindy/blob/main/examples/07_save_load_forecast.ipynb) | [`07_save_load_forecast.py`](examples/07_save_load_forecast.py) |

Guides: [forecasting](docs/guide/forecasting.md), [many trajectories](docs/guide/trajectories.md),
[tuning](docs/guide/selection.md), [inputs](docs/guide/controls.md),
[saving](docs/guide/saving.md), [PDEs](docs/pde.md), [variants](docs/guide/variants.md)
(constrained and weighted SR3, ensembles, parameterized libraries). More self-checking scripts:
[docs/tutorials](docs/tutorials/README.md).

## Development

How to run the tests is described in `docs/TESTING.md`, and environments and reproducibility in
`docs/reproducibility.md`. The repository also contains the development record of how the
package was built and evaluated.
