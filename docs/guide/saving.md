# Saving and loading models

Runnable example: `examples/07_save_load_forecast.py` (save, reload in a fresh process, keep
forecasting).

```python
import numpy as np
from scipy.integrate import solve_ivp
import sindy

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
dt = 0.01
t = np.arange(0, 10, dt)
x = solve_ivp(lambda _, v: A @ v, (0, t[-1]), [2.0, 0.0], t_eval=t, rtol=1e-12, atol=1e-12).y.T

model = sindy.fit(x, dt)
sindy.save(model, "oscillator.json")             # returns the path
again = sindy.load("oscillator.json")
assert np.array_equal(again.coefficients(), model.coefficients())
assert np.array_equal(again.forecast(steps=50).x, model.forecast(steps=50).x)
```

## What is stored
The file is plain JSON (`"format": "sindy-model"`, with a format version). It holds:

- the coefficients, the support, the terms and their names, the state and input names;
- the library, optimizer and differentiation settings (their parameters, not their code);
- the time step and time unit, the model kind (continuous, discrete or delay) and the mode;
- the solver status;
- the last observed state and time of each training trajectory, so that `forecast(steps=N)`
  continues the training data after loading without the data itself.

The training data and the tuning report (`model.selection`) are not stored. A loaded model
prints, simulates and forecasts exactly as the original (bit for bit in the tests and in
example 7).

## Custom libraries and smoothers
A `Custom` library (or any library or differentiation built from your own Python functions)
cannot be written to JSON. Saving such a model stores only the term names. To load it, pass
the same object again:

```python
lib = sindy.Polynomial(1) + sindy.Custom([np.sin], names=["sin({})"])
custom = sindy.fit(x, dt, library=lib)
sindy.save(custom, "custom.json")
back = sindy.load("custom.json", library=lib)    # load("custom.json") alone raises an error
assert np.array_equal(back.coefficients(), custom.coefficients())
```

`load(path, differentiation=...)` does the same for a custom differentiation. Pass exactly
the library you fitted with: `save` warns when the model has a custom library, and stores the
library's values on a fixed probe input; `load(library=...)` recomputes them and raises an
error if the library you pass computes different features, even when its term names match.
Files saved before this check existed are loaded without it.

## Delay and PDE models
Delay models (fitted with `lags=`, including `lag_step=`) and PDE models (fitted with `grid=`)
are saved the same way. A delay model file also stores the number of lags, the lag spacing, the
window convention (newest sample first) and the last window of each training trajectory, so
`forecast(steps=N)` continues after loading. A PDE model file stores the grid (coordinates,
periodic flags, axis names) and the PDE library with its spatial derivative settings, so the
loaded model predicts and simulates exactly as the original:

```python
delay = sindy.fit(x[:, :1], dt, lags=4, lag_step=5)   # observe only the first variable
sindy.save(delay, "delay.json")
assert np.array_equal(sindy.load("delay.json").forecast(steps=50).x,
                      delay.forecast(steps=50).x)

xs = np.linspace(0, 2 * np.pi, 64, endpoint=False)    # heat equation u_t = 0.1 u_xx
ts = np.arange(0, 2, 0.01)
u = (np.exp(-0.1 * ts)[:, None] * np.sin(xs) + np.exp(-0.4 * ts)[:, None] * np.cos(2 * xs))
pde = sindy.fit(u[..., None], ts, grid=sindy.Grid(xs, periodic=True),
                optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-5))
sindy.save(pde, "heat.json")
again = sindy.load("heat.json")
assert np.array_equal(again.simulate(u[0, :, None], ts).x, pde.simulate(u[0, :, None], ts).x)
```

A PDE library built on your own functions follows the custom-library rule above: pass it back
with `load(path, library=...)`, and it is checked on a small probe field.

## What cannot be saved
The direct forecaster and the baselines raise `NotImplementedError` when saved. For these,
keep the code that fits them. The tuning report is never saved; save
`model.selection.as_dict()` with `json` if you need it. Files written by earlier versions of
the package (format versions 1 and 2) still load. Ordinary continuous and discrete models are
still written as version 2, so older versions of the package can read them; delay and PDE models
need version 3.
