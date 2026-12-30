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
- the time step and time unit, the model kind (continuous or discrete) and the mode;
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

## What cannot be saved yet
Each of these raises `NotImplementedError` when saved:

- delay models (`lags=`), the direct forecaster and the baselines;
- PDE models (fitted with `grid=`).

For these, keep the code that fits them, or keep `model.settings` and refit with
`sindy.fit(data, dt, **settings)`. The tuning
report is never saved; save `model.selection.as_dict()` with `json` if you need it.
