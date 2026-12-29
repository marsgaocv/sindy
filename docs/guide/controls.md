# Controls in fits, simulations and forecasts

`sindy.fit(x, t, u=U)` fits a model whose library acts on `[x, u]`; `U` has one row per sample
of `x`. `model.simulate(x0, t, u=...)` and `model.forecast(steps=N, u=...)` take the known
inputs as samples (one row per output time, interpolated by `u_interp=`) or as a callable
`u(t)`. For `forecast`, sampled `u` has `steps + 1` rows: the last observation time and each
forecast time.

```python
import numpy as np
from scipy.integrate import solve_ivp
import sindy

dt = 0.01
t = np.arange(0, 20, dt)
force = lambda s: np.array([np.sin(0.7 * s)])          # known input u(t)
x = solve_ivp(lambda s, v: [v[1], -v[0] - 0.2 * v[1] + force(s)[0]], (0, t[-1]), [1.0, 0.0],
              t_eval=t, rtol=1e-12, atol=1e-12).y.T
U = np.sin(0.7 * t)[:, None]

model = sindy.fit(x, t, u=U, optimizer=sindy.STLSQ(threshold=0.05),
                  differentiation=sindy.FiniteDifference(order=4))
print(model)                     # x1' = -1.000 x0 + -0.200 x1 +  1.000 u0

tf = np.arange(0, 5, dt)
s1 = model.simulate([0.0, 1.0], tf, u=np.sin(0.7 * tf)[:, None])      # samples, linear
s2 = model.simulate([0.0, 1.0], tf, u=force)                          # callable
tu = np.arange(0, 5.5, 0.5)                                           # held every 0.5
held = sindy.controls.interpolate(tu, np.sin(0.7 * tu)[:, None], "zoh")
s3 = model.simulate([0.0, 1.0], tf, u=held, method="rk4")             # jumps on the grid
fc = model.forecast(steps=100, u=force)          # continue the fitted trajectory
assert s1.ok and s2.ok and s3.ok and fc.ok
```

| `u_interp=` / callable kind | meaning | simulation behaviour |
|---|---|---|
| `"linear"` (default) | piecewise linear between samples | exact input at every solver stage |
| `"zoh"` | zero-order hold: the latest sample at or before t | see below |
| `"cubic"` | cubic interpolating spline (≥ 4 samples) | exact input at every stage |
| callable | any `u(t) -> (n_u,)`; `sindy.controls.interpolate(tu, uv, kind)` builds one | as its `kind` (zoh callables are held; others are evaluated as given) |

Inputs are never extrapolated: a request outside the known range raises
`sindy.controls.ControlRangeError`.

```python
try:
    model.simulate([0.0, 1.0], np.arange(0, 6, dt), u=held)    # held covers [0, 5] only
except sindy.controls.ControlRangeError as e:
    print(e)                     # control requested at t=5.005, outside the known range [0, 5] ...
```

## Zero-order hold and the integrators
A held control jumps at its sample times. How exactly a simulation respects a jump depends on the
method and on where the jumps lie relative to the output times `t`:

- **Adaptive methods (`LSODA`, `RK45`, `DOP853`, ...)**: the solver is restarted at every
  output time *and* every control sample time inside the span, with the control held at its
  interior value on each interval. Jumps anywhere are integrated to solver tolerance (tests:
  `test_nr1_zoh_callable_off_grid_adaptive_exact`, and
  `test_offgrid_zoh_jumps_nonlinear_independent_reference`, which compares against an
  independent piecewise `solve_ivp` integration).
- **`method="rk4"`** (fixed step on the output grid): a jump that coincides with an output time
  (up to rounding, e.g. `cumsum` versus `linspace` grids) is handled exactly: every stage of the step
  `[t_k, t_{k+1})` sees the value held on that step. **A jump strictly between two output times
  cannot be respected by a fixed step**: the step then integrates a single value (the hold
  evaluated at the step midpoint) and makes an O(h·Δu) error per jump, which is first order
  globally. The simulation emits a `RuntimeWarning` in that case. Put the jumps
  on the output grid (include the control sample times in `t`) or use an adaptive method.
- In a batched `rk4` simulation mixing held and continuous controls, the held members are treated
  as above and the continuous members are evaluated exactly as in their own simulations.

Known inputs are part of the `simulate` / `forecast` call: if the model was fitted with
controls and `u` is missing, the call raises a `ValueError` saying so. Discrete and delay models
take one input row per step (see `docs/guide/forecasting.md`).
