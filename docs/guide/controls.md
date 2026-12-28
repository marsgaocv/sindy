# Controls in fits and forecasts

`SINDy.fit(x, t=..., u=...)` and `forecast(x0, t=..., u=...)` accept control inputs as
samples (one row per time, interpolated by `control=`) or as a callable `u(t)`.

| `control=` / callable kind | meaning | forecast behaviour |
|---|---|---|
| `"linear"` (default) | piecewise linear between samples | exact input at every solver stage |
| `"zoh"` | zero-order hold: the latest sample at or before t | see below |
| `"cubic"` | cubic interpolating spline (≥ 4 samples) | exact input at every stage |
| callable | any `u(t) -> (n_u,)`; `sindy.interpolate_control(tu, uv, kind)` builds one | as its `kind` (zoh callables are held; others are evaluated as given) |

Controls are never extrapolated: a request outside the known range raises `ControlRangeError`.

## Zero-order hold and the integrators
A held control jumps at its sample times. How exactly a forecast respects a jump depends on the
method and on where the jumps lie relative to the forecast times `t`:

- **Adaptive methods (`LSODA`, `RK45`, `DOP853`, ...)**: the solver is restarted at every
  forecast time *and* every control sample time inside the span, with the control held at its
  interior value on each interval. Jumps anywhere are integrated to solver tolerance (tests:
  `test_nr1_zoh_callable_off_grid_adaptive_exact`, and
  `test_offgrid_zoh_jumps_nonlinear_independent_reference`, which compares against an
  independent piecewise `solve_ivp` integration).
- **`method="rk4"`** (fixed step on the forecast grid): a jump that coincides with a forecast time
  (up to rounding, e.g. `cumsum` versus `linspace` grids) is handled exactly: every stage of the step
  `[t_k, t_{k+1})` sees the value held on that step. **A jump strictly between two forecast times
  cannot be respected by a fixed step**: the step then integrates a single value (the hold
  evaluated at the step midpoint) and makes an O(h·Δu) error per jump, which is first order
  globally. The forecast emits a `RuntimeWarning` in that case. Put the jumps
  on the forecast grid (include the control sample times in `t`) or use an adaptive method.
- In a batched `rk4` forecast mixing held and continuous controls, the held members are treated
  as above and the continuous members are evaluated exactly as in their own forecasts.

Known future inputs are part of the forecast call: if the model was fitted with controls and `u`
is missing, the forecast fails with an actionable error.
