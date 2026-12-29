"""Tutorial 06: a forced system with a known input u; simulations with known future controls.

Run: PYTHONPATH=src python docs/tutorials/06_controls.py

Forced damped oscillator  x' = v,  v' = -x - 0.2 v + u.  Fit with `u=` (samples at the state
times; the library acts on [x, v, u]). A simulation needs the future controls: as samples on the
output times, interpolated by `u_interp="linear"` (default), `"zoh"` (zero-order hold) or
`"cubic"`, or as a callable u(t). Controls are never extrapolated.
"""
import numpy as np
from scipy.integrate import solve_ivp

import sindy

dt = 0.01


def true_rhs(u_of_t):
    return lambda t, s: [s[1], -s[0] - 0.2 * s[1] + u_of_t(t)]


def integrate(x0, t, u_of_t, **kw):
    return solve_ivp(true_rhs(u_of_t), (t[0], t[-1]), x0, t_eval=t, method="DOP853",
                     rtol=1e-12, atol=1e-12, **kw).y.T


# Training: 20 time units excited by a sum of sines.
t_train = dt * np.arange(2000)
u_train_fn = lambda t: 0.8 * np.sin(1.3 * t) + 0.5 * np.cos(0.4 * t)
x_train = integrate([1.0, 0.0], t_train, u_train_fn)
model = sindy.fit(x_train, t_train, u=u_train_fn(t_train)[:, None],
                  state_names=["x", "v"], control_names=["u"])
print(model)

x0 = np.array([0.3, -0.5])
t_f = dt * np.arange(301)                       # t_f[0] is the time of x0; 3 time units

# Simulations from a new initial state x0; row 0 of each result is x0 itself.
# 1. Linear interpolation of control samples on the forecast grid (smooth input).
u_smooth = lambda t: np.sin(2.0 * t)
pred_lin = model.simulate(x0, t_f, u=u_smooth(t_f)[:, None], u_interp="linear")
err_lin = np.abs(pred_lin.x - integrate(x0, t_f, u_smooth)).max()

# 2. Zero-order hold: a step input that switches at t = 1.0 and t = 2.0 (on the grid).
steps_u = np.where(t_f < 1.0, 0.0, np.where(t_f < 2.0, 1.0, -0.5))
hold = lambda t: 0.0 if t < 1.0 else (1.0 if t < 2.0 else -0.5)
pred_zoh = model.simulate(x0, t_f, u=steps_u[:, None], u_interp="zoh")
pieces, state = [x0[None]], x0                  # reference: integrate each constant piece
for a, b in ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0)):
    tt = t_f[(t_f >= a - 1e-9) & (t_f <= b + 1e-9)]
    seg = integrate(state, tt, lambda t, val=hold(a): val)
    pieces.append(seg[1:])
    state = seg[-1]
truth_zoh = np.vstack(pieces)
err_zoh = np.abs(pred_zoh.x - truth_zoh).max()

# 3. A callable control u(t), e.g. a known feedback-free schedule; built here from samples by
#    sindy.controls.interpolate (any callable u(t) -> (n_u,) works).
u_call = sindy.controls.interpolate(t_f, np.cos(1.5 * t_f), kind="cubic")
pred_call = model.simulate(x0, t_f, u=u_call)
err_call = np.abs(pred_call.x - integrate(x0, t_f, lambda t: np.cos(1.5 * t))).max()

print(f"max |simulation - truth|: linear {err_lin:.1e}, zoh {err_zoh:.1e}, "
      f"callable (cubic) {err_call:.1e}")

# 4. Missing or out-of-range future controls are errors, not silent extrapolation.
missing_raises = range_raises = False
try:
    model.simulate(x0, steps=100)
except ValueError as e:
    print("without u:", e)
    missing_raises = True
try:
    short_u = sindy.controls.interpolate(t_f[:101], u_smooth(t_f[:101]))  # known up to t=1
    model.simulate(x0, t_f, u=short_u)
except sindy.controls.ControlRangeError as e:
    print("beyond the known controls:", e)
    range_raises = True

# 5. Checks.
coef = model.coefficients()
c = dict(zip(model.term_names, coef[:, 1]))
assert set(np.array(model.term_names)[coef[:, 1] != 0]) == {"x", "v", "u"}
assert abs(c["x"] + 1) < 1e-3 and abs(c["v"] + 0.2) < 1e-3 and abs(c["u"] - 1) < 1e-3
assert err_lin < 1e-3 and err_zoh < 1e-3 and err_call < 1e-3, (err_lin, err_zoh, err_call)
assert missing_raises and range_raises
print("06_controls: all checks passed")
