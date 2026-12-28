"""Tutorial 01: state path. Fit Lorenz, print the equations, forecast from a new state.

Run: PYTHONPATH=src python docs/tutorials/01_state_forecast.py

The state path integrates the fitted right-hand side from a full initial state x0
(`model.forecast(x0, steps=...)`). The forecast holds future samples only: the first row is one
step dt after x0.
"""
import numpy as np
from scipy.integrate import solve_ivp

import sindy

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0


def lorenz(t, s):
    x, y, z = s
    return [SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z]


def integrate(x0, n, dt):
    """n samples x0, x(dt), ... of the true system (tight tolerances: our reference truth)."""
    t = dt * np.arange(n)
    return solve_ivp(lorenz, (0.0, t[-1]), x0, t_eval=t, method="DOP853",
                     rtol=1e-12, atol=1e-12).y.T


dt = 0.002
X = integrate([-8.0, 8.0, 27.0], 5000, dt)            # 10 time units of clean training data

# 1. Fit with the one-call convenience (defaults: Polynomial(2), STLSQ(threshold=0.1),
#    second-order FiniteDifference). Feature names make the equations readable.
model = sindy.fit(X, dt=dt, feature_names=["x", "y", "z"])
model.print()
print()
print(model.summary())
print()

# 2. Forecast from a held-out initial condition (never seen in training) and compare with the
#    true trajectory integrated from the same state.
x0 = np.array([5.0, -3.0, 20.0])
steps = 250                                            # 0.5 time units (~0.45 Lyapunov times)
pred = model.forecast(x0, steps=steps)
truth = integrate(x0, steps + 1, dt)[1:]               # future samples only, like the forecast
err = np.abs(pred.states - truth).max() / np.abs(truth).max()
print(f"forecast status: ok={pred.status.ok}, {pred.status.n_valid} valid samples, "
      f"t = {pred.t[0]:.3f} ... {pred.t[-1]:.3f}")
print(f"max relative forecast error over {steps} steps: {err:.2e}")

# 3. Checks of the claims above.
true_coef = {  # (equation, term) -> value
    ("x", "x"): -SIGMA, ("x", "y"): SIGMA,
    ("y", "x"): RHO, ("y", "y"): -1.0, ("y", "x z"): -1.0,
    ("z", "z"): -BETA, ("z", "x y"): 1.0,
}
names = model.term_names
support = {(eq, names[p]) for p, j in zip(*np.nonzero(model.coefficients))
           for eq in [model.feature_names[j]]}
assert support == set(true_coef), f"support {sorted(support)} != truth"
for (eq, term), value in true_coef.items():
    got = model.coefficients[names.index(term), model.feature_names.index(eq)]
    assert abs(got - value) < 1e-2 * abs(value), (eq, term, got, value)
assert pred.status.ok and pred.states.shape == (steps, 3)
assert np.isclose(pred.t[0], dt)                       # future samples only
assert err < 1e-2, err
print("01_state_forecast: all checks passed")
