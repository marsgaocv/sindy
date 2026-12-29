"""Minimal tutorial (M3 install gate): fit a damped oscillator, inspect, simulate a new state.

Run from any directory after `pip install sindy`; needs only numpy and scipy.
"""
import numpy as np
from scipy.integrate import solve_ivp

import sindy

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])                  # x' = -0.1 x + 2 y ; y' = -2 x - 0.1 y
dt = 0.01
t = np.arange(0, 10, dt)
x = solve_ivp(lambda _t, v: A @ v, (0, t[-1]), [2.0, 0.0], t_eval=t, rtol=1e-12, atol=1e-12).y.T

model = sindy.fit(x, dt, library=sindy.Polynomial(degree=2),
                  optimizer=sindy.STLSQ(threshold=0.05),
                  differentiation=sindy.FiniteDifference(order=4), state_names=["x", "y"])
print(model)
print(model.summary())

coef_err = np.max(np.abs(model.coefficients()[1:3].T - A))
x0_new = np.array([0.5, -1.0])                               # held-out initial condition
f = model.simulate(x0_new, steps=500)                       # row 0 is x0_new
truth = solve_ivp(lambda _t, v: A @ v, (0, f.t[-1]), x0_new, t_eval=f.t, rtol=1e-12, atol=1e-12).y.T
print(f"max coefficient error {coef_err:.2e}; simulation ok={f.ok}; "
      f"max simulation error {np.max(np.abs(f.x - truth)):.2e}")
assert model.complexity == 4 and coef_err < 1e-6 and f.ok
assert np.max(np.abs(f.x - truth)) < 1e-5
print("QUICKSTART OK")
