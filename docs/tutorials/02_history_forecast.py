"""Tutorial 02: history path. A damped oscillator observed in x only.

Run: PYTHONPATH=src python docs/tutorials/02_history_forecast.py

Only the position x is measured, so a state model on (x, v) cannot be fitted. A linear system
of dimension n observed in one coordinate obeys an exact linear recursion in n delays
(Cayley-Hamilton). For the damped oscillator x'' + 2 zeta w x' + w^2 x = 0 sampled every dt:

    x[k+1] = a x[k] + b x[k-1],  a = 2 exp(-zeta w dt) cos(w_d dt),  b = -exp(-2 zeta w dt)

with w_d = w sqrt(1 - zeta^2). `HistoryModel(lags=2)` fits this map on causal delay
coordinates [y_k, y_{k-1}] and forecasts from the last 2 observations.
"""
import numpy as np

import sindy

ZETA, W, dt = 0.05, 2.0, 0.05
WD = W * np.sqrt(1 - ZETA**2)


def position(t, x0=1.0, v0=0.0):
    """Exact solution x(t) of the underdamped oscillator."""
    s = ZETA * W
    return np.exp(-s * t) * (x0 * np.cos(WD * t) + (v0 + s * x0) / WD * np.sin(WD * t))


t = dt * np.arange(600)
y = position(t)[:, None]                               # (T, 1): x only
train, future = y[:400], y[400:]                       # forecast the last 200 samples

a_true = 2 * np.exp(-ZETA * W * dt) * np.cos(WD * dt)
b_true = -np.exp(-2 * ZETA * W * dt)

# 1. lags=2: exact delay recursion. Default library Polynomial(2) and STLSQ(threshold=0.1):
#    on clean data the constant and quadratic delay terms are thresholded away.
hist = sindy.HistoryModel(lags=2)
hist.fit(train, dt=dt, feature_names=["x"])
print(hist.summary())
print()
window = train[-2:]                                    # last 2 observations, oldest first
pred = hist.forecast(window, steps=len(future))     # times dt, 2 dt, ... after the window
err2 = np.abs(pred.states - future).max()
c = dict(zip(hist.term_names, hist.coefficients[:, 0]))
print(f"lags=2: a = {c['x[k]']:.6f} (true {a_true:.6f}), "
      f"b = {c['x[k-1]']:.6f} (true {b_true:.6f})")
print(f"lags=2: max |forecast - truth| over {len(future)} steps = {err2:.2e}")

# 2. lags=1: x[k+1] = c x[k] cannot oscillate; the forecast decays monotonically.
hist1 = sindy.HistoryModel(lags=1)
hist1.fit(train, dt=dt, feature_names=["x"])
pred1 = hist1.forecast(train[-1:], steps=len(future))
err1 = np.abs(pred1.states - future).max()
print(f"lags=1: {hist1.equations()}; max |forecast - truth| = {err1:.2e}")

# 3. Checks.
names = hist.term_names
active = [names[p] for p in np.flatnonzero(hist.coefficients[:, 0])]
print("active delay terms:", active)
assert active == ["x[k]", "x[k-1]"], active
assert abs(hist.coefficients[names.index("x[k]"), 0] - a_true) < 1e-8
assert abs(hist.coefficients[names.index("x[k-1]"), 0] - b_true) < 1e-8
assert pred.status.ok and np.isclose(pred.t[0], dt)    # future samples only
assert err2 < 1e-6, err2
assert err1 > 100 * err2 and err1 > 0.05, (err1, err2)
print("02_history_forecast: all checks passed")
