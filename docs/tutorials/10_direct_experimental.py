"""Tutorial 10 (EXPERIMENTAL): direct multi-step forecasting vs. recursive rollout.

Run: PYTHONPATH=src python docs/tutorials/10_direct_experimental.py

`sindy.forecasting.DirectForecaster(horizons, lags)` fits one sparse regression per horizon h
on the same delay features as the delay model `sindy.fit(y, dt, lags=L)`:
y[k+h] = Θ(y[k], ..., y[k-L+1]) Ξ_h.  The recursive alternative iterates the one-step map h
times. DirectForecaster is experimental: it emits an
`ExperimentalWarning` on first use, has no controls, and its comparison with recursive rollout
at equal budgets is an open question of the M6 pilot. This script shows one case; it does not
establish which approach is better in general.
"""
import warnings

import numpy as np

import sindy

ZETA, W, dt = 0.05, 2.0, 0.05
WD = W * np.sqrt(1 - ZETA**2)
t = dt * np.arange(800)
s = ZETA * W
y = (np.exp(-s * t) * (np.cos(WD * t) + s / WD * np.sin(WD * t)))[:, None]   # x only
rng = np.random.default_rng(0)
obs = y + 0.01 * rng.standard_normal(y.shape)        # 1 % noise (amplitude ~1)
train, future = obs[:600], y[600:632]                # forecast 32 steps; clean truth

# 1. The experimental warning (shown once per process).
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    direct = sindy.forecasting.DirectForecaster(horizons=range(1, 33), lags=2)
experimental = [w for w in caught if issubclass(w.category, sindy.forecasting.ExperimentalWarning)]
print("warning:", experimental[0].message if experimental else None)
direct.fit(train, dt=dt, feature_names=["x"])
print(direct.summary().splitlines()[0])

# 2. Recursive rollout of the one-step delay map, same lags, library and data.
hist = sindy.fit(train, dt, lags=2, state_names=["x"])
window = train[-2:]
p_dir = direct.forecast(window)                      # every fitted horizon h = 1..32
p_rec = hist.forecast(steps=32)                      # continues train from its last 2 samples
e_dir = np.abs(p_dir.states - future)[:, 0]
e_rec = np.abs(p_rec.x - future)[:, 0]
print(f"{'h':>3} {'|direct - truth|':>17} {'|recursive - truth|':>20}")
for h in (1, 4, 8, 16, 32):
    print(f"{h:>3} {e_dir[h - 1]:>17.2e} {e_rec[h - 1]:>20.2e}")
print("one-step maps: direct h=1", direct.equations(1), "| recursive", hist.equations())

# 3. Checks: only what this script shows.
assert len(experimental) == 1                         # warned once, on first use
np.testing.assert_allclose(direct.coefficients[1], hist.coefficients())  # h=1: the delay model
assert p_dir.states.shape == (32, 1) and np.allclose(p_dir.t, dt * np.arange(1, 33))
assert p_dir.status.ok and p_rec.ok
assert e_dir.max() < 0.3 and e_rec.max() < 0.3        # both track the decaying oscillation
print("10_direct_experimental: all checks passed")
