"""Tutorial 03: context path. Identify on a context, then forecast `horizon` steps after it.

Run: PYTHONPATH=src python docs/tutorials/03_context_forecast.py

`sindy.forecast(context, horizon, dt=...)` fits a model on each context ALONE (nothing is
shared between contexts) and forecasts the `horizon` samples after the context's last sample.
The result carries the identified model, the rollout status, the latency of fit, tuning and
rollout, and with `tune=True` the selection report (context-internal validation only).
"""
import numpy as np

import sindy

dt, horizon = 0.02, 64


def van_der_pol(x0, n, mu=1.0):
    """Reference trajectory of Van der Pol (x' = v, v' = mu (1 - x^2) v - x)."""
    from scipy.integrate import solve_ivp
    t = dt * np.arange(n)
    f = lambda _, s: [s[1], mu * (1 - s[0] ** 2) * s[1] - s[0]]
    return solve_ivp(f, (0, t[-1]), x0, t_eval=t, method="DOP853", rtol=1e-12, atol=1e-12).y.T


T = 500                                                 # 10 time units of context
full = [van_der_pol(x0, T + horizon) for x0 in ([2.0, 0.0], [0.5, 1.0], [-1.0, -2.0])]
contexts = [f[:T] for f in full]
truths = [f[T:] for f in full]


def nrmse(pred, truth):
    return float(np.sqrt(np.mean((pred - truth) ** 2)) / truth.std())


# 1. One context, frozen defaults (tune=False: nothing is selected on the data). The default
#    library Polynomial(2) cannot represent the cubic term x^2 v of Van der Pol, so the
#    identified model is wrong and the forecast is poor.
one = sindy.forecast(contexts[0], horizon=horizon, dt=dt)
print("identified on context 0:")
one.model.print()
print(f"forecast t = {one.t[0]:.2f} ... {one.t[-1]:.2f} (absolute: context ends at "
      f"t = {(T - 1) * dt:.2f}); ok = {one.ok}; NRMSE = {nrmse(one.states, truths[0]):.2e}")
print("latency [s]:", {k: round(v, 4) for k, v in one.latency.as_dict().items()})

# 2. A batch of independent contexts: one model per context, per-member status and latency.
#    Frozen settings are whatever components you pass; here a cubic library.
cubic = sindy.Polynomial(3)
batch = sindy.forecast(contexts, horizon=horizon, dt=dt, library=cubic)
errs = [nrmse(batch.states[i], truths[i]) for i in range(len(batch))]
print(f"batch: states {batch.states.shape}, ok = {batch.ok}, "
      f"NRMSE per context = {[f'{e:.1e}' for e in errs]}")

# 3. tune=True: context-internal selection (chronological train | gap | valid split of the
#    context, rollout criterion, refit on the whole context).
tuned = sindy.forecast(contexts[0], horizon=horizon, dt=dt, tune=True)
print(f"tune=True: tuned = {tuned.tuned}, fallback = {tuned.fallback}, "
      f"{tuned.selection.n_fits} fits (incl. stability bootstrap refits), "
      f"NRMSE = {nrmse(tuned.states, truths[0]):.2e}")
print("latency [s]:", {k: round(v, 4) for k, v in tuned.latency.as_dict().items()})
print("\n".join(tuned.selection.summary_lines()))
tuned.model.print()

# 4. A context too short for a reliable split falls back to the frozen defaults and says why.
short = sindy.forecast(contexts[0][:25], horizon=8, dt=dt, tune=True)
print(f"short context: fallback = {short.fallback}; message: {short.message}")

# 5. Checks.
assert one.ok and np.isclose(one.t[0], T * dt) and one.states.shape == (horizon, 2)
assert nrmse(one.states, truths[0]) > 0.1                  # degree 2 misses x^2 v
assert batch.ok and batch.states.shape == (3, horizon, 2) and max(errs) < 1e-3
loop0 = sindy.forecast(contexts[0], horizon=horizon, dt=dt, library=cubic)
np.testing.assert_array_equal(batch.states[0], loop0.states)  # batch = loop over contexts
lat = one.latency
assert lat.fit > 0 and lat.tune == 0 and lat.rollout > 0
assert np.isclose(lat.total, lat.fit + lat.tune + lat.rollout)
assert tuned.tuned and not tuned.fallback and tuned.latency.tune > 0 and tuned.latency.fit == 0
assert nrmse(tuned.states, truths[0]) < 1e-3              # selection found degree 3
assert tuned.selection.chosen_config["library"]["degree"] == 3
assert short.fallback and not short.tuned and short.message
print("03_context_forecast: all checks passed")
