"""Tutorial 03: context path. Identify on a context, then forecast `horizon` steps after it.

Run: PYTHONPATH=src python docs/tutorials/03_context_forecast.py

`sindy.fit(context, dt).forecast(steps=horizon)` identifies a model on the context and
forecasts the `horizon` samples after the context's last sample. With several contexts and
mode="independent", each context gets its own model (nothing is shared). With
`autotune=True, objective="forecasting"` the settings are selected on the context itself
(context-internal validation only); the selection report is `model.selection`.
`sindy.forecasting.forecast` is the same pipeline in one call that also reports per-stage
latency.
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


# 1. One context, frozen defaults (nothing is selected on the data). The default library
#    Polynomial(2) cannot represent the cubic term x^2 v of Van der Pol, so the identified
#    model is wrong and the forecast is poor.
model = sindy.fit(contexts[0], dt)
one = model.forecast(steps=horizon)
print("identified on context 0:")
print(model)
print(f"forecast t = {one.t[0]:.2f} ... {one.t[-1]:.2f} (absolute: context ends at "
      f"t = {(T - 1) * dt:.2f}); ok = {one.ok}; NRMSE = {nrmse(one.x, truths[0]):.2e}")

# 2. A batch of independent contexts: one model per context (mode="independent"),
#    per-member status. Frozen settings are whatever components you pass; here a cubic library.
cubic = sindy.Polynomial(3)
models = sindy.fit(contexts, dt, library=cubic, mode="independent")
batch = models.forecast(steps=horizon)                  # continues every context
errs = [nrmse(batch.x[i], truths[i]) for i in range(len(batch))]
print(f"batch: {len(models)} models, states {batch.x.shape}, ok = {batch.ok}, "
      f"NRMSE per context = {[f'{e:.1e}' for e in errs]}")

# 3. autotune=True, objective="forecasting": context-internal selection (chronological
#    train | gap | valid split of the context, rollout criterion). refit="all" refits the
#    chosen settings on the whole context, gap included. The validation block (125 samples)
#    cannot hold the default forecasting horizons of 250 and 500 steps with 20 rollout
#    origins, so only the 100-step horizon is scored; the dropped horizons are listed in `sel.checks` (and raised
#    as a UserWarning).
tuned_model = sindy.fit(contexts[0], dt, autotune=True, objective="forecasting",
                        tuning=sindy.select.Options(refit="all"))
tuned = tuned_model.forecast(steps=horizon)
sel = tuned_model.selection
print(f"autotune: fallback = {sel.fallback}, {sel.n_fits} fits (incl. stability bootstrap "
      f"refits), NRMSE = {nrmse(tuned.x, truths[0]):.2e}")
print("\n".join(sel.summary_lines()))
print(tuned_model)

# 4. A context too short for a reliable split falls back to the frozen defaults and says why.
short = sindy.fit(contexts[0][:25], dt, autotune=True, objective="forecasting")
print(f"short context: fallback = {short.selection.fallback}; "
      f"message: {short.selection.warnings[0]}")

# 5. The one-call form reports the latency of fit, tuning and rollout. It returns the same
#    forecasts as steps 1 and 3.
timed = sindy.forecasting.forecast(contexts[0], horizon=horizon, dt=dt)
timed_tuned = sindy.forecasting.forecast(contexts[0], horizon=horizon, dt=dt, tune=True)
print("latency [s]:", {k: round(v, 4) for k, v in timed.latency.as_dict().items()})
print("latency, tuned [s]:", {k: round(v, 4) for k, v in timed_tuned.latency.as_dict().items()})

# 6. Checks.
assert one.ok and np.isclose(one.t[0], T * dt) and one.x.shape == (horizon, 2)
assert nrmse(one.x, truths[0]) > 0.1                       # degree 2 misses x^2 v
assert batch.ok and batch.x.shape == (3, horizon, 2) and max(errs) < 1e-3
loop0 = sindy.fit(contexts[0], dt, library=cubic).forecast(steps=horizon)
np.testing.assert_array_equal(batch.x[0], loop0.x)          # batch = loop over contexts
np.testing.assert_array_equal(models[0].coefficients(),
                              sindy.fit(contexts[0], dt, library=cubic).coefficients())
assert not sel.fallback and nrmse(tuned.x, truths[0]) < 1e-3   # selection found degree 3
assert sel.chosen_config["library"]["degree"] == 3
assert any("horizons [250, 500]" in c for c in sel.checks)
assert short.selection.fallback and short.selection.warnings
np.testing.assert_allclose(timed.states, one.x, rtol=0, atol=1e-10)
np.testing.assert_allclose(timed_tuned.states, tuned.x, rtol=0, atol=1e-10)
lat = timed.latency
assert lat.fit > 0 and lat.tune == 0 and lat.rollout > 0
assert np.isclose(lat.total, lat.fit + lat.tune + lat.rollout)
assert timed_tuned.tuned and timed_tuned.latency.tune > 0 and timed_tuned.latency.fit == 0
print("03_context_forecast: all checks passed")
