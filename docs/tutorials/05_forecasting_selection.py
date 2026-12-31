"""Tutorial 05: validation-based selection for forecasting (objective="forecasting").

Run: PYTHONPATH=src python docs/tutorials/05_forecasting_selection.py

A damped Duffing oscillator  x' = v,  v' = -x - x^3 - 0.1 v  observed with 1 % noise on one
trajectory. objective="forecasting" scores every candidate of the pool by its simulation error
on a chronologically later validation block (horizons 100, 250, 500 steps by default; failed
rollouts are charged the maximum error) and takes the simplest candidate within the 5 %
tolerance of the best. Here the validation block has 250 samples, so the 250- and 500-step
horizons do not fit: they are dropped and the report says so in `model.selection.checks`
(also raised as a UserWarning). objective="discovery" uses the same simulation error over
short horizons (10, 25, 50 steps). We then forecast 150 steps past the end of the data (never
seen by fitting or selection) and compare with the clean integrated truth, the default fit,
the discovery-selected fit and two baselines (persistence and a linear AR model).
"""
import numpy as np
from scipy.integrate import solve_ivp

import sindy

dt, N, H = 0.02, 1000, 150


def duffing(t, s):
    return [s[1], -s[0] - s[0] ** 3 - 0.1 * s[1]]


t = dt * np.arange(N + H)
x = solve_ivp(duffing, (0, t[-1]), [2.0, 0.0], t_eval=t, method="DOP853",
              rtol=1e-12, atol=1e-12).y.T
rng = np.random.default_rng(1)
obs = x[:N] + 0.01 * x[:N].std(axis=0) * rng.standard_normal((N, 2))   # what we observe
truth = x[N:]                                                          # held-out future
names = ["x", "v"]


def nrmse(pred):
    return float(np.sqrt(np.mean((pred - truth) ** 2)) / truth.std())


# Pool axes: degree=[2, 3] instead of the autotune default (1, 2, 3) keeps the tutorial fast.
default = sindy.fit(obs, dt, state_names=names)
fore = sindy.fit(obs, dt, state_names=names, objective="forecasting", autotune=True,
                 library=sindy.Polynomial(degree=[2, 3]))
disc = sindy.fit(obs, dt, state_names=names, objective="discovery", autotune=True,
                 library=sindy.Polynomial(degree=[2, 3]))
print(fore.summary())
print()

# model.forecast continues the fitted data from its last (noisy) observation; baselines start
# from their last observation window.
errors = {
    "default fit": nrmse(default.forecast(steps=H).x),
    "objective='forecasting'": nrmse(fore.forecast(steps=H).x),
    "objective='discovery'": nrmse(disc.forecast(steps=H).x),
    "Persistence": nrmse(sindy.baselines.Persistence().fit(obs, dt=dt)
                         .forecast(obs[-1:], steps=H).states),
    "LinearAR(order=4)": nrmse(sindy.baselines.LinearAR(order=4).fit(obs, dt=dt)
                               .forecast(obs[-4:], steps=H).states),
}
for label, m in (("default fit", default), ("objective='forecasting'", fore),
                 ("objective='discovery'", disc)):
    print(f"{label:>24}: {m.equations()}")
print(f"\nNRMSE over {H} held-out steps (vs. clean truth):")
for k, v in errors.items():
    print(f"{k:>24}: {v:.3f}")

# Checks.
rep = fore.selection
assert rep.objective == "forecasting" and rep.criterion == "rollout" and rep.rule == "tolerance"
damping = fore.coefficients()[fore.term_names.index("v"), 1]
assert abs(damping + 0.1) < 0.02, damping            # forecasting selection keeps the damping
assert errors["objective='forecasting'"] < 0.05
assert errors["default fit"] > 0.5                   # degree 2 cannot represent x^3
best_baseline = min(errors["Persistence"], errors["LinearAR(order=4)"])
assert errors["objective='forecasting'"] < best_baseline / 10
assert any("horizons [250, 500]" in c for c in rep.checks)   # reduced to fit the data
# Discovery tuning (simulation error over 10/25/50 steps) also keeps the damping term here and
# forecasts as well as the forecasting pick.
assert disc.selection.criterion == "rollout"
assert abs(disc.coefficients()[disc.term_names.index("v"), 1] + 0.1) < 0.02
assert errors["objective='discovery'"] < 0.05
print("05_forecasting_selection: all checks passed")
