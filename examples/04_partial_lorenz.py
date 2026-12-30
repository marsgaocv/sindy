"""Partially observed Lorenz: only x(t) is measured.

I want a data-driven forecaster for x alone. I fit a delay (time-lag) SINDy model and let the
package choose the number of lags (lags="auto"), then forecast x from many held-out stretches
of observations and compare with ground truth and with simple baselines (persistence, linear
autoregression), to find out how far ahead the forecast is actually useful.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import sindy
import sindy.baselines

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---- ground truth: Lorenz-63, sampled every dt; we only keep x --------------------------------
dt, N_TRAIN, N_TOTAL = 0.01, 4000, 7000
LYAP = 1 / 0.906                                    # Lyapunov time of Lorenz-63 (time units)


def lorenz(_, s, sigma=10.0, rho=28.0, beta=8 / 3):
    return [sigma * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - beta * s[2]]


t = dt * np.arange(N_TOTAL)
X = solve_ivp(lorenz, (0, t[-1]), [-8.0, 7.0, 27.0], t_eval=t, method="DOP853",
              rtol=1e-12, atol=1e-12).y.T
x_obs = X[:, :1]                                    # (T, 1): only x is measured
train = x_obs[:N_TRAIN]                             # everything after this is held out

# ---- fit: delay model, number of lags chosen automatically ------------------------------------
# [sindy]
model = sindy.fit(train, dt, lags="auto", state_names=["x"])
print(model.summary())
L = model.lags
# [/sindy]

# Why this L: the selection table holds the validation rollout error of each candidate.
print(f"\nlags='auto' chose L = {L}. Validation rollout error per candidate "
      f"(criterion '{model.selection.criterion}', rule '{model.selection.rule}'):")
for row in model.selection.table:
    cfg = model.selection.pool[row["index"]]
    print(f"  L={cfg['lags']}: rollout {row['rollout']:.3f}, {row['n_terms']} terms")

# A richer variant found by trial and error (see docs/reviews/M8c_USABILITY_REPORT.md): cubic library, tiny threshold.
# Expected: sindy.fit warns that this model diverges in a long rollout over the validation block
# (validation scored only 10-50 step rollouts); the held-out comparison below shows it.
# [sindy]
rich = sindy.fit(train, dt, lags="auto", state_names=["x"],
                 library=sindy.Polynomial(degree=3), optimizer=sindy.STLSQ(threshold=1e-4))
# [/sindy]
print(f"\nrich variant: L = {rich.lags}, {rich.complexity} active terms")

# ---- baselines -----------------------------------------------------------------------------
# [sindy]
persist = sindy.baselines.Persistence().fit(train, dt=dt)
ar = sindy.baselines.LinearAR(order=L).fit(train, dt=dt)
# [/sindy]

# ---- forecasts from held-out stretches ---------------------------------------------------------
H = int(3.0 / dt)                                    # 3 time units ahead (~2.7 Lyapunov times)
L_MAX = max(L, rich.lags)
origins = np.arange(N_TRAIN + 50, N_TOTAL - H, 50)   # 53 forecast origins, all unseen by fit
sx = train.std()
errors = {"SINDy delay (lags='auto')": [], "SINDy delay, cubic": [],
          f"LinearAR(order={L})": [], "Persistence": []}
n_fail = {"default": 0, "rich": 0}
for o in origins:
    truth = x_obs[o:o + H, 0]
    # [sindy]
    f_def = model.forecast(x_obs[o - L:o], steps=H)        # continue the last L observations
    f_rich = rich.forecast(x_obs[o - rich.lags:o], steps=H)
    f_ar = ar.forecast(x_obs[o - L:o], steps=H)
    f_per = persist.forecast(x_obs[o - 1:o], steps=H)
    # [/sindy]
    n_fail["default"] += not f_def.ok
    n_fail["rich"] += not f_rich.ok
    for key, pred in zip(errors, (f_def.x, f_rich.x, f_ar.states, f_per.states)):
        errors[key].append(np.abs(pred[:, 0] - truth) / sx)

lead = dt * np.arange(1, H + 1)
median = {k: np.nanmedian(np.array(v), axis=0) for k, v in errors.items()}
THRESH = 0.2                                          # "useful" while median error < 0.2 std(x)


def useful_time(curve):
    bad = np.flatnonzero(~(curve < THRESH))
    return lead[bad[0] - 1] if len(bad) and bad[0] > 0 else (0.0 if len(bad) else lead[-1])


print(f"\nForecasts from {len(origins)} held-out origins; failed (diverged) rollouts: "
      f"default {n_fail['default']}, cubic {n_fail['rich']}")
print(f"useful horizon = lead time until the median |error| exceeds {THRESH} std(x):")
useful = {}
for k, curve in median.items():
    useful[k] = useful_time(curve)
    print(f"  {k:<28} {useful[k]:5.2f} time units = {useful[k] / LYAP:4.2f} Lyapunov times;"
          f"  median error at 0.1 / 0.5 / 1.0: "
          f"{curve[9]:.3f} / {curve[49]:.3f} / {curve[99]:.3f}")

# ---- figure ------------------------------------------------------------------------------------
o = origins[4]
fig, ax = plt.subplots(2, 1, figsize=(9, 7))
tt = t[o - 100:o + H]
ax[0].plot(tt, x_obs[o - 100:o + H, 0], "k", lw=2, label="truth x(t)")
ax[0].axvline(t[o], color="gray", ls=":", label="forecast origin")
ax[0].plot(t[o:o + H], model.forecast(x_obs[o - L:o], steps=H).x[:, 0], label=f"SINDy delay L={L}")
ax[0].plot(t[o:o + H], rich.forecast(x_obs[o - rich.lags:o], steps=H).x[:, 0],
           label=f"SINDy delay cubic L={rich.lags}")
ax[0].plot(t[o:o + H], ar.forecast(x_obs[o - L:o], steps=H).states[:, 0], "--",
           label=f"LinearAR({L})")
ax[0].set_ylim(-25, 25)
ax[0].set(xlabel="t", ylabel="x", title="One held-out forecast")
ax[0].legend(fontsize=8, loc="lower left")
for k, curve in median.items():
    ax[1].plot(lead / LYAP, curve, label=k)
ax[1].axhline(THRESH, color="gray", ls=":")
ax[1].set(xlabel="lead time (Lyapunov times)", ylabel="median |error| / std(x)",
          title=f"Median error over {len(origins)} held-out origins", ylim=(0, 2))
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "04_partial_lorenz.png"), dpi=120)
print("figure:", os.path.join(FIG_DIR, "04_partial_lorenz.png"))

# ---- honest checks -----------------------------------------------------------------------------
assert L in (1, 2, 4, 8)
assert median["SINDy delay (lags='auto')"][0] < 0.01        # one step ahead is accurate
assert n_fail["rich"] == 0
assert useful["SINDy delay, cubic"] > 0.5 * LYAP             # cubic variant: useful > 0.5 Lyap
assert useful["SINDy delay, cubic"] > 3 * useful[f"LinearAR(order={L})"]
# NOT asserted (finding): the default lags='auto' model is no better than LinearAR here.
print("04_partial_lorenz: checks passed")
