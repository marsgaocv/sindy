"""Partially observed Lorenz: only x(t) is measured.

We want a data-driven forecaster for x alone. We fit a delay (time-lag) SINDy model with the
number of lags chosen automatically (lags="auto"), choose the polynomial library on a
validation block carved out of the training data, and only then forecast x from many
held-out test stretches, comparing with ground truth and with simple baselines (persistence,
linear autoregression) to find out how far ahead the forecast is useful.

Data split in time: fit on [0, 30), validate on [30, 40), test on [40, 70) (time units).
The test stretch is used only for the final report, never to choose a model.
"""
import os
import warnings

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
dt = 0.01
N_FIT, N_TRAIN, N_TOTAL = 3000, 4000, 7000          # fit | validation | test boundaries
LYAP = 1 / 0.906                                    # Lyapunov time of Lorenz-63 (time units)
H = int(3.0 / dt)                                   # forecast 3 time units ahead
THRESH = 0.2                                        # "useful" while median error < 0.2 std(x)


def lorenz(_, s, sigma=10.0, rho=28.0, beta=8 / 3):
    return [sigma * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - beta * s[2]]


t = dt * np.arange(N_TOTAL)
X = solve_ivp(lorenz, (0, t[-1]), [-8.0, 7.0, 27.0], t_eval=t, method="DOP853",
              rtol=1e-12, atol=1e-12).y.T
x_obs = X[:, :1]                                    # (T, 1): only x is measured
train = x_obs[:N_TRAIN]                             # fit + validation; the rest is test data

# ---- forecast skill: median error over many starting points -----------------------------------
lead = dt * np.arange(1, H + 1)
sx = train.std()


def median_error(forecast, origins, data):
    """Median |error| / std(x) at each lead time; a diverged forecast counts as infinite error."""
    errs = [np.abs(forecast(o) - data[o:o + H, 0]) / sx for o in origins]
    return np.median(np.nan_to_num(errs, nan=np.inf), axis=0)


def useful_time(curve):
    """Lead time until the median error first reaches THRESH."""
    bad = np.flatnonzero(~(curve < THRESH))
    return lead[-1] if len(bad) == 0 else (lead[bad[0] - 1] if bad[0] > 0 else 0.0)


def sindy_forecaster(m, data):
    return lambda o: m.forecast(data[o - m.lags:o], steps=H).x[:, 0]


# ---- default fit: delay model, number of lags chosen automatically ----------------------------
model = sindy.fit(train, dt, lags="auto", state_names=["x"])
print(model)
L = model.lags
print(f"L = {L} lags, {model.complexity} active terms")
print(f"\nlags='auto' chose L = {L}. Validation rollout error per candidate "
      f"(criterion '{model.selection.criterion}', rule '{model.selection.rule}'):")
for row in model.selection.table:
    cfg = model.selection.pool[row["index"]]
    print(f"  L={cfg['lags']}: rollout {row['rollout']:.3f}, {row['n_terms']} terms")

# ---- choose library degree and threshold on the validation block (no test data) ---------------
val_origins = np.arange(N_FIT + 50, N_TRAIN - H + 1, 50)   # forecasts end inside training data
scores = {}
print("\nlibrary choice on validation data (fit on [0, 30), score on [30, 40)):")
for degree in (2, 3):
    for threshold in (0.1, 1e-2, 1e-3, 1e-4):
        with warnings.catch_warnings():        # candidates are judged by validation forecasts
            warnings.simplefilter("ignore")
            m = sindy.fit(train[:N_FIT], dt, lags="auto", state_names=["x"],
                          library=sindy.Polynomial(degree=degree),
                          optimizer=sindy.STLSQ(threshold=threshold))
        scores[degree, threshold] = useful_time(
            median_error(sindy_forecaster(m, train), val_origins, train))
        n_div = sum(not m.forecast(train[o - m.lags:o], steps=H).ok for o in val_origins)
        print(f"  degree {degree}, threshold {threshold:g}: L = {m.lags}, {m.complexity} terms, "
              f"useful for {scores[degree, threshold]:.2f} time units, "
              f"{n_div}/{len(val_origins)} forecasts diverged")
best_degree, best_threshold = max(scores, key=scores.get)
print(f"chosen on validation: degree {best_degree}, threshold {best_threshold:g}")

tuned = sindy.fit(train, dt, lags="auto", state_names=["x"],
                  library=sindy.Polynomial(degree=best_degree),
                  optimizer=sindy.STLSQ(threshold=best_threshold))
print(f"refit on all training data: L = {tuned.lags}, {tuned.complexity} active terms")

# ---- baselines -----------------------------------------------------------------------------
persist = sindy.baselines.Persistence().fit(train, dt=dt)
ar = sindy.baselines.LinearAR(order=L).fit(train, dt=dt)

# ---- final report on the test stretch ----------------------------------------------------------
test_origins = np.arange(N_TRAIN + 50, N_TOTAL - H, 50)
forecasters = {
    "SINDy delay, default": sindy_forecaster(model, x_obs),
    f"SINDy delay, degree {best_degree} (validated)": sindy_forecaster(tuned, x_obs),
    f"LinearAR(order={L})": lambda o: ar.forecast(x_obs[o - L:o], steps=H).states[:, 0],
    "Persistence": lambda o: persist.forecast(x_obs[o - 1:o], steps=H).states[:, 0],
}
median = {k: median_error(f, test_origins, x_obs) for k, f in forecasters.items()}
useful = {k: useful_time(c) for k, c in median.items()}
print(f"\nForecasts from {len(test_origins)} test origins; useful horizon = lead time until the "
      f"median |error| exceeds {THRESH} std(x):")
for k, curve in median.items():
    print(f"  {k:<36} {useful[k]:5.2f} time units = {useful[k] / LYAP:4.2f} Lyapunov times;"
          f"  median error at 0.1 / 0.5 / 1.0: {curve[9]:.3f} / {curve[49]:.3f} / {curve[99]:.3f}")
n_div = {name: sum(not m.forecast(x_obs[o - m.lags:o], steps=H).ok for o in test_origins)
         for name, m in [("default", model), ("validated", tuned)]}
print(f"diverged {H}-step test forecasts: {n_div}")

# ---- figure ------------------------------------------------------------------------------------
o = test_origins[4]
fig, ax = plt.subplots(2, 1, figsize=(10, 7.5))
ax[0].plot(t[o - 100:o + H], x_obs[o - 100:o + H, 0], "k", lw=2, alpha=0.6, label="truth x(t)")
ax[0].axvline(t[o], color="gray", ls=":", label="forecast origin")
for k in list(forecasters)[:3]:
    ax[0].plot(t[o:o + H], forecasters[k](o), "--" if "Linear" in k else "-", label=k)
ax[0].set(ylim=(-25, 25), xlabel="time t", ylabel="x", title="One test forecast")
ax[0].legend(fontsize=8, loc="lower left", ncol=2)
for k, curve in median.items():
    ax[1].plot(lead / LYAP, curve, label=k)
ax[1].axhline(THRESH, color="gray", ls=":", label="usefulness threshold")
ax[1].set(xlabel="lead time (Lyapunov times)", ylabel="median |error| / std(x)",
          title=f"Median error over {len(test_origins)} test origins", ylim=(0, 2))
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "04_partial_lorenz.png"), dpi=120)
print("figure:", os.path.join(FIG_DIR, "04_partial_lorenz.png"))

# ---- checks ------------------------------------------------------------------------------------
tuned_key = f"SINDy delay, degree {best_degree} (validated)"
assert L in (1, 2, 4, 8)
assert median["SINDy delay, default"][0] < 0.01             # one step ahead is accurate
assert useful[tuned_key] > 0.5 * LYAP                       # validated model: useful > 0.5 Lyap
assert useful[tuned_key] > 3 * useful[f"LinearAR(order={L})"]
# Not asserted: the default model is no better than LinearAR here.
print("04_partial_lorenz: checks passed")
