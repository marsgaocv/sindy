"""Save a fitted Lorenz model, reload it later (also in a fresh Python process), keep forecasting.

I fit equations to 10 time units of a Lorenz trajectory and store the model in a file.
Later, without the training data, I reload it, confirm it is the same model (equations,
coefficients, forecasts bit for bit), continue the original trajectory past the end of the
data, and forecast from a new short observation window started elsewhere on the attractor.
"""
import os
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import sindy

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0


def lorenz(_, s):
    x, y, z = s
    return [SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z]


def solve(x0, t):
    return solve_ivp(lorenz, (t[0], t[-1]), x0, t_eval=t, method="DOP853",
                     rtol=1e-12, atol=1e-12).y.T


# ---- data: train on 0 ... 10, ground truth continues to 20; a new run observed later ----
dt, n_train, horizon = 0.002, 5000, 5000
t_all = dt * np.arange(n_train + horizon)
X_all = solve([-8.0, 8.0, 27.0], t_all)
X, X_future = X_all[:n_train], X_all[n_train:]
t_new = dt * np.arange(250 + horizon)                       # a different run: 0.5 observed
X_new_all = solve([5.0, -3.0, 20.0], t_new)
X_obs, X_obs_future = X_new_all[:250], X_new_all[250:]

workdir = os.environ.get("SINDY_EXAMPLE_TMP") or tempfile.mkdtemp(prefix="sindy_07_")
path = os.path.join(workdir, "lorenz_model.json")

# [sindy]
model = sindy.fit(X, dt, state_names=["x", "y", "z"])
sindy.save(model, path)
# [/sindy]

# keep what we want to compare, then drop the original object
eq_orig, coef_orig = model.equations(), model.coefficients().copy()
# [sindy]
fc_orig = model.forecast(steps=horizon)
fc_new_orig = model.forecast(X_obs, steps=horizon, t=t_new[:250])
# [/sindy]
del model

# [sindy]
reloaded = sindy.load(path)                                 # same process, no training data
print(reloaded)
fc = reloaded.forecast(steps=horizon)                       # continue the fitted trajectory
fc_new = reloaded.forecast(X_obs, steps=horizon, t=t_new[:250])   # continue new observations
# [/sindy]

# ---- reload in a brand-new Python process and forecast there ----
child = f"""
import numpy as np, sindy
m = sindy.load({path!r})
np.savez({path + '.npz'!r}, coef=m.coefficients(), fc=m.forecast(steps={horizon}).x)
"""
subprocess.run([sys.executable, "-c", child], check=True)
fresh = np.load(path + ".npz")

# ---- checks: identical model, identical forecasts, forecast skill vs truth ----
same_eq = reloaded.equations() == eq_orig
same_coef = np.array_equal(reloaded.coefficients(), coef_orig)
same_fc = np.array_equal(fc.x, fc_orig.x) and np.array_equal(fc.t, fc_orig.t)
same_fc_new = np.array_equal(fc_new.x, fc_new_orig.x)
same_child = np.array_equal(fresh["coef"], coef_orig) and np.array_equal(fresh["fc"], fc_orig.x)
print(f"\nequations identical: {same_eq}; coefficients bitwise identical: {same_coef}")
print(f"forecasts bitwise identical (continuation / new data / fresh process): "
      f"{same_fc} / {same_fc_new} / {same_child}")
print(f"continuation times {fc.t[0]:.3f} ... {fc.t[-1]:.3f} (training ended at {t_all[n_train - 1]:.3f})")

scale = X_all.std()


def track_time(pred, truth, thr=0.2):
    err = np.linalg.norm(pred - truth, axis=1) / scale
    bad = np.nonzero(~(err < thr))[0]
    return (bad[0] if len(bad) else len(err)) * dt, err


tt_cont, err_cont = track_time(fc.x, X_future)
tt_new, err_new = track_time(fc_new.x, X_obs_future)
print(f"forecast tracks truth (error < 20 % of attractor size) for {tt_cont:.2f} time units "
      f"after the training data and {tt_new:.2f} after the new window")

# ---- figure ----
fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(fig_dir, exist_ok=True)
fig, ax = plt.subplots(2, 2, figsize=(12, 6), sharex="col")
for col, (t_hist, x_hist, f, truth, title) in enumerate([
        (t_all[n_train - 750:n_train], X[-750:], fc, X_future, "continue fitted trajectory"),
        (t_new[:250], X_obs, fc_new, X_obs_future, "forecast from new observations")]):
    for row, i in enumerate([0, 2]):
        a = ax[row, col]
        a.plot(t_hist, x_hist[:, i], "k", lw=1, label="observed")
        a.plot(f.t, truth[:, i], color="0.6", lw=3, label="truth")
        a.plot(f.t, f.x[:, i], "C3--", lw=1.3, label="reloaded model forecast")
        a.axvline(t_hist[-1], color="k", ls=":", lw=1)
        a.set_ylabel("xyz"[i])
    ax[0, col].set_title(title)
    ax[1, col].set_xlabel("t")
ax[0, 0].legend(loc="upper left", fontsize=8)
fig.tight_layout()
out = os.path.join(fig_dir, "07_save_load_forecast.png")
fig.savefig(out, dpi=110)
print(f"figure: {out}; model file: {path}")

assert same_eq and same_coef and same_fc and same_fc_new and same_child
assert np.isclose(fc.t[0], t_all[n_train]) and fc.ok and fc_new.ok
assert tt_cont > 1.0 and tt_new > 1.0         # > ~1 Lyapunov time of skill (loose)
print("07_save_load_forecast OK")
