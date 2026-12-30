"""Discover the Lorenz equations from one clean trajectory and use them to forecast.

I have 10 time units of a Lorenz trajectory (sigma=10, rho=28, beta=8/3). I want the
governing equations back, then to know how long the learned model tracks the real system:
from the true initial condition, and when continuing past the end of my data. Lorenz is
chaotic, so any tiny coefficient error grows exponentially; the question is how long.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import sindy

SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0
LYAP = 0.906                                   # largest Lyapunov exponent of Lorenz-63


def lorenz(_, s):
    x, y, z = s
    return [SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z]


# ---- data: 10 time units for training, the next 10 held out as ground truth ----
dt = 0.002
n_train, n_test = 5000, 5000
t_all = dt * np.arange(n_train + n_test)
X_all = solve_ivp(lorenz, (0, t_all[-1]), [-8.0, 8.0, 27.0], t_eval=t_all, method="DOP853",
                  rtol=1e-12, atol=1e-12).y.T
X, X_future = X_all[:n_train], X_all[n_train:]

# [sindy]
model = sindy.fit(X, dt, state_names=["x", "y", "z"])
print(model)
sim = model.simulate(X[0], steps=n_train + n_test - 1)     # from the true initial condition
fc = model.forecast(steps=n_test)                          # continue past the training data
# [/sindy]

# ---- checks against ground truth ----
true = np.zeros_like(model.coefficients())
names = model.term_names
for eq, term, val in [(0, "x", -SIGMA), (0, "y", SIGMA), (1, "x", RHO), (1, "y", -1.0),
                      (1, "x z", -1.0), (2, "z", -BETA), (2, "x y", 1.0)]:
    true[names.index(term), eq] = val
coef = model.coefficients()
support_ok = np.array_equal(coef != 0, true != 0)
rel_err = np.max(np.abs(coef - true)[true != 0] / np.abs(true[true != 0]))
print(f"\ncorrect support: {support_ok}; max relative coefficient error: {rel_err:.2e}")

scale = X_all.std()                            # attractor size, for a relative error


def divergence_time(pred, truth, t, thr=0.2):
    """First time the error exceeds thr x attractor size (end of horizon if never)."""
    err = np.linalg.norm(pred - truth, axis=1) / scale
    bad = np.nonzero(~(err < thr))[0]
    return (t[bad[0]] if len(bad) else t[-1]) - t[0], err


t_div_sim, err_sim = divergence_time(sim.x, X_all, sim.t)
t_div_fc, err_fc = divergence_time(fc.x, X_future, fc.t)
print(f"simulation from x(0): ok={sim.ok}, tracks truth for {t_div_sim:.2f} time units "
      f"({t_div_sim * LYAP:.1f} Lyapunov times)")
print(f"forecast from t={fc.t[0] - dt:.3f}: times {fc.t[0]:.3f} ... {fc.t[-1]:.3f}, ok={fc.ok}, "
      f"tracks truth for {t_div_fc:.2f} time units ({t_div_fc * LYAP:.1f} Lyapunov times)")
rmse_1 = np.sqrt(np.mean((fc.x[:500] - X_future[:500]) ** 2))
print(f"forecast RMSE over the first 1 time unit: {rmse_1:.2e} (attractor std {scale:.1f})")

# ---- figures ----
os.makedirs(os.path.join(os.path.dirname(__file__), "figures"), exist_ok=True)
fig_dir = os.path.join(os.path.dirname(__file__), "figures")

fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
for j, name in enumerate("xyz"):
    axes[j].plot(t_all, X_all[:, j], "k", lw=1.2, label="truth")
    axes[j].plot(sim.t, sim.x[:, j], "C0--", lw=1, label="SINDy, simulated from x(0)")
    axes[j].plot(fc.t, fc.x[:, j], "C3:", lw=1.2, label="SINDy, forecast from end of data")
    axes[j].set_ylabel(name)
axes[0].axvspan(0, t_all[n_train - 1], color="0.9", zorder=0, label="training data")
axes[0].legend(loc="upper left", fontsize=8, ncol=2)
axes[3].semilogy(sim.t, err_sim, "C0", label="from x(0)")
axes[3].semilogy(fc.t, err_fc, "C3", label="forecast")
axes[3].axhline(0.2, color="0.5", ls="--", lw=0.8)
axes[3].set_ylabel("|error| / std")
axes[3].set_xlabel("t")
axes[3].legend(fontsize=8)
fig.suptitle("Lorenz: learned model vs truth (chaos: errors grow ~exp(0.9 t))")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "01_lorenz_timeseries.png"), dpi=110)

fig = plt.figure(figsize=(10, 5))
for k, (data, title) in enumerate([(X_all, "truth, t in [0, 20]"),
                                   (sim.x, "SINDy simulated from x(0)")]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.plot(*data.T, lw=0.4, color="k" if k == 0 else "C0")
    ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "01_lorenz_attractor.png"), dpi=110)

# ---- honest acceptance thresholds ----
assert support_ok and rel_err < 1e-2
assert sim.ok and fc.ok
assert np.isclose(fc.t[0], t_all[n_train])            # forecast starts one step after data
assert t_div_sim > 3.0 and t_div_fc > 3.0             # several Lyapunov times of tracking
print("01_lorenz: all checks passed")
