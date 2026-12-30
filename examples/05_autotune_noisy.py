"""Automatic hyperparameter tuning on noisy observations of the Lorenz system.

I measured one Lorenz trajectory with 2 % measurement noise and want to recover the governing
equations without hand-tuning the threshold, library degree or differentiation scheme. I
compare the default fit with the package's automatic tuning (for discovery and for
forecasting, as the docs suggest) and with tuning only the threshold, then check each model's
terms against the true equations and its forecasts from new initial conditions.
"""
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import sindy

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---- ground truth and noisy measurements ---------------------------------------------------
SIGMA, RHO, BETA = 10.0, 28.0, 8 / 3
dt, N, NOISE = 0.005, 4000, 0.02                      # 20 time units, 2 % of each state's std
LYAP = 1 / 0.906


def lorenz(_, s):
    return [SIGMA * (s[1] - s[0]), s[0] * (RHO - s[2]) - s[1], s[0] * s[1] - BETA * s[2]]


def integrate(x0, n):
    tt = dt * np.arange(n)
    return solve_ivp(lorenz, (0, tt[-1]), x0, t_eval=tt, method="DOP853",
                     rtol=1e-12, atol=1e-12).y.T


X_clean = integrate([-8.0, 7.0, 27.0], N)
rng = np.random.default_rng(0)
X_noisy = X_clean + NOISE * X_clean.std(axis=0) * rng.standard_normal(X_clean.shape)
TRUE = {("x", 0): -SIGMA, ("y", 0): SIGMA, ("x", 1): RHO, ("y", 1): -1.0, ("x z", 1): -1.0,
        ("z", 2): -BETA, ("x y", 2): 1.0}            # (term, equation) -> coefficient

# ---- four ways to fit -----------------------------------------------------------------------
# [sindy]
names = ["x", "y", "z"]
configs = {
    "default": {},
    # expected: both discovery runs warn that the forecasting criterion prefers another model
    "autotune (discovery)": dict(autotune=True),
    "autotune (discovery, 4 valid. blocks)": dict(
        autotune=True, tuning=sindy.select.Options(n_validation_blocks=4)),
    "autotune (forecasting)": dict(autotune=True, objective="forecasting"),
    "threshold='auto'": dict(optimizer=sindy.STLSQ(threshold="auto")),
}
models = {}
for label, kw in configs.items():
    t0 = time.perf_counter()
    models[label] = sindy.fit(X_noisy, dt, state_names=names, **kw)
    # [/sindy]
    print(f"\n=== {label}  ({time.perf_counter() - t0:.1f} s)")
    # [sindy]
    print(models[label])
    m = models[label]
    if m.selection is not None:
        s = m.settings
        print(f"chosen: degree {s['library'].degree}, threshold {s['optimizer'].threshold:.3g}, "
              f"differentiation {type(s['differentiation']).__name__}; "
              f"rule {m.selection.rule}, {m.selection.n_fits} fits")
    # [/sindy]


# ---- scoring against the truth --------------------------------------------------------------
def score(model):
    coef, terms = model.coefficients(), model.term_names
    true = np.zeros_like(coef)
    for (term, eq), val in TRUE.items():
        true[terms.index(term), eq] = val
    found, true_s = coef != 0, true != 0
    return dict(tp=int((found & true_s).sum()), fp=int((found & ~true_s).sum()),
                rel_err=float(np.linalg.norm(coef - true) / np.linalg.norm(true)))


# Forecast check: simulate each model from 10 new initial conditions on the attractor (taken
# from an independent clean trajectory) and record how long it stays within 20 % of std(x).
X_test = integrate([5.0, -5.0, 20.0], 6000)
ics = X_test[1000::400][:10]
H = int(4.0 / dt)
sx = X_clean.std(axis=0)


def valid_time(model):
    times = []
    for x0 in ics:
        truth = integrate(x0, H + 1)
        # [sindy]
        sim = model.simulate(x0, steps=H)
        # [/sindy]
        err = np.linalg.norm((sim.x - truth) / sx, axis=1) / np.sqrt(3)
        bad = np.flatnonzero(~(err < 0.2))
        times.append(dt * (bad[0] if len(bad) else H))
    return float(np.median(times))


print(f"\n{'fit':<40} {'true terms':>10} {'spurious':>8} {'coef rel.err':>12} "
      f"{'valid time (Lyap.)':>18}")
results = {}
for label, m in models.items():
    r = score(m)
    r["valid"] = valid_time(m) / LYAP
    results[label] = r
    print(f"{label:<40} {r['tp']:>7}/7 {r['fp']:>8} {r['rel_err']:>12.3f} {r['valid']:>18.2f}")

# ---- figure: coefficient error and one forecast ---------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
labels = list(results)
y = np.arange(len(labels))
ax[0].barh(y, [results[k]["rel_err"] for k in labels], color="tab:blue")
for i, k in enumerate(labels):
    ax[0].text(results[k]["rel_err"], i, f"  {results[k]['tp']}/7 true, {results[k]['fp']} spurious",
               va="center", fontsize=8)
ax[0].set_yticks(y, labels, fontsize=8)
ax[0].set(xlabel="relative coefficient error ||Xi - Xi_true|| / ||Xi_true||",
          title="Equation recovery (2 % noise)")
ax[0].set_xlim(0, 1.8 * max(results[k]["rel_err"] for k in labels))
x0 = ics[0]
truth = integrate(x0, H + 1)
tt = dt * np.arange(H + 1)
ax[1].plot(tt / LYAP, truth[:, 0], "k", lw=2.5, label="truth")
for k in labels:
    ax[1].plot(tt / LYAP, models[k].simulate(x0, steps=H).x[:, 0], lw=1, label=k)
ax[1].set(xlabel="time (Lyapunov times)", ylabel="x", title="Simulation from a new initial state")
ax[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "05_autotune_noisy.png"), dpi=120)
print("figure:", os.path.join(FIG_DIR, "05_autotune_noisy.png"))

# ---- honest checks ----------------------------------------------------------------------------
assert results["default"]["tp"] == 7
assert results["threshold='auto'"]["tp"] == 7 and results["threshold='auto'"]["fp"] == 0
assert results["autotune (forecasting)"]["tp"] == 7
assert results["autotune (forecasting)"]["rel_err"] < 0.05
assert all(r["valid"] > 1.0 for k, r in results.items() if r["tp"] == 7)
# NOT asserted (finding): autotune with the default objective="discovery" drops the true -y term
# of the y equation at 2 % noise, even with 4 validation blocks (1-SE rule).
print("05_autotune_noisy: checks passed")
