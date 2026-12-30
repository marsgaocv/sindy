"""Fit 100 damped oscillators separately, then run every model from 20 new initial conditions.

I measured 100 mass-spring-damper units (x' = v, v' = -k x - c v), each with its own stiffness k
and damping c, one trajectory per unit. I want one model per unit, and then to predict how each
unit responds to the same 20 new starting states: 100 x 20 simulations in one call, checked
against the true responses.
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import sindy

# ---- data: 100 units with random (k, c), one 10-time-unit trajectory each ----
rng = np.random.default_rng(3)
n_models, n_ic = 100, 20
k_true = rng.uniform(1.0, 4.0, n_models)
c_true = rng.uniform(0.2, 0.6, n_models)
dt = 0.01
t = dt * np.arange(1000)


def oscillator(k, c, x0, times):
    return solve_ivp(lambda _, s: [s[1], -k * s[0] - c * s[1]], (times[0], times[-1]), x0,
                     t_eval=times, rtol=1e-12, atol=1e-12).y.T


trajs = [oscillator(k, c, [1.0, 0.0], t) for k, c in zip(k_true, c_true)]
X0_new = rng.uniform(-2.0, 2.0, size=(n_ic, 2))          # 20 new initial states (x, v)
steps = 500                                              # 5 time units ahead

t0 = time.perf_counter()
# [sindy]
models = sindy.fit(trajs, dt, mode="independent", state_names=["x", "v"])
pred = models.simulate(X0_new, steps=steps, all_pairs=True)
# [/sindy]
t_sim = time.perf_counter() - t0
print(f"{len(models)} models; all_pairs simulation: x shape {pred.x.shape}, "
      f"ok = {pred.ok}, fit + simulate {t_sim:.1f} s")

# ---- recovered parameters ----
names = models.term_names
coef = models.coefficients()                             # (n_models, n_terms, 2)
k_hat = -coef[:, names.index("x"), 1]
c_hat = -coef[:, names.index("v"), 1]
extra = np.count_nonzero(coef) - 3 * n_models            # true support has 3 nonzeros per model
print(f"max |k error| {np.max(np.abs(k_hat - k_true)):.2e}, "
      f"max |c error| {np.max(np.abs(c_hat - c_true)):.2e}, "
      f"spurious nonzero terms over all models: {extra}")

# ---- shape and ordering: compare a few pairs against single simulations ----
assert pred.x.shape == (n_models, n_ic, steps + 1, 2)    # (model, initial condition, time, state)
for i, j in [(0, 0), (0, 19), (57, 3), (99, 11)]:
    single = models[i].simulate(X0_new[j], steps=steps)
    np.testing.assert_allclose(pred.x[i, j], single.x, rtol=0, atol=1e-10)
print("pred.x[i, j] == models[i].simulate(X0_new[j]) for the checked pairs")

# ---- ground truth for all 2000 pairs ----
# The system is linear, so the exact solution is x(t_n) = expm(A dt)^n x0 (fast and exact).
from scipy.linalg import expm
truth = np.empty_like(pred.x)
for i, (k, c) in enumerate(zip(k_true, c_true)):
    step = expm(np.array([[0.0, 1.0], [-k, -c]]) * dt)
    state = X0_new.copy()
    for n in range(steps + 1):
        truth[i, :, n] = state
        state = state @ step.T
err = np.sqrt(np.mean((pred.x - truth) ** 2, axis=(2, 3)))      # (model, IC) RMSE
amp = np.sqrt(np.mean(truth ** 2, axis=(2, 3)))
rel = err / amp
print(f"relative RMSE over 5 time units: median {np.median(rel):.2e}, max {rel.max():.2e}")

# ---- figures ----
fig_dir = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(fig_dir, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
im = axes[0].imshow(np.log10(rel), aspect="auto", cmap="viridis")
axes[0].set_xlabel("initial condition j"); axes[0].set_ylabel("model i (unit)")
axes[0].set_title("log10 relative RMSE, all 100 x 20 pairs")
fig.colorbar(im, ax=axes[0])
j = 0
for i, col in zip([int(np.argmin(k_true)), int(np.argmax(k_true))], ["C0", "C3"]):
    axes[1].plot(pred.t, truth[i, j, :, 0], color="k", lw=2.5, alpha=0.35)
    axes[1].plot(pred.t, pred.x[i, j, :, 0], "--", color=col,
                 label=f"model {i}: k={k_true[i]:.2f}, c={c_true[i]:.2f}")
axes[1].plot([], [], "k", lw=2.5, alpha=0.35, label="truth")
axes[1].set_xlabel("t"); axes[1].set_ylabel("x")
axes[1].set_title(f"softest and stiffest unit from initial condition {j}")
axes[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "03_all_pairs.png"), dpi=110)

# ---- honest acceptance thresholds ----
assert pred.ok
assert np.max(np.abs(k_hat - k_true)) < 1e-2 and np.max(np.abs(c_hat - c_true)) < 1e-2
assert np.median(rel) < 1e-2 and rel.max() < 5e-2
print("03_all_pairs: all checks passed")
