"""Learn one shared Lorenz model jointly from 100 short, lightly noisy trajectories.

My experiment gives many short runs (2 time units each) started from different initial
conditions, all obeying the same physics. I want a single set of equations fitted to all of
them at once, and to see how much better that is than fitting any one short run alone.
"""
import os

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


# ---- data: 100 trajectories, 2 time units each, from random initial conditions ----
rng = np.random.default_rng(0)
dt, n = 0.005, 400
t = dt * np.arange(n)
noise = 0.05                                             # absolute noise, ~0.4% of attractor std
x0s = rng.uniform([-15, -20, 5], [15, 20, 40], size=(100, 3))
clean = [solve_ivp(lorenz, (0, t[-1]), x0, t_eval=t, method="DOP853",
                   rtol=1e-12, atol=1e-12).y.T for x0 in x0s]
trajs = [c + noise * rng.standard_normal(c.shape) for c in clean]

# [sindy]
joint = sindy.fit(trajs, dt, state_names=["x", "y", "z"])
single = sindy.fit(trajs[0], dt, state_names=["x", "y", "z"])
print("joint model (100 trajectories):\n", joint, sep="")
print("single-trajectory model:\n", single, sep="")
# [/sindy]

# ---- coefficient accuracy ----
names = joint.term_names
true = np.zeros_like(joint.coefficients())
for eq, term, val in [(0, "x", -SIGMA), (0, "y", SIGMA), (1, "x", RHO), (1, "y", -1.0),
                      (1, "x z", -1.0), (2, "z", -BETA), (2, "x y", 1.0)]:
    true[names.index(term), eq] = val


def report(label, coef):
    support_ok = np.array_equal(coef != 0, true != 0)
    rel = np.max(np.abs(coef - true)[true != 0] / np.abs(true[true != 0]))
    n_wrong = int(np.sum((coef != 0) != (true != 0)))
    print(f"{label:>8}: correct support {support_ok} ({n_wrong} wrong entries), "
          f"max rel. error on true terms {rel:.2e}")
    return support_ok, rel


ok_joint, rel_joint = report("joint", joint.coefficients())
ok_single, rel_single = report("single", single.coefficients())

# Per-trajectory variability: fit each of the first 20 trajectories alone.
# [sindy]
singles = [sindy.fit(trajs[i], dt).coefficients() for i in range(20)]
# [/sindy]
single_ok = [np.array_equal(c != 0, true != 0) for c in singles]
print(f"single-trajectory fits with correct support: {sum(single_ok)}/20")

# ---- simulation check from a new initial condition (1 time unit ~ 0.9 Lyapunov times) ----
x0_new = np.array([3.0, -6.0, 25.0])
truth = solve_ivp(lorenz, (0, 1.0), x0_new, t_eval=dt * np.arange(201), method="DOP853",
                  rtol=1e-12, atol=1e-12).y.T
# [sindy]
p_joint = joint.simulate(x0_new, steps=200)
p_single = single.simulate(x0_new, steps=200)
# [/sindy]
e_joint = np.max(np.abs(p_joint.x - truth)) / truth.std()
e_single = np.max(np.abs(p_single.x - truth)) / truth.std()
print(f"1-time-unit simulation from a new state, max error / std: joint {e_joint:.2e}, "
      f"single {e_single:.2e}")

# ---- figures ----
fig_dir = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(fig_dir, exist_ok=True)
mask = true != 0
labels = [f"{'xyz'[j]}': {names[p]}" for p, j in zip(*np.nonzero(mask))]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ax = axes[0]
pos = np.arange(mask.sum())
rel_s = np.array([np.abs(c - true)[mask] / np.abs(true[mask]) for c in singles])
ax.boxplot(rel_s, positions=pos, widths=0.5)
ax.plot(pos, np.abs(joint.coefficients() - true)[mask] / np.abs(true[mask]), "C3o",
        label="joint fit, 100 trajectories")
ax.set_yscale("log")
ax.set_xticks(pos, labels, rotation=45, ha="right")
ax.set_ylabel("relative coefficient error")
ax.set_title("boxes: 20 single-trajectory fits")
ax.legend()
ax = axes[1]
for j, c in enumerate("xyz"):
    ax.plot(p_joint.t, truth[:, j], "k", lw=1.2, label="truth" if j == 0 else None)
    ax.plot(p_joint.t, p_joint.x[:, j], f"C{j}--", label=f"joint {c}")
    ax.plot(p_single.t, p_single.x[:, j], f"C{j}:", label=f"single {c}")
ax.set_xlabel("t"); ax.set_title("simulation from a new initial condition")
ax.legend(fontsize=7, ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(fig_dir, "02_multi_trajectory.png"), dpi=110)

# ---- honest acceptance thresholds ----
assert ok_joint and rel_joint < 2e-2
assert p_joint.ok and e_joint < 5e-2
print("02_multi_trajectory: all checks passed")
