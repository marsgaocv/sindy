"""Tutorial 07: discrete-time maps with DiscreteSINDy (the Henon map).

Run: PYTHONPATH=src python docs/tutorials/07_discrete.py

    x[k+1] = 1 - 1.4 x[k]^2 + y[k],    y[k+1] = 0.3 x[k]

DiscreteSINDy regresses the next state on Θ(x_k) (no derivatives, no dt). `forecast(x0, steps)`
iterates the fitted map; times are step indices and only future states are returned.
"""
import numpy as np

import sindy

A, B = 1.4, 0.3


def henon(x0, n):
    out = np.empty((n, 2))
    out[0] = x0
    for k in range(n - 1):
        x, y = out[k]
        out[k + 1] = (1 - A * x * x + y, B * x)
    return out


X = henon([0.1, 0.0], 500)[100:]                 # drop the transient; 400 samples on the attractor
model = sindy.DiscreteSINDy().fit(X, feature_names=["x", "y"])
model.print()

# Forecast by iteration from a held-out state on the attractor (and a batch of three).
start = henon([0.3, 0.1], 300)[200:]             # another orbit, never seen in training
steps = 20
pred = model.forecast(start[0], steps=steps)
truth = start[1:steps + 1]
err = np.abs(pred.states - truth).max()
print(f"single forecast: t = {pred.t[:3]} ... (step indices), max error over {steps} steps "
      f"= {err:.1e}")

batch = model.forecast(start[[0, 10, 20]], steps=steps)
batch_err = max(np.abs(batch.states[i] - start[j + 1:j + steps + 1]).max()
                for i, j in enumerate((0, 10, 20)))
print(f"batch of 3: states {batch.states.shape}, max error {batch_err:.1e}")

# The map is chaotic (Lyapunov exponent ~0.42 per step): errors at rounding level grow by
# about e^0.42 per step, so long forecasts lose accuracy even with exact coefficients.
long = model.forecast(start[0], steps=90)
long_err = np.abs(long.states - start[1:91]).max()
print(f"90-step forecast error: {long_err:.1e} (chaos amplifies rounding)")

# Checks.
true = {("x", "1"): 1.0, ("x", "x[k]^2"): -A, ("x", "y[k]"): 1.0, ("y", "x[k]"): B}
names = model.term_names
nz = {(model.feature_names[j], names[p]) for p, j in zip(*np.nonzero(model.coefficients))}
assert nz == set(true), sorted(nz)
for (eq, term), v in true.items():
    assert abs(model.coefficients[names.index(term), model.feature_names.index(eq)] - v) < 1e-10
assert pred.status.ok and np.array_equal(pred.t, np.arange(1, steps + 1))
assert err < 1e-8 and batch_err < 1e-8
assert long_err > 1e3 * err                       # documented loss of accuracy under chaos
print("07_discrete: all checks passed")
