"""Tutorial 07: discrete-time maps with sindy.fit(x, discrete=True) (the Henon map).

Run: PYTHONPATH=src python docs/tutorials/07_discrete.py

    x[k+1] = 1 - 1.4 x[k]^2 + y[k],    y[k+1] = 0.3 x[k]

`sindy.fit(X, discrete=True)` regresses the next state on Θ(x_k) (no derivatives, no dt).
`model.simulate(x0, steps=N)` iterates the fitted map; times are step indices 0..N and row 0
is x0.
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
model = sindy.fit(X, discrete=True, state_names=["x", "y"])
print(model)

# Simulate by iteration from a held-out state on the attractor (and a batch of three).
start = henon([0.3, 0.1], 300)[200:]             # another orbit, never seen in training
steps = 20
pred = model.simulate(start[0], steps=steps)     # steps + 1 rows; row 0 is start[0]
truth = start[:steps + 1]
err = np.abs(pred.x - truth).max()
print(f"single simulation: t = {pred.t[:3]} ... (step indices), max error over {steps} steps "
      f"= {err:.1e}")

batch = model.simulate(start[[0, 10, 20]], steps=steps)
batch_err = max(np.abs(batch.x[i] - start[j:j + steps + 1]).max()
                for i, j in enumerate((0, 10, 20)))
print(f"batch of 3: states {batch.x.shape}, max error {batch_err:.1e}")

# The map is chaotic (Lyapunov exponent ~0.42 per step): errors at rounding level grow by
# about e^0.42 per step, so long simulations lose accuracy even with exact coefficients.
long = model.simulate(start[0], steps=90)
long_err = np.abs(long.x - start[:91]).max()
print(f"90-step simulation error: {long_err:.1e} (chaos amplifies rounding)")

# Checks.
true = {("x", "1"): 1.0, ("x", "x[k]^2"): -A, ("x", "y[k]"): 1.0, ("y", "x[k]"): B}
names = model.term_names
coef = model.coefficients()
nz = {(model.state_names[j], names[p]) for p, j in zip(*np.nonzero(coef))}
assert nz == set(true), sorted(nz)
for (eq, term), v in true.items():
    assert abs(coef[names.index(term), model.state_names.index(eq)] - v) < 1e-10
assert pred.ok and np.array_equal(pred.t, np.arange(steps + 1)) and model.discrete
assert err < 1e-8 and batch_err < 1e-8
assert long_err > 1e3 * err                       # documented loss of accuracy under chaos
print("07_discrete: all checks passed")
