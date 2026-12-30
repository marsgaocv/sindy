"""Independent re-implementation of the frozen Hénon data spec (M8d follow-up review M-1).

Written from docs/bench/SYSTEMS.md, not imported from the generator: a = 1.4, b = 0.3,
200 iterates after a 100-step burn-in, ICs U(-0.1, 0.1)^2 drawn from
default_rng([seed, split index, k]), dx = next state, then the generate() wrapper (noise stream
[seed, 99], scale = channel std of x_train, obs/clean copies).

`square` selects how z0^2 is formed:
* `mul` (z0 * z0) is pure IEEE-754 arithmetic, so the result is the same on every platform. It
  equals the frozen data (enforced by the tests; consistent with the reference libm's pow(x, 2)
  being correctly rounded, i.e. equal to fl(x*x), in every case checked).
* `pow` (z0 ** 2, the generator's expression) uses the running platform's libm, like the
  generator itself, so the generator must reproduce it bit for bit on any platform.
"""
import numpy as np

A, B, BURN_IN, N_STEPS = 1.4, 0.3, 100, 200
SPLITS = ("train", "valid", "test")


def mul(z0):
    return z0 * z0


def pow2(z0):
    return z0 ** 2


def raw(seed, square, n=(2, 1, 2)):
    def step(z):
        return np.array([1.0 - A * square(z[0]) + z[1], B * z[0]])
    out = {"t": np.arange(N_STEPS, dtype=float)}
    for i, (split, m) in enumerate(zip(SPLITS, n)):
        xs = []
        for k in range(m):
            z = np.random.default_rng([seed, i, k]).uniform(-0.1, 0.1, size=2)
            for _ in range(BURN_IN):
                z = step(z)
            x = np.empty((N_STEPS, 2)); x[0] = z
            for j in range(N_STEPS - 1):
                x[j + 1] = step(x[j])
            xs.append(x)
        x = np.stack(xs)
        out[f"x_{split}"] = x
        out[f"dx_{split}"] = np.stack([np.array([step(r) for r in xi]) for xi in x])
    return out


def data(seed, square):
    """Seed-`seed` data as systems.generate('henon', seed) returns it (noise 0)."""
    d = raw(seed, square)
    flat = d["x_train"].reshape(-1, 2)
    sd = flat.std(axis=0)
    d["scale"] = np.where(sd > 1e-12, sd, np.maximum(np.abs(flat.mean(axis=0)), 1.0))
    for s in SPLITS:
        d[f"clean_{s}"] = d[f"x_{s}"]
        d[f"obs_{s}"] = d[f"x_{s}"].copy()
    return d


def reference_scale(square, splits, seed=9999):
    d = raw(seed, square, splits)
    x = np.concatenate([d[f"x_{s}"] for s in SPLITS]).reshape(-1, 2)
    return x.std(axis=0)
