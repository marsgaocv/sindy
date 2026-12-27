"""Pilot data generators (scipy, independent of both prototypes). Deterministic per seed."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm


def lorenz96_rhs(x, F=8.0):
    return (np.roll(x, -1, -1) - np.roll(x, 2, -1)) * np.roll(x, 1, -1) - x + F


def lorenz_rhs(x, s=10.0, r=28.0, b=8.0 / 3.0):
    return np.stack([s * (x[..., 1] - x[..., 0]), x[..., 0] * (r - x[..., 2]) - x[..., 1],
                     x[..., 0] * x[..., 1] - b * x[..., 2]], axis=-1)


def _batched_ivp(rhs, x0, t, burn=0.0):
    B, D = x0.shape

    def f(_t, y):
        return rhs(y.reshape(B, D)).ravel()
    if burn > 0:
        x0 = solve_ivp(f, (0, burn), x0.ravel(), method="DOP853", rtol=1e-9,
                       atol=1e-9).y[:, -1].reshape(B, D)
    sol = solve_ivp(f, (t[0], t[-1]), x0.ravel(), t_eval=t, method="DOP853", rtol=1e-10,
                    atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y.reshape(B, D, -1).transpose(0, 2, 1)          # (B, T, D)


def make(system: str, B: int, T: int, D: int, dt: float, seed: int):
    rng = np.random.default_rng([seed, B, T, D])
    t = np.arange(T) * dt
    if system == "oscillator":
        A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
        x0 = rng.uniform(-2, 2, size=(B, 2))
        X = np.stack([x0 @ expm(A * ti).T for ti in t], axis=1)
        return t, X
    if system == "lorenz":
        x0 = np.stack([rng.uniform(-15, 15, B), rng.uniform(-15, 15, B), rng.uniform(10, 40, B)], 1)
        return t, _batched_ivp(lorenz_rhs, x0, t)
    if system == "lorenz96":
        x0 = 8.0 + rng.standard_normal((B, D))
        return t, _batched_ivp(lorenz96_rhs, x0, t, burn=5.0)
    raise ValueError(system)
