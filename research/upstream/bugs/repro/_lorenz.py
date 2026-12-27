"""Lorenz data with exact derivatives and a hand-built degree-2 library (shared by optimizer reproducers)."""
import numpy as np
from scipy.integrate import solve_ivp

NAMES = ["1", "x", "y", "z", "xx", "xy", "xz", "yy", "yz", "zz"]


def lorenz(t, u, s=10.0, r=28.0, b=8.0 / 3.0):
    x, y, z = u
    return [s * (y - x), x * (r - z) - y, x * y - b * z]


def data(T=5.0, n=1001, noise=0.0, seed=0):
    t = np.linspace(0, T, n)
    X = solve_ivp(lorenz, (0, T), [-8, 8, 27], t_eval=t, rtol=1e-10, atol=1e-10).y.T
    dX = np.array([lorenz(0, u) for u in X])
    if noise:
        dX = dX + noise * np.random.default_rng(seed).standard_normal(dX.shape)
    x, y, z = X.T
    Th = np.c_[np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z]
    return Th, dX


TRUE = np.zeros((3, 10))
TRUE[0, [1, 2]] = [-10, 10]
TRUE[1, [1, 2, 6]] = [28, -1, -1]
TRUE[2, [3, 5]] = [-8.0 / 3.0, 1]
