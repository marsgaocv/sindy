"""Numerical differentiation along the time axis of uniformly sampled (T, D) trajectories.

Finite-difference weights come from Fornberg's recursion on integer offsets and are scaled by
dt**d afterwards, which avoids solving an ill-conditioned Vandermonde system (upstream LD-C20).
Stencil placement follows PySINDy 2.1.0 `FiniteDifference` so results agree with the reference:
centred (or left-biased for odd stencil widths) interior stencils of width
`2*((d+1)//2) - 1 + order`, and one-sided boundary stencils of width `d + order`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import factorial
from typing import Callable

import numpy as np

from ._validate import as_states, positive_scalar


def fornberg_weights(offsets, d: int) -> np.ndarray:
    """Weights w such that sum_k w[k] f(x0 + offsets[k] h) ≈ h**d f^(d)(x0) (Fornberg 1988)."""
    z = np.asarray(offsets, dtype=np.float64)
    n = z.size
    if d >= n:
        raise ValueError(f"a stencil of {n} points cannot approximate derivative order {d}")
    c = np.zeros((n, d + 1))
    c[0, 0] = 1.0
    c1, c4 = 1.0, z[0]
    for i in range(1, n):
        mn = min(i, d)
        c2, c5, c4 = 1.0, c4, z[i]
        for j in range(i):
            c3 = z[i] - z[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i, k] = c1 * (k * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[j, k] = (c4 * c[j, k] - k * c[j, k - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return c[:, d]


def _stencils(n_samples: int, d: int, order: int, boundary: str):
    """Yield (row indices, sample offsets relative to the row, weights) blocks."""
    width = 2 * ((d + 1) // 2) - 1 + order
    half = (width - 1) // 2
    interior = np.arange(width) - half
    blocks = [(np.arange(half, n_samples - (width - 1 - half)), interior)]
    if boundary == "one_sided":
        fwd = d + order
        right_len = half if order % 2 == 0 else half + 1
        for p in range(half):
            blocks.append((np.array([p]), np.arange(fwd) - p))
        for p in range(n_samples - right_len, n_samples):
            blocks.append((np.array([p]), np.arange(n_samples - fwd, n_samples) - p))
    return blocks


def finite_difference(x, dt: float, order: int = 2, d: int = 1,
                      boundary: str = "one_sided") -> np.ndarray:
    """d-th time derivative of a (T, D) trajectory sampled every dt.

    boundary="one_sided" fills the first and last rows with one-sided stencils of the same
    accuracy order; boundary="drop" leaves them NaN (the model drops those rows and reports the
    count)."""
    _check_fd(order, d, boundary)
    x = as_states(x)
    h = positive_scalar(dt, "dt")
    width = 2 * ((d + 1) // 2) - 1 + order
    need = max(width, d + order) if boundary == "one_sided" else width
    if x.shape[0] < need:
        raise ValueError(f"finite differences of order {order} for derivative {d} need at "
                         f"least {need} samples, got {x.shape[0]}")
    out = np.full_like(x, np.nan)
    for rows, offs in _stencils(x.shape[0], d, order, boundary):
        w = fornberg_weights(offs, d) / h ** d
        acc = np.zeros((rows.size, x.shape[1]))
        for k, wk in zip(offs, w):
            if wk != 0.0:
                acc += wk * x[rows + k]
        out[rows] = acc
    return out


def _check_fd(order, d, boundary):
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError(f"order must be a positive integer, got {order!r}")
    if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 1:
        raise ValueError(f"d (derivative order) must be a positive integer, got {d!r}")
    if d % 2 == 0 and order % 2 == 1:
        # PySINDy accepts this and silently delivers accuracy order-1 (upstream LD-C18).
        raise ValueError(f"an even derivative (d={d}) with odd accuracy order={order} cannot be "
                         f"reached with this stencil family; use order={order + 1}")
    if boundary not in ("one_sided", "drop"):
        raise ValueError(f"boundary must be 'one_sided' or 'drop', got {boundary!r}")


@dataclass(frozen=True)
class FiniteDifference:
    """Finite-difference time derivative (FEATURE_MATRIX DIF-03, DIF-07)."""
    order: int = 2
    d: int = 1
    boundary: str = "one_sided"

    def __post_init__(self):
        _check_fd(self.order, self.d, self.boundary)

    def __call__(self, x, dt) -> np.ndarray:
        return finite_difference(x, dt, self.order, self.d, self.boundary)

    def apply(self, x, dt):
        """Return (x_dot, x_used): x_used is the state the regression should use."""
        x = as_states(x)
        return self(x, dt), x

    def params(self) -> dict:
        return {"type": "finite_difference", "order": self.order, "d": self.d,
                "boundary": self.boundary}

    replace = replace


def savgol(x: np.ndarray, window_length: int = 11, polyorder: int = 3) -> np.ndarray:
    """Savitzky–Golay smoothing along the time axis (axis 0) of a (T, D) array."""
    from scipy.signal import savgol_filter
    if x.shape[0] < window_length:
        raise ValueError(f"Savitzky-Golay window_length={window_length} exceeds the "
                         f"{x.shape[0]} available samples")
    return savgol_filter(x, window_length=window_length, polyorder=polyorder, axis=0)


@dataclass(frozen=True)
class SmoothedFiniteDifference:
    """Smooth along time, then differentiate (DIF-09). With `regress_on_smoothed=True` (the
    PySINDy default `save_smooth=True`), the regression uses the smoothed state as well.
    `smoother`, if given, is a callable `f(x) -> x_smooth` on (T, D) arrays along axis 0."""
    order: int = 2
    d: int = 1
    boundary: str = "one_sided"
    window_length: int = 11
    polyorder: int = 3
    regress_on_smoothed: bool = True
    smoother: Callable | None = field(default=None, compare=False)

    def __post_init__(self):
        _check_fd(self.order, self.d, self.boundary)
        if self.smoother is None and not 0 <= self.polyorder < self.window_length:
            raise ValueError("need 0 <= polyorder < window_length")

    def smooth(self, x) -> np.ndarray:
        x = as_states(x)
        if self.smoother is not None:
            s = np.asarray(self.smoother(x), dtype=np.float64)
            if s.shape != x.shape:
                raise ValueError(f"smoother returned shape {s.shape}, expected {x.shape}")
            return s
        return savgol(x, self.window_length, self.polyorder)

    def apply(self, x, dt):
        xs = self.smooth(x)
        x_dot = finite_difference(xs, dt, self.order, self.d, self.boundary)
        return x_dot, (xs if self.regress_on_smoothed else as_states(x))

    def __call__(self, x, dt) -> np.ndarray:
        return self.apply(x, dt)[0]

    def params(self) -> dict:
        if self.smoother is not None:
            return {"type": "smoothed_finite_difference", "custom_smoother": True}
        return {"type": "smoothed_finite_difference", "order": self.order, "d": self.d,
                "boundary": self.boundary, "window_length": self.window_length,
                "polyorder": self.polyorder, "regress_on_smoothed": self.regress_on_smoothed}

    replace = replace


def from_params(p: dict):
    p = dict(p)
    kind = p.pop("type")
    if kind == "finite_difference":
        return FiniteDifference(**p)
    if kind == "smoothed_finite_difference":
        if p.pop("custom_smoother", False):
            raise ValueError("a custom smoother cannot be restored; pass differentiation=")
        return SmoothedFiniteDifference(**p)
    raise ValueError(f"unknown differentiation type {kind!r}")
