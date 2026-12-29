"""Numerical differentiation along the time axis of (T, D) trajectories.

The sampling of one trajectory is either a positive scalar step (uniform) or a strictly
increasing array of sample times (any spacing; irregular grids are never treated as uniform).
Finite-difference weights come from Fornberg's recursion: on integer offsets scaled by dt**d for a
uniform step, or on the actual time offsets of every stencil for a time array (vectorized over
rows). This avoids solving an ill-conditioned Vandermonde system (upstream LD-C20).
Stencil placement follows PySINDy 2.1.0 `FiniteDifference` so results agree with the reference:
centred (or left-biased for odd stencil widths) interior stencils of width
`2*((d+1)//2) - 1 + order`, and one-sided boundary stencils of width `d + order`.
On an irregular grid a stencil of width w gives accuracy order w - d for the d-th derivative,
which is `order` for odd d and `order - 1` for even d at interior points (centred symmetric
cancellation needs a uniform grid; upstream LD §4.1).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import factorial
from typing import Callable

import numpy as np

from . import _tunable
from ._validate import as_states, positive_scalar, sample_times


def fornberg_weights(offsets, d: int) -> np.ndarray:
    """Weights w such that sum_k w[k] f(x0 + z[k]) ≈ f^(d)(x0) for offsets z (Fornberg 1988).

    offsets: (n,) or (R, n) (one stencil per row, vectorized). With integer offsets the result
    approximates h**d f^(d), i.e. divide by h**d for a uniform step h."""
    z = np.asarray(offsets, dtype=np.float64)
    single = z.ndim == 1
    z = np.atleast_2d(z)
    n = z.shape[1]
    if d >= n:
        raise ValueError(f"a stencil of {n} points cannot approximate derivative order {d}")
    c = np.zeros((z.shape[0], n, d + 1))
    c[:, 0, 0] = 1.0
    c1, c4 = np.ones(z.shape[0]), z[:, 0]
    for i in range(1, n):
        mn = min(i, d)
        c2, c5, c4 = np.ones(z.shape[0]), c4, z[:, i]
        for j in range(i):
            c3 = z[:, i] - z[:, j]
            c2 = c2 * c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[:, i, k] = c1 * (k * c[:, i - 1, k - 1] - c5 * c[:, i - 1, k]) / c2
                c[:, i, 0] = -c1 * c5 * c[:, i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[:, j, k] = (c4 * c[:, j, k] - k * c[:, j, k - 1]) / c3
            c[:, j, 0] = c4 * c[:, j, 0] / c3
        c1 = c2
    return c[0, :, d] if single else c[:, :, d]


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


def finite_difference(x, dt=None, order: int = 2, d: int = 1,
                      boundary: str = "one_sided", t=None) -> np.ndarray:
    """d-th time derivative of a (T, D) trajectory.

    Sampling: `dt` (positive scalar step) or `t` (strictly increasing sample times, any spacing;
    an array passed as `dt` is read as `t`). boundary="one_sided" fills the first and last rows
    with one-sided stencils of the same width rule; boundary="drop" leaves them NaN (the model
    drops those rows and reports the count)."""
    _check_fd(order, d, boundary)
    x = as_states(x)
    if t is None and dt is not None and np.ndim(dt) == 1:
        dt, t = None, dt
    h, tt = sample_times(x.shape[0], dt=dt, t=t)
    width = 2 * ((d + 1) // 2) - 1 + order
    need = max(width, d + order) if boundary == "one_sided" else width
    if x.shape[0] < need:
        raise ValueError(f"finite differences of order {order} for derivative {d} need at "
                         f"least {need} samples, got {x.shape[0]}")
    out = np.full_like(x, np.nan)
    for rows, offs in _stencils(x.shape[0], d, order, boundary):
        if h is not None:                            # uniform: one weight vector per block
            w = np.broadcast_to(_int_weights(tuple(offs.tolist()), d) / h ** d,
                                (rows.size, offs.size))
        else:                                        # irregular: weights from actual offsets
            idx = rows[:, None] + offs[None, :]
            w = fornberg_weights(tt[idx] - tt[rows][:, None], d)
        lo, hi = int(rows[0]), int(rows[-1]) + 1     # rows are consecutive: use slices
        acc = out[lo:hi]
        acc[...] = 0.0
        for k, ok in enumerate(offs):
            wk = w[:, k]
            if h is None or wk[0] != 0.0:
                acc += wk[:, None] * x[lo + ok:hi + ok]
    return out


@lru_cache(maxsize=64)
def _int_weights(offsets: tuple, d: int) -> np.ndarray:
    """fornberg_weights on fixed integer offsets (read-only; reused by every uniform call)."""
    w = fornberg_weights(np.array(offsets), d)
    w.flags.writeable = False
    return w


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
        """Return (x_dot, x_used): x_used is the state the regression should use.
        dt: uniform step, or an array of sample times."""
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
        _tunable.check(self, "window_length", lambda w: _tunable.nonneg_int(w) and w > self.polyorder,
                       f"an integer > polyorder={self.polyorder}")
        if self.smoother is None and not _tunable.is_spec(self.window_length) and \
                not 0 <= self.polyorder < self.window_length:
            raise ValueError("need 0 <= polyorder < window_length")

    def smooth(self, x) -> np.ndarray:
        _tunable.refuse(self, "window_length")
        x = as_states(x)
        if self.smoother is not None:
            s = np.asarray(self.smoother(x), dtype=np.float64)
            if s.shape != x.shape:
                raise ValueError(f"smoother returned shape {s.shape}, expected {x.shape}")
            return s
        return savgol(x, self.window_length, self.polyorder)

    def apply(self, x, dt):
        if np.ndim(dt) == 1 and self.smoother is None and sample_times(len(dt), t=dt)[0] is None:
            raise ValueError("Savitzky-Golay smoothing assumes uniform sampling; on an irregular "
                             "time grid pass smoother= (a callable valid for that grid) or use "
                             "FiniteDifference / SavitzkyGolay, which handle irregular grids")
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


@dataclass(frozen=True)
class SavitzkyGolay:
    """Local-polynomial derivative (DIF-13; the `derivative` package's SavitzkyGolay used by
    PySINDy's `SINDyDerivative(kind="savitzky_golay")`): at each sample t_i, fit a polynomial of
    degree `order` by least squares to the samples in the window [t_i - left, t_i + right]
    (window edges snapped to the nearest sample, truncated at the ends of the trajectory) and
    return its derivative at t_i. `left`/`right` are in time units, or in samples with
    `iwindow=True`. Any sampling (uniform or irregular). The regression uses the raw state.

    Numerical method (class 2, vs the reference): the polynomial is fitted in the shifted
    variable s = t - t_i and solved by SVD least squares, so the derivative is the linear
    coefficient. The reference fits in absolute t and differentiates the power series at t_i,
    which loses accuracy when |t_i| is large relative to the window (cancellation)."""
    left: float = 0.5
    right: float = 0.5
    order: int = 3
    iwindow: bool = False

    def __post_init__(self):
        if isinstance(self.order, bool) or not isinstance(self.order, (int, np.integer)) \
                or self.order < 1:
            raise ValueError("order must be a positive integer (degree >= 1 to differentiate)")
        if not (self.left >= 0 and self.right >= 0 and self.left + self.right > 0):
            raise ValueError("left and right must be non-negative and not both zero")

    def __call__(self, x, dt) -> np.ndarray:
        x = as_states(x)
        h, tt = sample_times(x.shape[0], t=dt) if np.ndim(dt) == 1 else \
            sample_times(x.shape[0], dt=dt)
        n = x.shape[0]
        if tt is None:
            tt = h * np.arange(n)
        out = np.empty_like(x)
        for i in range(n):
            if self.iwindow:
                lo, hi = max(0, i - int(self.left)), min(n - 1, i + int(self.right))
            else:
                lo = int(np.argmin(np.abs(tt - (tt[i] - self.left))))
                hi = int(np.argmin(np.abs(tt - (tt[i] + self.right))))
            if hi - lo < self.order:
                raise ValueError(f"window at sample {i} has {hi - lo + 1} points, fewer than "
                                 f"order + 1 = {self.order + 1}; widen left/right")
            s = tt[lo:hi + 1] - tt[i]
            v = np.vander(s, self.order + 1, increasing=True)
            coef = np.linalg.lstsq(v, x[lo:hi + 1], rcond=None)[0]
            out[i] = coef[1]
        return out

    def apply(self, x, dt):
        x = as_states(x)
        return self(x, dt), x

    def params(self) -> dict:
        return {"type": "savitzky_golay", "left": self.left, "right": self.right,
                "order": self.order, "iwindow": self.iwindow}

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
    if kind == "savitzky_golay":
        return SavitzkyGolay(**p)
    raise ValueError(f"unknown differentiation type {kind!r}")
