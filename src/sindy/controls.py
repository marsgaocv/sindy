"""Control inputs for forecasting (CTL-04, CTL-05, PR-13; Q-13 / D-0014).

A control for a continuous-time forecast is a function u(t) -> (n_u,). It is built from
  - a callable (used as given; its output shape is checked on every call), or
  - samples U (K, n_u) at strictly increasing times tu (K,), interpolated by
      "linear" (default), "zoh" (zero-order hold: the value of the latest sample at or before t)
      or "cubic" (not-a-knot cubic spline, scipy interp1d(kind="cubic") semantics; needs K >= 4).
Interpolated controls never extrapolate: evaluating outside [tu[0], tu[-1]] raises, so a forecast
cannot silently run on invented inputs (PySINDy extrapolates and drops the last output time,
upstream CA-5.13, CA-5.17).
"""
from __future__ import annotations

import numpy as np

KINDS = ("linear", "zoh", "cubic")


class ControlRangeError(ValueError):
    """A control was evaluated outside the times at which it is known."""


def _check_u(v, n_u, where):
    a = np.asarray(v, dtype=np.float64).reshape(-1)
    if a.shape != (n_u,):
        raise ValueError(f"control function returned shape {np.shape(v)} at {where}; expected "
                         f"{n_u} value(s)")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"control function returned non-finite values at {where}")
    return a


def interpolate(tu, u, kind: str = "linear"):
    """u(t) from samples: tu (K,) strictly increasing, u (K,) or (K, n_u)."""
    if kind not in KINDS:
        raise ValueError(f"control interpolation must be one of {KINDS}, got {kind!r}")
    tu = np.asarray(tu, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    if u.ndim == 1:
        u = u[:, None]
    if tu.ndim != 1 or u.ndim != 2 or u.shape[0] != tu.shape[0]:
        raise ValueError(f"control samples {u.shape} do not match their times {tu.shape}")
    if tu.size < 2 or np.any(np.diff(tu) <= 0) or not np.all(np.isfinite(tu)):
        raise ValueError("control times must be finite, strictly increasing, at least two")
    if not np.all(np.isfinite(u)):
        raise ValueError("control samples must be finite (missing inputs are not supported)")
    lo, hi = tu[0], tu[-1]
    slack = 1e-12 * max(abs(lo), abs(hi), hi - lo)
    if kind == "cubic":
        if tu.size < 4:
            raise ValueError("cubic control interpolation needs at least 4 samples")
        from scipy.interpolate import make_interp_spline
        spl = make_interp_spline(tu, u, k=3)

    def f(t):
        t = float(t)
        if t < lo - slack or t > hi + slack:
            raise ControlRangeError(f"control requested at t={t:.6g}, outside the known range "
                                    f"[{lo:.6g}, {hi:.6g}] (no extrapolation)")
        t = min(max(t, lo), hi)
        if kind == "zoh":
            return u[max(int(np.searchsorted(tu, t, side="right")) - 1, 0)].copy()
        if kind == "linear":
            j = min(max(int(np.searchsorted(tu, t, side="right")) - 1, 0), tu.size - 2)
            w = (t - tu[j]) / (tu[j + 1] - tu[j])
            return (1 - w) * u[j] + w * u[j + 1]
        return np.asarray(spl(t), dtype=np.float64).reshape(-1)

    f.n_inputs = u.shape[1]
    f.kind = kind
    f.knots = tu
    return f


def jumps_inside(f, t):
    """Zero-order-hold sample times strictly inside the forecast span that are not forecast
    times (where a fixed-step method cannot respect the jump; review M4 N-R1)."""
    knots = getattr(f, "knots", None)
    if getattr(f, "kind", None) != "zoh" or knots is None:
        return np.empty(0)
    tol = 1e-12 * max(abs(t[0]), abs(t[-1]), t[-1] - t[0])
    k = knots[(knots > t[0] + tol) & (knots < t[-1] - tol)]
    near = np.abs(t[np.clip(np.searchsorted(t, k), 0, t.size - 1)] - k)
    near = np.minimum(near, np.abs(t[np.clip(np.searchsorted(t, k) - 1, 0, t.size - 1)] - k))
    return k[near > tol]


def held_on(f, t):
    """A zero-order-hold control f as seen by a solver stepping on grid t: on [t_k, t_k+1) it
    returns f at the interval midpoint, so sample times within rounding of a grid point cannot
    make a stage read the previous sample (review M4 N-R3)."""
    t = np.asarray(t, dtype=np.float64)
    mid = 0.5 * (t[:-1] + t[1:])

    def g(tt):
        k = min(max(int(np.searchsorted(t, tt, side="right")) - 1, 0), t.size - 2)
        return f(mid[k])
    g.kind, g.knots, g.n_inputs = "zoh", getattr(f, "knots", None), getattr(f, "n_inputs", None)
    return g


def at_grid(f, t):
    """f, but a stage time at the left limit of a grid point (rk4 with a held control in the
    same batch) is evaluated at the grid point itself."""
    t = np.asarray(t, dtype=np.float64)

    def g(tt):
        k = int(np.searchsorted(t, tt))
        return f(t[k] if k < t.size and tt == np.nextafter(t[k], -np.inf) else tt)
    g.kind, g.knots, g.n_inputs = getattr(f, "kind", None), getattr(f, "knots", None), \
        getattr(f, "n_inputs", None)
    return g


def as_function(u, n_u: int, t=None, kind: str = "linear"):
    """Normalize a forecast control to a checked callable u(t) -> (n_u,).

    u: callable, or samples at the forecast times `t` (shape (len(t), n_u) or (len(t),))."""
    if u is None:
        raise ValueError(f"the model was fitted with {n_u} control input(s); pass u= (a "
                         "callable u(t) or samples at the forecast times)")
    if callable(u):
        def f(tt):
            return _check_u(u(tt), n_u, f"t={tt:.6g}")
        # keep the hold semantics of an interpolate_control callable (review M4 N-R1)
        f.kind, f.knots = getattr(u, "kind", None), getattr(u, "knots", None)
        return f
    a = np.asarray(u, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[1] != n_u:
        raise ValueError(f"u has {a.shape[1]} column(s), the model has {n_u} control input(s)")
    if t is None or a.shape[0] != len(t):
        raise ValueError(f"sampled u must have one row per forecast time including the initial "
                         f"time ({None if t is None else len(t)}), got {a.shape[0]}")
    return interpolate(t, a, kind)
