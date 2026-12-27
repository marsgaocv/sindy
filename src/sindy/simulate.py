"""Numerical integration with explicit status (CONTRACTS C5, PR-12).

`simulate` never returns silently truncated output: if the integrator stops early or the
state becomes non-finite, the remaining rows are NaN and the status records the failure and
the last valid time (PySINDy's `simulate` ignores `solve_ivp` failure, upstream CA-5.1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

METHODS = ("LSODA", "RK45", "RK23", "DOP853", "Radau", "BDF", "rk4")


@dataclass(frozen=True)
class RolloutStatus:
    ok: bool
    message: str
    t_last_valid: float     # time of the last finite state that was returned
    n_valid: int            # number of valid rows in `states`
    nfev: int

    def as_dict(self) -> dict:
        return dict(ok=self.ok, message=self.message, t_last_valid=self.t_last_valid,
                    n_valid=self.n_valid, nfev=self.nfev)


@dataclass(frozen=True)
class Forecast:
    t: np.ndarray           # (K,) times of the returned states
    states: np.ndarray      # (K, D); NaN after a failure
    status: RolloutStatus


def _times(t) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("t must be a 1-D array of at least two times (t[0] is the initial time)")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("t must be finite and strictly increasing")
    return t


def rk4(rhs, x0, t):
    """Classical fixed-step Runge–Kutta on the given grid. Stops at the first non-finite state."""
    x = np.empty((t.size, x0.size))
    x[0] = x0
    nfev = 0
    for k in range(t.size - 1):
        h = t[k + 1] - t[k]
        tk, xk = t[k], x[k]
        k1 = rhs(tk, xk)
        k2 = rhs(tk + h / 2, xk + h / 2 * k1)
        k3 = rhs(tk + h / 2, xk + h / 2 * k2)
        k4 = rhs(tk + h, xk + h * k3)
        nfev += 4
        x[k + 1] = xk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(x[k + 1])):
            x[k + 1:] = np.nan
            return x, nfev, f"non-finite state at t={t[k + 1]:.6g}"
    return x, nfev, ""


def simulate(rhs, x0, t, method: str = "LSODA", rtol: float = 1e-12, atol: float = 1e-12,
             **solver_options) -> Forecast:
    """Integrate dx/dt = rhs(t, x) from x0 at t[0]; return states at every time in t (row 0 = x0).

    method: a scipy.integrate.solve_ivp method name, or "rk4" (fixed step on the grid t)."""
    t = _times(t)
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    if not np.all(np.isfinite(x0)):
        raise ValueError("x0 must be finite")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    if method == "rk4":
        states, nfev, msg = rk4(lambda tt, xx: np.asarray(rhs(tt, xx), dtype=np.float64), x0, t)
    else:
        sol = solve_ivp(rhs, (t[0], t[-1]), x0, method=method, t_eval=t, rtol=rtol, atol=atol,
                        **solver_options)
        states = np.full((t.size, x0.size), np.nan)
        m = sol.y.shape[1]
        states[:m] = sol.y.T
        nfev = int(sol.nfev)
        msg = "" if sol.status == 0 and m == t.size else f"integrator stopped: {sol.message}"
    finite = np.all(np.isfinite(states), axis=1)
    n_valid = int(np.argmin(finite)) if not finite.all() else t.size
    if n_valid < t.size:
        states[n_valid:] = np.nan
        msg = msg or f"non-finite state at t={t[n_valid]:.6g}"
    status = RolloutStatus(ok=n_valid == t.size and not msg, message=msg or "success",
                           t_last_valid=float(t[n_valid - 1]), n_valid=n_valid, nfev=nfev)
    return Forecast(t, states, status)
