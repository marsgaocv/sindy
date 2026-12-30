"""Numerical integration with explicit status (CONTRACTS C5, PR-12).

`simulate` never returns silently truncated output: if the integrator stops early or the
state becomes non-finite, the remaining rows are NaN and the status records the failure and
the last valid time (PySINDy's `simulate` ignores `solve_ivp` failure, upstream CA-5.1).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate

METHODS = ("LSODA", "RK45", "RK23", "DOP853", "Radau", "BDF", "rk4")


@dataclass(frozen=True)
class RolloutStatus:
    ok: bool
    message: str
    t_last_valid: float     # time of the last finite state returned (t[0] if only x0)
    n_valid: int            # number of valid rows in `states`
    nfev: int

    def as_dict(self) -> dict:
        return dict(ok=self.ok, message=self.message, t_last_valid=self.t_last_valid,
                    n_valid=self.n_valid, nfev=self.nfev)


def _as_array(states, dtype=None, copy=None):
    """np.asarray(result) gives the states (M8c U5); copy=False is honoured when possible."""
    a = np.asarray(states)
    if a.dtype == object:
        raise ValueError("ragged states (members of different lengths) have no array form: "
                         "use result[i].x")
    if dtype is not None and a.dtype != dtype:
        if copy is False:
            raise ValueError("np.asarray(result, dtype, copy=False) would need a copy")
        return a.astype(dtype)
    return a.copy() if copy else a


@dataclass(frozen=True)
class Forecast:
    t: np.ndarray           # (K,) times of the returned states
    states: np.ndarray      # (K, D); NaN after a failure
    status: RolloutStatus

    @property
    def x(self) -> np.ndarray:
        """The states (alias of `states`, API v2)."""
        return self.states

    @property
    def ok(self) -> bool:
        return self.status.ok

    def __array__(self, dtype=None, copy=None):
        return _as_array(self.states, dtype, copy)


def _times(t) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("t must be a 1-D array of at least two times (t[0] is the initial time)")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("t must be finite and strictly increasing")
    return t


def _nan_factorization(e: Exception) -> bool:
    """Radau/BDF factorize the iteration matrix; with a non-finite state SciPy raises from
    lu_factor. Only that case is a rollout failure; any other error (e.g. a bug in the user's
    rhs) propagates (review M3-m-9)."""
    return isinstance(e, np.linalg.LinAlgError) or (
        isinstance(e, ValueError) and "infs or NaNs" in str(e))


def _stage_end(t1, left):
    """Time of the last RK4 stage: t_{k+1}, or its left limit for piecewise-constant (zero-order
    hold) inputs, so a step [t_k, t_{k+1}] sees the held value u_k in every stage (review M4 M-2)."""
    return float(np.nextafter(t1, -np.inf)) if left else t1


def rk4(rhs, x0, t, left_end: bool = False):
    """Classical fixed-step Runge–Kutta on the given grid. Stops at the first non-finite state.
    left_end: evaluate the last stage at the left limit of t_{k+1} (zero-order-hold controls)."""
    x = np.empty((t.size, x0.size))
    x[0] = x0
    nfev = 0
    for k in range(t.size - 1):
        h = t[k + 1] - t[k]
        tk, xk = t[k], x[k]
        k1 = rhs(tk, xk)
        k2 = rhs(tk + h / 2, xk + h / 2 * k1)
        k3 = rhs(tk + h / 2, xk + h / 2 * k2)
        k4 = rhs(_stage_end(t[k + 1], left_end), xk + h * k3)
        nfev += 4
        x[k + 1] = xk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(x[k + 1])):
            x[k + 1:] = np.nan
            return x, nfev, f"non-finite state at t={t[k + 1]:.6g}"
    return x, nfev, ""


def _adaptive(rhs, x0, t, method, rtol, atol, max_abs, max_steps, options):
    """The solve_ivp stepping loop (same steps and t_eval interpolation as solve_ivp), plus
    guards: stop when the derivative at x0 is non-finite, when the state is non-finite or
    |x|_inf exceeds max_abs, when Radau/BDF cannot factorize a non-finite iteration matrix, or
    after max_steps steps.
    Without such guards an adaptive solver approaching a finite-time singularity takes ever
    smaller steps forever."""
    out = np.full((t.size, x0.size), np.nan)
    out[0] = x0
    # A non-finite derivative at x0 makes SciPy's initial step size NaN and the explicit RK
    # solvers then loop forever inside step(); non-finite trial stages later on are handled by
    # SciPy itself (the step is rejected and shrunk), so only the start is checked (M3-M-2b).
    f0 = np.asarray(rhs(t[0], x0), dtype=np.float64)
    if not np.all(np.isfinite(f0)):
        return out, 1, f"non-finite derivative at the initial state (t={t[0]:.6g})"
    solver = getattr(integrate, method)(rhs, t[0], x0, t[-1], rtol=rtol, atol=atol, **options)
    i, steps, msg = 1, 0, ""
    while solver.status == "running":
        t_old = solver.t
        try:
            m = solver.step()
        except (ValueError, np.linalg.LinAlgError) as e:
            if not _nan_factorization(e):
                raise
            msg = f"non-finite state after t={t_old:.6g} ({method} factorization failed)"
            break
        steps += 1
        if solver.status == "failed":
            msg = f"integrator failed at t={solver.t:.6g}: {m}"
            break
        j = np.searchsorted(t, solver.t, side="right")
        if j > i:
            out[i:j] = solver.dense_output()(t[i:j]).T
            i = j
        if not np.all(np.isfinite(solver.y)) or np.max(np.abs(solver.y)) > max_abs:
            msg = (f"non-finite state near t={solver.t:.6g}" if not np.all(np.isfinite(solver.y))
                   else f"state left the bound |x| <= {max_abs:.3g} near t={solver.t:.6g} "
                        "(divergence)")
            out[i:] = np.nan
            if i and np.max(np.abs(out[i - 1])) > max_abs:
                out[i - 1] = np.nan
            break
        if steps >= max_steps and solver.status == "running":
            msg = f"max_steps={max_steps} reached at t={solver.t:.6g} (previous t {t_old:.6g})"
            break
    return out, int(solver.nfev), msg


def simulate(rhs, x0, t, method: str = "LSODA", rtol: float = 1e-12, atol: float = 1e-12,
             max_abs: float = 1e10, max_steps: int = 1_000_000, left_end: bool = False,
             **solver_options) -> Forecast:
    """Integrate dx/dt = rhs(t, x) from x0 at t[0]; return states at every time in t (row 0 = x0).

    method: a scipy.integrate solver name (LSODA, RK45, ...) or "rk4" (fixed step on the grid t).
    The rollout stops, and the status reports a failure, if |x|_inf exceeds max_abs or the
    adaptive solver needs more than max_steps steps. left_end (rk4 only): evaluate the last
    stage of each step at the left limit of the step end (piecewise-constant inputs)."""
    t = _times(t)
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    if not np.all(np.isfinite(x0)):
        raise ValueError("x0 must be finite")
    if np.max(np.abs(x0), initial=0.0) > max_abs:
        raise ValueError(f"|x0| exceeds max_abs={max_abs:.3g}")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    if method == "rk4":
        states, nfev, msg = rk4(lambda tt, xx: np.asarray(rhs(tt, xx), dtype=np.float64), x0, t,
                                left_end)
    else:
        states, nfev, msg = _adaptive(rhs, x0, t, method, rtol, atol, max_abs, max_steps,
                                      solver_options)
    with np.errstate(invalid="ignore"):
        over = np.any(np.abs(states) > max_abs, axis=1) & np.all(np.isfinite(states), axis=1)
    states[over] = np.nan
    finite = np.all(np.isfinite(states), axis=1)
    n_valid = int(np.argmin(finite)) if not finite.all() else t.size
    if n_valid < t.size:
        states[n_valid:] = np.nan
        # same wording as rk4_batch (review M4 n-1)
        msg = msg or (f"state left the bound |x| <= {max_abs:.3g} at t={t[n_valid]:.6g} "
                      "(divergence)" if over[n_valid] else f"non-finite state at t={t[n_valid]:.6g}")
    status = RolloutStatus(ok=n_valid == t.size and not msg, message=msg or "success",
                           t_last_valid=float(t[n_valid - 1]), n_valid=n_valid, nfev=nfev)
    return Forecast(t, states, status)


@dataclass(frozen=True)
class BatchForecast:
    """Forecasts of M members on one common time grid."""
    t: np.ndarray                   # (K,)
    states: np.ndarray              # (M, K, D); NaN after each member's failure
    status: tuple                   # M RolloutStatus

    @property
    def x(self) -> np.ndarray:
        """The states (alias of `states`, API v2): (M, K, D), or (B, M, K, D) with all_pairs."""
        return self.states

    @property
    def ok(self) -> bool:
        flat = [s for g in self.status for s in (g if isinstance(g, tuple) else (g,))]
        return all(s.ok for s in flat)

    def __len__(self) -> int:
        return self.states.shape[0]

    def __array__(self, dtype=None, copy=None):
        return _as_array(self.states, dtype, copy)

    def __getitem__(self, m: int):
        t = self.t if self.t.ndim == 1 else self.t[m]
        if self.states.ndim > 3:                     # all_pairs: member m's batch
            return BatchForecast(t, self.states[m], self.status[m])
        return Forecast(t, self.states[m], self.status[m])


def _finish(states, t, nfev, msgs):
    """Per-member status for a (M, K, D) rollout; rows after the first invalid one are NaN."""
    out = []
    for m in range(states.shape[0]):
        finite = np.all(np.isfinite(states[m]), axis=1)
        n_valid = int(np.argmin(finite)) if not finite.all() else t.size
        states[m, n_valid:] = np.nan
        msg = msgs[m] or ("" if n_valid == t.size else f"non-finite state at t={t[n_valid]:.6g}")
        out.append(RolloutStatus(ok=n_valid == t.size and not msg, message=msg or "success",
                                 t_last_valid=float(t[n_valid - 1]), n_valid=n_valid,
                                 nfev=int(nfev)))
    return tuple(out)


def _check_batch(x0, t, max_abs):
    t = _times(t)
    x0 = np.atleast_2d(np.asarray(x0, dtype=np.float64))
    if x0.ndim != 2 or not np.all(np.isfinite(x0)):
        raise ValueError("initial states must be a finite (M, D) array")
    if np.max(np.abs(x0), initial=0.0) > max_abs:
        raise ValueError(f"|x0| exceeds max_abs={max_abs:.3g}")
    return x0, t


def rk4_batch(rhs, x0, t, max_abs: float = 1e10, left_end: bool = False) -> BatchForecast:
    """Fixed-step RK4 for M members at once: rhs(t, X) maps (M, D) states to (M, D) derivatives
    row by row. Each member stops (NaN from then on) at its first non-finite state or when
    |x|_inf > max_abs; other members are unaffected (rows never mix)."""
    x0, t = _check_batch(x0, t, max_abs)
    m = x0.shape[0]
    x = np.full((m, t.size, x0.shape[1]), np.nan)
    x[:, 0] = x0
    msgs = [""] * m
    alive = np.ones(m, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(t.size - 1):
            h = t[k + 1] - t[k]
            tk, xk = t[k], x[:, k]
            k1 = rhs(tk, xk)
            k2 = rhs(tk + h / 2, xk + h / 2 * k1)
            k3 = rhs(tk + h / 2, xk + h / 2 * k2)
            k4 = rhs(_stage_end(t[k + 1], left_end), xk + h * k3)
            nxt = xk + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            bad = alive & ~(np.all(np.isfinite(nxt), axis=1) &
                            (np.max(np.abs(nxt), axis=1) <= max_abs))
            for i in np.flatnonzero(bad):
                msgs[i] = (f"non-finite state at t={t[k + 1]:.6g}" if not np.all(np.isfinite(nxt[i]))
                           else f"state left the bound |x| <= {max_abs:.3g} at t={t[k + 1]:.6g} "
                                "(divergence)")
            alive &= ~bad
            nxt[~alive] = np.nan
            x[:, k + 1] = nxt
            if not alive.any():
                break
    return BatchForecast(t, x, _finish(x, t, 4 * (t.size - 1), msgs))


def iterate(step, x0, steps: int, max_abs: float = 1e10, stop=None):
    """Discrete-time rollout x_{k+1} = step(k, X_k) for M members ((M, D) arrays).

    Returns (states (M, steps + 1, D) with row 0 = x0, statuses). A member stops at its first
    non-finite state, when |x|_inf > max_abs, or when stop(x) is true for its new state (then
    that state is kept and the status says why); later rows are NaN."""
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    x0 = np.atleast_2d(np.asarray(x0, dtype=np.float64))
    if not np.all(np.isfinite(x0)):
        raise ValueError("initial states must be finite")
    if np.max(np.abs(x0), initial=0.0) > max_abs:
        raise ValueError(f"|x0| exceeds max_abs={max_abs:.3g}")
    m = x0.shape[0]
    x = np.full((m, steps + 1, x0.shape[1]), np.nan)
    x[:, 0] = x0
    alive = np.ones(m, dtype=bool)
    msgs, n_valid = [""] * m, np.full(m, steps + 1)
    nfev = np.zeros(m, dtype=int)           # map evaluations per member (review M4 n-3)
    with np.errstate(over="ignore", invalid="ignore"):
        for k in range(steps):
            nxt = np.asarray(step(k, x[:, k]), dtype=np.float64)
            nfev[alive] += 1
            for i in np.flatnonzero(alive):
                if not np.all(np.isfinite(nxt[i])) or np.max(np.abs(nxt[i])) > max_abs:
                    msgs[i] = (f"non-finite state at step {k + 1}" if not np.all(np.isfinite(nxt[i]))
                               else f"state left the bound |x| <= {max_abs:.3g} at step {k + 1} "
                                    "(divergence)")
                    alive[i], n_valid[i] = False, k + 1
                elif stop is not None and stop(nxt[i]):
                    x[i, k + 1] = nxt[i]
                    msgs[i] = f"stop condition met at step {k + 1}"
                    alive[i], n_valid[i] = False, k + 2
            x[alive, k + 1] = nxt[alive]
            if not alive.any():
                break
    status = tuple(RolloutStatus(ok=not msgs[i] or msgs[i].startswith("stop condition"),
                                 message=msgs[i] or "success", t_last_valid=float(n_valid[i] - 1),
                                 n_valid=int(n_valid[i]), nfev=int(nfev[i]))
                   for i in range(m))
    return x, status
