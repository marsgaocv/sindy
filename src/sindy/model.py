"""The fitted model: SINDy (continuous time, ODE).

Pipeline: validate → differentiate within each trajectory → Θ = library(x_used) →
drop rows without a derivative (boundary="drop") → optimizer.fit(Θ, Ẋ) → Ξ (P×D).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

from . import differentiation as _diff
from . import libraries as _lib
from . import optimizers as _opt
from ._validate import as_states, names as _names, time_step, unsupported
from .simulate import Forecast, RolloutStatus, simulate


class NotFittedError(ValueError, AttributeError):
    """Raised when a fitted-model attribute is used before `fit` (MOD-09)."""


@dataclass(frozen=True)
class FitStatus:
    solver: _opt.SolverStatus
    n_samples: int              # regression rows used
    n_dropped: int              # rows without a derivative (boundary="drop"), not used
    n_trajectories: int
    derivatives_supplied: bool
    regressed_on_smoothed: bool

    @property
    def ok(self) -> bool:
        return self.solver.ok

    def as_dict(self) -> dict:
        return {"solver": self.solver.as_dict(), "n_samples": self.n_samples,
                "n_dropped": self.n_dropped, "n_trajectories": self.n_trajectories,
                "derivatives_supplied": self.derivatives_supplied,
                "regressed_on_smoothed": self.regressed_on_smoothed}


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination averaged uniformly over outputs (scikit-learn default)."""
    y_true = np.asarray(y_true, dtype=np.float64).reshape(len(y_true), -1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(len(y_pred), -1)
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 0, 1 - ss_res / ss_tot, np.where(ss_res == 0, 1.0, 0.0))
    return float(np.mean(r2))


def rmse(a, b) -> float:
    """Root mean square over all entries: ||a - b||_F / sqrt(a.size)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _is_multi(x) -> bool:
    """A list/tuple of arrays is a list of trajectories. A nested list of numbers is ambiguous
    (one trajectory, or many tiny ones?) and is refused (PySINDy fails obscurely, BUG-0043)."""
    if not isinstance(x, (list, tuple)):
        return False
    if not all(isinstance(xi, np.ndarray) for xi in x):
        raise TypeError("a list/tuple is read as a list of trajectories and must contain arrays; "
                        "for one trajectory pass np.asarray(x) with shape (T, D)")
    return True


class SINDy:
    """Sparse identification of nonlinear dynamics, continuous time.

    library, optimizer, differentiation: immutable configuration objects (or duck-typed
    equivalents providing the same methods). Defaults: Polynomial(2), STLSQ(), FiniteDifference().
    """

    def __init__(self, library=None, optimizer=None, differentiation=None):
        self.library = _lib.Polynomial(2) if library is None else library
        self.optimizer = _opt.STLSQ() if optimizer is None else optimizer
        self.differentiation = _diff.FiniteDifference() if differentiation is None else differentiation
        self._fit = None
        self._rhs_cache = None

    # ------------------------------------------------------------------ fitting
    def fit(self, x, dt=None, t=None, x_dot=None, feature_names=None, time_unit=None) -> "SINDy":
        """Fit on one trajectory (T, D) or a list of trajectories (pooled `shared` mode).

        Exactly one of dt (scalar, or one per trajectory) and t (sample times, or one array per
        trajectory) is required. x_dot, if given, replaces numerical differentiation."""
        xs = list(x) if _is_multi(x) else [x]
        if not xs:
            raise ValueError("no trajectories given")
        xs = [as_states(xi, f"x[{i}]" if _is_multi(x) else "x") for i, xi in enumerate(xs)]
        d = xs[0].shape[1]
        if any(xi.shape[1] != d for xi in xs):
            raise ValueError("all trajectories must have the same number of state variables")
        dts = self._resolve_dt(xs, dt, t, multi=_is_multi(x))
        used, xds = self._derivatives(xs, dts, x_dot, multi=_is_multi(x))
        names = _names(feature_names, d)
        thetas, targets, dropped = [], [], 0
        for xu, xd in zip(used, xds):
            keep = np.all(np.isfinite(xd), axis=1)
            dropped += int(np.sum(~keep))
            thetas.append(self.library.transform(xu)[keep])
            targets.append(xd[keep])
        theta, y = np.vstack(thetas), np.vstack(targets)
        if theta.shape[0] == 0:
            raise ValueError("no samples left after dropping boundary rows")
        res = self.optimizer.fit(theta, y)
        _opt.warn_if_not_converged(type(self.optimizer).__name__, res.status)
        smoothed = x_dot is None and bool(getattr(self.differentiation, "regress_on_smoothed", False))
        status = FitStatus(res.status, theta.shape[0], dropped, len(xs), x_dot is not None,
                           smoothed)
        self._fit = {
            "coef": np.array(res.coef, dtype=np.float64), "support": np.array(res.support, bool),
            "feature_names": names, "terms": self.library.terms(d),
            "term_names": self.library.names(names), "dt": dts[0] if len(dts) == 1 else dts,
            "time_unit": time_unit, "status": status, "n_state": d,
        }
        if self._fit["coef"].shape != (len(self._fit["terms"]), d):
            raise RuntimeError("optimizer returned coefficients of the wrong shape")
        self._rhs_cache = None
        return self

    def _derivatives(self, xs, dts, x_dot, multi):
        """(states the library is evaluated on, derivative targets), one pair per trajectory."""
        if x_dot is None:
            pairs = [self.differentiation.apply(xi, h) for xi, h in zip(xs, dts)]
            return [p[1] for p in pairs], [p[0] for p in pairs]
        xds = list(x_dot) if multi else [x_dot]
        if len(xds) != len(xs):
            raise ValueError("x_dot must have one array per trajectory")
        xds = [as_states(v, "x_dot") for v in xds]
        for xi, v in zip(xs, xds):
            if v.shape != xi.shape:
                raise ValueError(f"x_dot shape {v.shape} does not match x shape {xi.shape}")
        return xs, xds

    @staticmethod
    def _resolve_dt(xs, dt, t, multi):
        n = len(xs)
        if dt is not None and t is not None:
            raise ValueError("pass exactly one of dt or t")
        if dt is None and t is None:
            raise ValueError("the sampling interval is required: pass dt= or t= (PySINDy's "
                             "silent default t=1 was removed upstream too)")
        if multi:
            src = dt if dt is not None else t
            if dt is not None and np.ndim(dt) == 0:
                return [time_step(xi.shape[0], dt=dt) for xi in xs]
            if not isinstance(src, (list, tuple)) or len(src) != n:
                raise ValueError("for a list of trajectories pass a scalar dt, or a list with one "
                                 "dt or t per trajectory")
            return [time_step(xi.shape[0], dt=s) if dt is not None else time_step(xi.shape[0], t=s)
                    for xi, s in zip(xs, src)]
        return [time_step(xs[0].shape[0], dt=dt, t=t)]

    # ------------------------------------------------------------------ fitted attributes
    def _get(self, key):
        if self._fit is None:
            raise NotFittedError("this SINDy model is not fitted yet; call fit() first")
        return self._fit[key]

    @property
    def coefficients(self) -> np.ndarray:
        """Ξ with shape (P, D): rows follow `terms`, columns follow `feature_names`."""
        return self._get("coef").copy()

    @property
    def support(self) -> np.ndarray:
        return self._get("support").copy()

    @property
    def terms(self) -> list:
        return list(self._get("terms"))

    @property
    def term_names(self) -> list[str]:
        return list(self._get("term_names"))

    @property
    def feature_names(self) -> list[str]:
        return list(self._get("feature_names"))

    @property
    def status(self) -> FitStatus:
        return self._get("status")

    @property
    def dt(self):
        return self._get("dt")

    @property
    def time_unit(self):
        """Unit of `dt` as given to fit (recorded and printed; never used in arithmetic)."""
        return self._get("time_unit")

    @property
    def complexity(self) -> int:
        """Number of selected (term, equation) pairs, from the explicit support (MOD-06)."""
        return int(self._get("support").sum())

    def params(self) -> dict:
        return {"library": self.library.params(), "optimizer": self.optimizer.params(),
                "differentiation": self.differentiation.params()}

    # ------------------------------------------------------------------ prediction
    def predict_derivative(self, x):
        """dx/dt predicted by the model at the given states (T, D), or a list of them."""
        if _is_multi(x):
            return [self.predict_derivative(xi) for xi in x]
        x = as_states(x)
        if x.shape[1] != self._get("n_state"):
            raise ValueError(f"model has {self._get('n_state')} state variables, got {x.shape[1]}")
        return self.library.transform(x) @ self._get("coef")

    def rhs(self):
        """Right-hand side f(t, x) evaluating only active terms (PR-14)."""
        if self._rhs_cache is not None:
            return self._rhs_cache
        coef = self._get("coef")
        cols = np.flatnonzero(np.any(coef != 0, axis=1))
        c = coef[cols]
        d = self._get("n_state")
        if isinstance(self.library, _lib.Polynomial):
            e = self.library.exponents(d)[cols].astype(np.float64)

            def f(t, x):
                return np.prod(np.power(x, e), axis=1) @ c
        elif cols.size == 0:
            def f(t, x):
                return np.zeros(d)
        else:
            lib = self.library

            def f(t, x):
                return lib.transform(np.asarray(x)[None, :], cols)[0] @ c
        self._rhs_cache = f
        return f

    def forecast(self, x0, steps: int | None = None, t=None, method: str = "LSODA",
                 rtol: float = 1e-12, atol: float = 1e-12, include_initial: bool = False,
                 **solver_options) -> Forecast:
        """Integrate the model from state x0.

        Give either `steps` (uses the fitted dt; times dt, 2dt, ..., steps·dt after x0) or `t`
        (t[0] is the time of x0). By default only future states are returned (PR-08)."""
        x0 = np.asarray(x0, dtype=np.float64)
        if x0.ndim == 2 and x0.shape[0] == 1:
            x0 = x0[0]
        if x0.ndim != 1:
            raise unsupported("PR-08", "batched initial conditions", "M4")
        if x0.shape[0] != self._get("n_state"):
            raise ValueError(f"x0 has {x0.shape[0]} entries, the model has {self._get('n_state')}")
        if (steps is None) == (t is None):
            raise ValueError("pass exactly one of steps or t")
        if steps is not None:
            h = self._get("dt")
            if isinstance(h, list):
                if len(set(h)) != 1:
                    raise ValueError("trajectories had different dt; pass t= explicitly")
                h = h[0]
            if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
                raise ValueError("steps must be a positive integer")
            t = h * np.arange(steps + 1)
        out = simulate(self.rhs(), x0, t, method=method, rtol=rtol, atol=atol, **solver_options)
        if include_initial:
            return out
        st = out.status
        return Forecast(out.t[1:], out.states[1:],
                        RolloutStatus(st.ok, st.message, st.t_last_valid, max(st.n_valid - 1, 0),
                                      st.nfev))

    # ------------------------------------------------------------------ scoring
    def _targets(self, x, dt, t, x_dot):
        x = as_states(x)
        if x_dot is not None:
            xd = as_states(x_dot, "x_dot")
            if xd.shape != x.shape:
                raise ValueError("x_dot shape does not match x")
            return x, xd
        h = time_step(x.shape[0], dt=dt, t=t)
        xd, used = self.differentiation.apply(x, h)
        return used, xd

    def score(self, x, dt=None, t=None, x_dot=None) -> float:
        """Derivative-level R² (uniform average over outputs). The prediction is evaluated on the
        same state used to form the target (the smoothed state when the differentiator smooths;
        PySINDy predicts on the raw state instead, upstream CA-5.15)."""
        used, xd = self._targets(x, dt, t, x_dot)
        keep = np.all(np.isfinite(xd), axis=1)
        return r2_score(xd[keep], self.predict_derivative(used)[keep])

    def rollout_error(self, x, dt=None, t=None, **forecast_kw) -> dict:
        """Forecast from x[0] over the sampling times of x and compare with x (PR-30, basic).
        rmse = ||X̂ - X||_F/sqrt(K·D) over valid rows; nrmse = rmse / std(X)."""
        x = as_states(x, min_samples=2)
        if t is None:
            t = time_step(x.shape[0], dt=dt) * np.arange(x.shape[0])
        f = self.forecast(x[0], t=t, include_initial=True, **forecast_kw)
        n = f.status.n_valid
        e = rmse(f.states[:n], x[:n])
        return {"rmse": e, "nrmse": e / float(np.std(x)) if np.std(x) > 0 else float("nan"),
                "ok": f.status.ok, "t_last_valid": f.status.t_last_valid, "n_valid": n}

    # ------------------------------------------------------------------ display
    def equations(self, precision: int = 3) -> list[str]:
        """Right-hand sides as strings, e.g. '-10.000 x0 + 10.000 x1' (PySINDy format). Terms
        whose coefficient rounds to zero at this precision are hidden; summary() counts them."""
        coef, tn = self._get("coef"), self._get("term_names")
        out = []
        for j in range(coef.shape[1]):
            parts = [f"{c: .{precision}f} {n}" for c, n in zip(coef[:, j], tn)
                     if np.round(c, precision) != 0]
            out.append(" + ".join(parts) if parts else f"{0: .{precision}f}")
        return out

    def print(self, precision: int = 3, lhs=None, file=None) -> None:
        names = lhs if lhs is not None else [f"({n})'" for n in self._get("feature_names")]
        for name, eq in zip(names, self.equations(precision), strict=True):
            print(f"{name} = {eq}", file=file or sys.stdout)

    def summary(self, precision: int = 3) -> str:
        st = self.status
        s = st.solver
        coef = self._get("coef")
        hidden = int(np.sum((coef != 0) & (np.round(coef, precision) == 0)))
        lines = ["SINDy model (continuous time)"]
        for n, eq in zip(self._get("feature_names"), self.equations(precision)):
            lines.append(f"  ({n})' = {eq}")
        lines += [
            f"terms: {coef.shape[0]} candidates, {self.complexity} selected"
            + (f", {hidden} nonzero hidden by rounding at precision {precision}" if hidden else ""),
            f"solver: {type(self.optimizer).__name__} {s.state} after {s.iterations} iteration(s)"
            + (f" ({s.message})" if s.message else ""),
            f"conditioning: rank {list(s.rank)} of {list(s.n_columns)} columns, "
            f"cond {[float(f'{c:.3g}') for c in s.cond]}"
            + ("  RANK DEFICIENT" if s.rank_deficient else ""),
        ]
        if s.near_threshold:
            lines.append(f"near threshold (within 10%): {len(s.near_threshold)} coefficient(s)")
        if s.column_scale is not None:
            lines.append("columns normalized for the solve; coefficients shown in physical units")
        lines += [
            f"data: {st.n_trajectories} trajectory(ies), {st.n_samples} rows used, "
            f"{st.n_dropped} boundary rows dropped, dt={self._get('dt')}"
            + (f" {self._get('time_unit')}" if self._get("time_unit") else ""),
            "derivatives: " + ("supplied" if st.derivatives_supplied else
                               f"{self.differentiation.params().get('type')}, regression on "
                               + ("smoothed" if st.regressed_on_smoothed else "raw") + " state"),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (f"SINDy(library={self.library!r}, optimizer={self.optimizer!r}, "
                f"differentiation={self.differentiation!r})")


def fit(x, dt=None, t=None, *, library=None, optimizer=None, differentiation=None,
        **fit_kw) -> SINDy:
    """One-call fit with default components (PR-20): `sindy.fit(X, dt=0.01)`."""
    return SINDy(library, optimizer, differentiation).fit(x, dt=dt, t=t, **fit_kw)
