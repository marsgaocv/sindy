"""Fitted models: SINDy (continuous time) and DiscreteSINDy (discrete time), ODE.

Pipeline per trajectory (plan §6.2, PR-06): validate → form targets **within** the trajectory
(derivatives for SINDy, next states for DiscreteSINDy) → Θᵢ = library([xᵢ, uᵢ]) → drop rows
without a target (boundary="drop"). Then, by `mode`:
  shared          one Ξ (P×D) fitted on the stacked rows (equal sample weights by default,
                  weights="trajectories" gives every trajectory the same total weight);
  independent     one Ξᵢ per trajectory, coefficients (B, P, D), each fitted exactly as a
                  single-trajectory model would be;
  shared_support  one support (P×D) common to all trajectories, coefficients (B, P, D)
                  (group-thresholded STLSQ, `STLSQ.fit_group`).
Inputs: one trajectory (T, D), a list of trajectories (lengths may differ), or a (B, T, D) array.
Sampling per trajectory: a scalar dt or a strictly increasing time array (irregular allowed).
Controls u: (T, n_u) per trajectory; the library acts on the columns [x, u].
"""
from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import controls as _ctl
from . import differentiation as _diff
from . import libraries as _lib
from . import optimizers as _opt
from ._validate import as_states, names as _names, sample_times
from .simulate import BatchForecast, Forecast, RolloutStatus, iterate, rk4_batch, simulate

MODES = ("shared", "independent", "shared_support")
WEIGHTS = ("samples", "trajectories")


class NotFittedError(ValueError, AttributeError):
    """Raised when a fitted-model attribute is used before `fit` (MOD-09)."""


@dataclass(frozen=True)
class FitStatus:
    solver: _opt.SolverStatus   # the (first) optimizer status; see `solvers` for all
    n_samples: int              # regression rows used (all trajectories)
    n_dropped: int              # rows without a target (boundary="drop"), not used
    n_trajectories: int
    derivatives_supplied: bool  # targets given (x_dot / x_next) instead of computed
    regressed_on_smoothed: bool
    mode: str = "shared"
    solvers: tuple = ()         # one SolverStatus (shared) or one per trajectory
    weights: str = "samples"
    group: dict | None = field(default=None, compare=False)   # shared_support diagnostics
    irregular: tuple = ()       # indices of trajectories with irregular sampling

    @property
    def ok(self) -> bool:
        return all(s.ok for s in (self.solvers or (self.solver,)))

    def as_dict(self) -> dict:
        g = None if self.group is None else {
            "support": np.asarray(self.group["support"]).astype(int).tolist(),
            "weak_members": [list(v) for v in self.group["weak_members"]]}
        return {"solver": self.solver.as_dict(), "n_samples": self.n_samples,
                "n_dropped": self.n_dropped, "n_trajectories": self.n_trajectories,
                "derivatives_supplied": self.derivatives_supplied,
                "regressed_on_smoothed": self.regressed_on_smoothed, "mode": self.mode,
                "solvers": [s.as_dict() for s in (self.solvers or (self.solver,))],
                "weights": self.weights, "group": g, "irregular": list(self.irregular)}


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
    (one trajectory, or many tiny ones?) and is refused (PySINDy fails obscurely, BUG-0043).
    A 3-D array is a batch (B, T, D)."""
    if isinstance(x, (list, tuple)):
        if not all(isinstance(xi, np.ndarray) for xi in x):
            raise TypeError("a list/tuple is read as a list of trajectories and must contain "
                            "arrays; for one trajectory pass np.asarray(x) with shape (T, D)")
        return True
    return isinstance(x, np.ndarray) and x.ndim == 3


def _trajectories(x, name):
    if _is_multi(x):
        if len(x) == 0:
            raise ValueError("no trajectories given")
        return [as_states(xi, f"{name}[{i}]") for i, xi in enumerate(x)], True
    return [as_states(x, name)], False


def _per_trajectory(v, n, multi, name):
    """Optional per-trajectory array argument (controls, targets, weights) as a list of n."""
    if v is None:
        return [None] * n
    if multi:
        if not (isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.ndim >= 2)) \
                or len(v) != n:
            raise ValueError(f"{name} must have one array per trajectory ({n})")
        return list(v)
    if isinstance(v, (list, tuple)) and v and all(isinstance(e, np.ndarray) for e in v):
        raise ValueError(f"{name} is a list of arrays but x is a single trajectory")
    return [v]


def _times(xs, dt, t, multi):
    """Per-trajectory sampling: a float step (uniform) or a validated time array (irregular)."""
    if dt is not None and t is not None:
        raise ValueError("pass exactly one of dt or t")
    if dt is None and t is None:
        raise ValueError("the sampling interval is required: pass dt= or t= (PySINDy's "
                         "silent default t=1 was removed upstream too)")
    n = len(xs)
    if dt is not None:
        if np.ndim(dt) == 0:
            dts = [dt] * n
        elif multi and isinstance(dt, (list, tuple, np.ndarray)) and len(dt) == n:
            dts = list(dt)
        else:
            raise ValueError("dt must be a scalar, or (for a list of trajectories) a list with "
                             "one dt per trajectory; pass sample times as t=")
        return [sample_times(xi.shape[0], dt=h)[0] for xi, h in zip(xs, dts)]
    if multi and isinstance(t, (list, tuple)):
        if len(t) != n:
            raise ValueError("for a list of trajectories pass one t per trajectory")
        ts = list(t)
    elif multi and np.ndim(t) == 1 and len({xi.shape[0] for xi in xs}) == 1:
        ts = [t] * n                       # one shared grid for equally long trajectories
    elif multi:
        raise ValueError("for a list of trajectories pass a scalar dt, a list with one dt or t "
                         "per trajectory, or one time array shared by equally long trajectories")
    else:
        ts = [t]
    out = []
    for xi, ti in zip(xs, ts):
        h, tt = sample_times(xi.shape[0], t=ti)
        out.append(h if h is not None else tt)
    return out


def _controls(us, xs, multi):
    """Validated controls (T_i, n_u) per trajectory, or None."""
    if all(u is None for u in us):
        return None, 0
    if any(u is None for u in us):
        raise ValueError("controls must be given for every trajectory or for none")
    out = [as_states(u, f"u[{i}]" if multi else "u") for i, u in enumerate(us)]
    n_u = out[0].shape[1]
    for i, (u, x) in enumerate(zip(out, xs)):
        if u.shape[1] != n_u:
            raise ValueError("all trajectories must have the same number of control inputs")
        if u.shape[0] != x.shape[0]:
            raise ValueError(f"u{f'[{i}]' if multi else ''} has {u.shape[0]} samples, x has "
                             f"{x.shape[0]}; controls are sampled with the states")
    return out, n_u


def _weights(sws, xs, multi):
    if all(w is None for w in sws):
        return None
    out = []
    for i, (w, x) in enumerate(zip(sws, xs)):
        w = np.ones(x.shape[0]) if w is None else np.asarray(w, dtype=np.float64)
        if w.shape != (x.shape[0],):
            raise ValueError(f"sample_weight{f'[{i}]' if multi else ''} must have shape "
                             f"({x.shape[0]},), got {w.shape}")
        out.append(w)
    return out


def _is_member_list(u, m):
    return (isinstance(u, (list, tuple)) and len(u) == m
            and all(callable(v) or isinstance(v, np.ndarray) for v in u)) or \
        (isinstance(u, np.ndarray) and u.ndim == 3)


class _Model:
    """Shared fitting, prediction and display; subclasses define the targets and forecasts."""
    kind = ""
    _lhs = "({})'"

    def __init__(self, library=None, optimizer=None, differentiation=None):
        self.library = _lib.Polynomial(2) if library is None else library
        self.optimizer = _opt.STLSQ() if optimizer is None else optimizer
        self.differentiation = _diff.FiniteDifference() if differentiation is None \
            else differentiation
        self._fit = None
        self._rhs_cache = {}
        self.selection = None          # SelectionReport when fitted by sindy.fit(tune=True)

    # ------------------------------------------------------------------ fitting
    def _common(self, x, u, feature_names, control_names):
        xs, multi = _trajectories(x, "x")
        d = xs[0].shape[1]
        if any(xi.shape[1] != d for xi in xs):
            raise ValueError("all trajectories must have the same number of state variables")
        us, n_u = _controls(_per_trajectory(u, len(xs), multi, "u"), xs, multi)
        if control_names is not None and not n_u:
            raise ValueError("control_names given without controls u")
        names = _names(feature_names, d)
        cnames = _names(control_names, n_u, default="u") if n_u else []
        if set(names) & set(cnames):
            raise ValueError("state and control names must differ")
        return xs, multi, us, names, cnames

    def _fit_rows(self, thetas, targets, weights, *, n_state, mode, weights_mode, names,
                  control_names, time, time_unit, n_dropped, supplied, smoothed, irregular,
                  terms=None, term_names=None):
        """Optimizer call(s) on the per-trajectory rows; store the fitted state. `terms` and
        `term_names` override the library's (PDE libraries need the grid; sindy.pde)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if weights_mode not in WEIGHTS:
            raise ValueError(f"weights must be one of {WEIGHTS}, got {weights_mode!r}")
        if weights_mode == "trajectories" and mode != "shared":
            raise ValueError('weights="trajectories" applies to mode="shared" only')
        if mode != "shared" and any(th.shape[0] == 0 for th in thetas):
            raise ValueError("a trajectory has no samples left after dropping boundary rows")
        b = len(thetas)
        if weights_mode == "trajectories":
            n_tot = sum(th.shape[0] for th in thetas)
            base = weights or [np.ones(th.shape[0]) for th in thetas]
            # every trajectory's total weight is n_tot / B; sample weights only redistribute
            # weight within a trajectory (review M4 m-1)
            if any(np.sum(w) <= 0 for w in base):
                raise ValueError('weights="trajectories" needs a positive total sample weight '
                                 "in every trajectory")
            weights = [w * (n_tot / b) / np.sum(w) for w in base]
        opt_name = type(self.optimizer).__name__
        group = None
        if mode == "shared":
            theta, y = np.vstack(thetas), np.vstack(targets)
            if theta.shape[0] == 0:
                raise ValueError("no samples left after dropping boundary rows")
            if hasattr(self.optimizer, "fit_blocks"):    # resamples within trajectories (ENS-01)
                res = [self.optimizer.fit_blocks(thetas, targets, weights)]
            else:
                res = [self.optimizer.fit(theta, y) if weights is None else
                       self.optimizer.fit(theta, y, sample_weight=np.concatenate(weights))]
            coef, support = res[0].coef, res[0].support
        elif mode == "independent":
            res = [self.optimizer.fit(th, y) if weights is None else
                   self.optimizer.fit(th, y, sample_weight=w)
                   for th, y, w in zip(thetas, targets, weights or [None] * b)]
            coef, support = [r.coef for r in res], [r.support for r in res]
        else:
            if not hasattr(self.optimizer, "fit_group"):
                raise NotImplementedError(
                    f'mode="shared_support" needs a group-sparse optimizer and {opt_name} has '
                    "none (STLSQ provides a group threshold; FEATURE_MATRIX PR-02).")
            res, group = self.optimizer.fit_group(thetas, targets, weights)
            coef, support = [r.coef for r in res], [r.support for r in res]
        for r in res:
            _opt.warn_if_not_converged(opt_name, r.status, stacklevel=4)
        coef = np.array(coef, dtype=np.float64)
        if terms is None:
            terms = self.library.terms(n_state + len(control_names))
            term_names = self.library.names(self._display_inputs(names, control_names))
        if coef.shape[-2:] != (len(terms), n_state):
            raise RuntimeError("optimizer returned coefficients of the wrong shape")
        status = FitStatus(res[0].status, sum(th.shape[0] for th in thetas), n_dropped, b,
                           supplied, smoothed, mode, tuple(r.status for r in res), weights_mode,
                           group, tuple(irregular))
        self._fit = {"coef": coef, "support": np.array(support, dtype=bool),
                     "feature_names": names, "control_names": control_names, "terms": terms,
                     "term_names": list(term_names),
                     "dt": time, "time_unit": time_unit, "status": status, "n_state": n_state,
                     "n_control": len(control_names), "mode": mode, "grid": None}
        if all(hasattr(r, "coef_list") for r in res):
            c_list, incl = [r.coef_list for r in res], [r.inclusion for r in res]
            self._fit["ensemble"] = {"coef_list": c_list[0] if mode == "shared" else
                                     np.array(c_list),
                                     "inclusion": incl[0] if mode == "shared" else np.array(incl)}
        self._rhs_cache = {}
        self.selection = None          # a new fit invalidates an earlier selection report
        return self

    def _display_inputs(self, names, control_names):
        return list(names) + list(control_names)

    def _refuse_field(self, what):
        if self._fit is not None and self._fit.get("grid") is not None:
            raise NotImplementedError(
                f"{what} is not supported for PDE models (method-of-lines integration of a "
                "fitted PDE is not implemented; FEATURE_MATRIX PDE-07 note, docs/pde.md). Use "
                "predict_derivative(field) for field-derivative predictions.")

    # ------------------------------------------------------------------ fitted attributes
    def _get(self, key):
        if self._fit is None:
            raise NotFittedError(f"this {type(self).__name__} model is not fitted yet; "
                                 "call fit() first")
        return self._fit[key]

    def _grid(self):
        self._get("coef")
        return self._fit.get("grid")

    @property
    def grid(self):
        """The spatial Grid of a model fitted on PDE fields, else None."""
        return self._grid()

    @property
    def field_info(self):
        """PDE fits: the form ("strong" | "weak" | "pointwise"), rows per trajectory and, for
        the weak form, the windows, test function and quadrature per trajectory. Else None."""
        self._get("coef")
        return self._fit.get("field")

    @property
    def coefficients(self) -> np.ndarray:
        """Ξ with shape (P, D) (mode="shared") or (B, P, D) (per-trajectory modes): rows follow
        `terms`, columns follow `feature_names`."""
        return self._get("coef").copy()

    @property
    def support(self) -> np.ndarray:
        """Selected (term, equation) pairs, same shape as `coefficients`. In shared_support mode
        every trajectory has the common support (group membership), even where its own
        coefficient is small; status.group lists those weak members."""
        return self._get("support").copy()

    @property
    def mode(self) -> str:
        return self._get("mode")

    @property
    def ensemble(self) -> dict | None:
        """For an Ensemble optimizer (ENS-01..03): {"coef_list": every model's coefficients,
        (n_models, P, D) or (B, n_models, P, D) per trajectory, "inclusion": the fraction of
        models with a nonzero coefficient, shaped like `coefficients`}. None otherwise (and
        after load: the per-model coefficients are not saved)."""
        self._get("coef")
        e = self._fit.get("ensemble")
        return None if e is None else {k: v.copy() for k, v in e.items()}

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
    def control_names(self) -> list[str]:
        return list(self._get("control_names"))

    @property
    def n_controls(self) -> int:
        return self._get("n_control")

    @property
    def status(self) -> FitStatus:
        return self._get("status")

    @property
    def dt(self):
        """Sampling step(s) seen in fit: a float, or one entry per trajectory (None where a
        trajectory was irregularly sampled)."""
        return self._get("dt")

    @property
    def time_unit(self):
        """Unit of `dt` as given to fit (recorded and printed; never used in arithmetic)."""
        return self._get("time_unit")

    @property
    def complexity(self) -> int:
        """Number of selected (term, equation) pairs (MOD-06). Per-trajectory modes: the total
        over trajectories (shared_support: B × the size of the common support)."""
        return int(self._get("support").sum())

    def params(self) -> dict:
        return {"library": self.library.params(), "optimizer": self.optimizer.params(),
                "differentiation": self.differentiation.params()}

    @property
    def _per_traj(self) -> bool:
        return self._get("coef").ndim == 3

    def _coef_for(self, trajectory):
        coef = self._get("coef")
        if coef.ndim == 2:
            if trajectory is not None:
                raise ValueError('trajectory= applies to per-trajectory models (mode '
                                 '"independent" or "shared_support")')
            return coef
        if trajectory is None:
            raise ValueError(f"this model has one coefficient matrix per trajectory "
                             f"({coef.shape[0]}); pass trajectory=i or a list of trajectories")
        if isinstance(trajectory, bool) or not isinstance(trajectory, (int, np.integer)) or \
                not -coef.shape[0] <= trajectory < coef.shape[0]:
            raise IndexError(f"trajectory index {trajectory!r} out of range "
                             f"({coef.shape[0]} trajectories)")
        return coef[trajectory]

    # ------------------------------------------------------------------ prediction
    def _inputs(self, x, u, name="x"):
        x = as_states(x, name)
        if x.shape[1] != self._get("n_state"):
            raise ValueError(f"model has {self._get('n_state')} state variables, got {x.shape[1]}")
        n_u = self._get("n_control")
        if n_u == 0:
            if u is not None:
                raise ValueError("the model was fitted without controls; u must be None")
            return x
        if u is None:
            raise ValueError(f"the model was fitted with {n_u} control input(s); pass u=")
        u = as_states(u, "u")
        if u.shape != (x.shape[0], n_u):
            raise ValueError(f"u has shape {u.shape}, expected {(x.shape[0], n_u)}")
        return np.hstack([x, u])

    def _predict(self, x, u=None, trajectory=None):
        if _is_multi(x):
            xs = list(x)
            us = _per_trajectory(u, len(xs), True, "u")
            if self._per_traj and trajectory is None:
                if len(xs) != self._get("coef").shape[0]:
                    raise ValueError(f"got {len(xs)} trajectories for a model of "
                                     f"{self._get('coef').shape[0]}; pass trajectory=")
                return [self._predict(xi, ui, i) for i, (xi, ui) in enumerate(zip(xs, us))]
            return [self._predict(xi, ui, trajectory) for xi, ui in zip(xs, us)]
        return self.library.transform(self._inputs(x, u)) @ self._coef_for(trajectory)

    def _score_member(self, trajectory, i, n, multi):
        """Coefficients for scoring input i: trajectory= if given; otherwise, for per-trajectory
        models, input i must be trajectory i of a full list (as in predict; review M4 M-3)."""
        if trajectory is not None or not self._per_traj:
            return trajectory
        b = self._get("coef").shape[0]
        if not multi or n != b:
            raise ValueError(f"this model has one coefficient matrix per trajectory ({b}); "
                             f"score a list of {b} trajectories or pass trajectory=i")
        return i

    @staticmethod
    def _active(coef):
        """(columns, coefficients) of the terms used by any member; coef (P, D) or (M, P, D)."""
        nz = np.any(coef != 0, axis=-1)
        if nz.ndim == 2:
            nz = np.any(nz, axis=0)
        cols = np.flatnonzero(nz)
        return cols, coef[..., cols, :]

    def _features(self, cols):
        """z (M, n_in) -> Θ restricted to cols (M, k), evaluating only active terms (PR-14)."""
        lib = self.library
        if isinstance(lib, _lib.Polynomial):
            e = lib.exponents(self._get("n_state") + self._get("n_control"))[cols]
            e = e.astype(np.float64)
            return lambda z: np.prod(np.power(z[:, None, :], e[None]), axis=2)
        return lambda z: lib.transform(z, cols)

    def _rhs_for(self, coef, uf):
        """f(t, x) for one coefficient matrix and (if the model has controls) control uf(t)."""
        cols, c = self._active(coef)
        d, n_u, lib = self._get("n_state"), self._get("n_control"), self.library
        if cols.size == 0:
            return lambda t, x: np.zeros(d)
        if isinstance(lib, _lib.Polynomial) and not n_u:
            e = lib.exponents(d)[cols].astype(np.float64)
            return lambda t, x: np.prod(np.power(x, e), axis=1) @ c

        def f(t, x):
            z = np.asarray(x, dtype=np.float64)
            if n_u:
                z = np.concatenate([z, uf(t)])
            if not np.all(np.isfinite(z)):     # diverged state: let the integrator report it
                return np.full(d, np.nan)          # (libraries refuse non-finite input; C5)
            return lib.transform(z[None, :], cols)[0] @ c
        return f

    def rhs(self, trajectory=None, u=None):
        """Right-hand side f(t, x) evaluating only active terms (PR-14). Models with controls
        need u: a callable u(t) (shape checked on every call; see sindy.controls)."""
        self._refuse_field("rhs")
        n_u = self._get("n_control")
        if n_u and u is None:
            raise ValueError(f"the model was fitted with {n_u} control input(s); pass u=")
        if not n_u and u is not None:
            raise ValueError("the model was fitted without controls; u must be None")
        if u is not None:
            if not callable(u):
                raise TypeError("rhs(u=...) needs a callable u(t)")
            return self._rhs_for(self._coef_for(trajectory), _ctl.as_function(u, n_u))
        if trajectory not in self._rhs_cache:
            self._rhs_cache[trajectory] = self._rhs_for(self._coef_for(trajectory), None)
        return self._rhs_cache[trajectory]

    def _batch_rhs(self, coefs, ufs):
        """f(t, X) for M members: coefs (M, P, D), ufs list of M control functions or None."""
        cols, c = self._active(coefs)
        feats = self._features(cols)
        n_u = self._get("n_control")
        same = all(np.array_equal(c[0], ci) for ci in c[1:])

        def f(t, x):
            z = x if not n_u else np.hstack([x, np.array([uf(t) for uf in ufs])])
            ok = np.all(np.isfinite(z), axis=1)
            if ok.all():
                th = feats(z)
            else:                              # dead/diverging members: NaN rows, others
                th = np.full((z.shape[0], cols.size), np.nan)   # unaffected (member isolation)
                if ok.any():
                    th[ok] = feats(z[ok])
            return th @ c[0] if same else np.einsum("mk,mkd->md", th, c)
        return f

    # ------------------------------------------------------------------ forecasting helpers
    def _members(self, x0, trajectory):
        """(M initial states, (M, P, D) coefficients, single?)."""
        coef = self._get("coef")
        x0 = np.asarray(x0, dtype=np.float64)
        single = x0.ndim == 1           # a 2-D x0, even (1, D), gives a batch (review M4 n-2)
        x0 = np.atleast_2d(x0)
        if x0.ndim != 2:
            raise ValueError(f"initial states must be (D,) or (M, D), got shape {x0.shape}")
        if x0.shape[1] != self._get("n_state"):
            raise ValueError(f"x0 has {x0.shape[1]} entries, the model has "
                             f"{self._get('n_state')}")
        m = x0.shape[0]
        if coef.ndim == 2:
            if trajectory is not None:
                raise ValueError("trajectory= applies to per-trajectory models only")
            return x0, np.broadcast_to(coef, (m,) + coef.shape), single
        if trajectory is None:
            if m != coef.shape[0]:
                raise ValueError(f"this model has one coefficient matrix per trajectory "
                                 f"({coef.shape[0]}); pass {coef.shape[0]} initial states (one "
                                 "per trajectory) or trajectory=i")
            if single:
                raise ValueError("pass trajectory=i to forecast one state with a per-trajectory "
                                 "model")
            return x0, coef, False
        idx = np.broadcast_to(np.asarray(trajectory), (m,))
        return x0, np.stack([self._coef_for(int(i)) for i in idx]), single

    # ------------------------------------------------------------------ display
    def equations(self, precision: int = 3, trajectory=None) -> list:
        """Right-hand sides as strings, e.g. '-10.000 x0 + 10.000 x1' (PySINDy format). Terms
        whose coefficient rounds to zero at this precision are hidden; summary() counts them.
        Per-trajectory models: pass trajectory=i, or get one list per trajectory."""
        if self._per_traj and trajectory is None:
            return [self.equations(precision, i) for i in range(self._get("coef").shape[0])]
        coef, tn = self._coef_for(trajectory), self._get("term_names")
        out = []
        for j in range(coef.shape[1]):
            parts = [f"{c: .{precision}f} {n}" for c, n in zip(coef[:, j], tn)
                     if np.round(c, precision) != 0]
            out.append(" + ".join(parts) if parts else f"{0: .{precision}f}")
        return out

    def print(self, precision: int = 3, lhs=None, file=None, trajectory=None) -> None:
        out = file or sys.stdout
        names = lhs if lhs is not None else [self._lhs.format(n)
                                             for n in self._get("feature_names")]
        if self._per_traj and trajectory is None:
            for i in range(self._get("coef").shape[0]):
                print(f"trajectory {i}:", file=out)
                for name, eq in zip(names, self.equations(precision, i), strict=True):
                    print(f"  {name} = {eq}", file=out)
            return
        for name, eq in zip(names, self.equations(precision, trajectory), strict=True):
            print(f"{name} = {eq}", file=out)

    def summary(self, precision: int = 3) -> str:
        st = self.status
        coef = self._get("coef")
        hidden = int(np.sum((coef != 0) & (np.round(coef, precision) == 0)))
        lines = [f"{type(self).__name__} model ({self.kind} time)"
                 + ("" if st.mode == "shared" and st.n_trajectories == 1 else f", mode={st.mode}")]
        if coef.ndim == 2:
            for n, eq in zip(self._get("feature_names"), self.equations(precision)):
                lines.append(f"  {self._lhs.format(n)} = {eq}")
        else:
            lines.append(f"  {coef.shape[0]} coefficient matrices (one per trajectory); "
                         "print() or equations(trajectory=i) shows them")
        lines.append(f"terms: {coef.shape[-2]} candidates, {self.complexity} selected"
                     + (f", {hidden} nonzero hidden by rounding at precision {precision}"
                        if hidden else ""))
        if st.group is not None:
            lines.append(f"shared support: {int(np.sum(st.group['support']))} (term, equation) "
                         f"pairs; {len(st.group['weak_members'])} of them below the threshold "
                         "in some trajectory (status.group)")
        solvers = st.solvers or (st.solver,)
        for i, s in enumerate(solvers[:10]):
            tag = "" if len(solvers) == 1 else f" [{i}]"
            lines += [
                f"solver{tag}: {type(self.optimizer).__name__} {s.state} after {s.iterations} "
                f"iteration(s)" + (f" ({s.message})" if s.message else ""),
                f"conditioning{tag}: rank {list(s.rank)} of {list(s.n_columns)} columns, "
                f"cond {[float(f'{c:.3g}') for c in s.cond]}"
                + ("  RANK DEFICIENT" if s.rank_deficient else ""),
            ]
            if s.near_threshold:
                lines.append(f"near threshold{tag} (within 10%): {len(s.near_threshold)} "
                             "coefficient(s)")
        if len(solvers) > 10:
            lines.append(f"... {len(solvers) - 10} more solver statuses in status.solvers")
        if st.solver.column_scale is not None:
            lines.append("columns normalized for the solve; coefficients shown in physical units")
        if self._get("n_control"):
            lines.append(f"controls: {', '.join(self._get('control_names'))} (library inputs "
                         "after the states)")
        lines.append(self._data_line(st))
        lines.append(self._target_line(st))
        if getattr(self, "selection", None) is not None:      # validation selection (PR-15)
            lines += self.selection.summary_lines()
        return "\n".join(lines)

    def _data_line(self, st):
        return (f"data: {st.n_trajectories} trajectory(ies), {st.n_samples} rows used"
                + (", equal trajectory weights" if st.weights == "trajectories" else ""))

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(library={self.library!r}, optimizer={self.optimizer!r}"
                + (f", differentiation={self.differentiation!r})" if self.kind == "continuous"
                   else ")"))


class SINDy(_Model):
    """Sparse identification of nonlinear dynamics, continuous time.

    library, optimizer, differentiation: immutable configuration objects (or duck-typed
    equivalents providing the same methods). Defaults: Polynomial(2), STLSQ(), FiniteDifference().
    """
    kind = "continuous"

    def fit(self, x, dt=None, t=None, x_dot=None, feature_names=None, time_unit=None, *,
            u=None, control_names=None, mode: str = "shared", weights: str = "samples",
            sample_weight=None, grid=None) -> "SINDy":
        """Fit on one trajectory (T, D), a list of trajectories, or a (B, T, D) array.

        Sampling: exactly one of dt (scalar, or one per trajectory) or t (sample times: one
        array, one per trajectory, or one shared by equally long trajectories; irregular grids
        are allowed and never treated as uniform). x_dot replaces numerical differentiation
        (one array per trajectory). u: controls (T, n_u) per trajectory, sampled with the
        states; the library acts on [x, u]. mode: "shared" | "independent" | "shared_support"
        (module docstring). weights="trajectories" (mode="shared") gives every trajectory the
        same total weight; sample_weight: per-sample weights (one array per trajectory).
        grid: a sindy.Grid declares x as PDE field data (T, *space, D), a (B, T, *space, D)
        batch or a list of fields; see sindy.pde (strong, weak and pointwise libraries)."""
        if grid is not None:
            from . import pde as _pde
            return _pde.fit_fields(self, x, dt=dt, t=t, x_dot=x_dot, grid=grid,
                                   feature_names=feature_names, time_unit=time_unit, mode=mode,
                                   weights=weights, sample_weight=sample_weight, u=u,
                                   control_names=control_names)
        _refuse_pde_library(self.library)
        xs, multi, us, names, cnames = self._common(x, u, feature_names, control_names)
        times = _times(xs, dt, t, multi)
        sws = _weights(_per_trajectory(sample_weight, len(xs), multi, "sample_weight"), xs, multi)
        used, xds = self._derivatives(xs, times, x_dot, multi)
        thetas, targets, ws, dropped = [], [], [], 0
        for i, (xu, xd) in enumerate(zip(used, xds)):
            keep = np.all(np.isfinite(xd), axis=1)
            dropped += int(np.sum(~keep))
            z = xu if us is None else np.hstack([xu, us[i]])
            thetas.append(self.library.transform(z)[keep])
            targets.append(xd[keep])
            if sws is not None:
                ws.append(sws[i][keep])
        hs = [h if np.ndim(h) == 0 else None for h in times]
        smoothed = x_dot is None and bool(getattr(self.differentiation, "regress_on_smoothed",
                                                  False))
        self._fit_rows(thetas, targets, ws if sws is not None else None, n_state=xs[0].shape[1],
                       mode=mode, weights_mode=weights, names=names, control_names=cnames,
                       time=hs[0] if len(hs) == 1 else hs, time_unit=time_unit,
                       n_dropped=dropped, supplied=x_dot is not None, smoothed=smoothed,
                       irregular=[i for i, h in enumerate(hs) if h is None])
        return self

    def _derivatives(self, xs, times, x_dot, multi):
        """(states the library is evaluated on, derivative targets), one pair per trajectory,
        each formed within its own trajectory."""
        if x_dot is None:
            pairs = [self.differentiation.apply(xi, h) for xi, h in zip(xs, times)]
            return [p[1] for p in pairs], [p[0] for p in pairs]
        xds = [as_states(v, "x_dot") for v in _per_trajectory(x_dot, len(xs), multi, "x_dot")]
        for xi, v in zip(xs, xds):
            if v.shape != xi.shape:
                raise ValueError(f"x_dot shape {v.shape} does not match x shape {xi.shape}")
        return xs, xds

    def predict_derivative(self, x, u=None, trajectory=None, grid=None):
        """dx/dt predicted at the given states (T, D) (and controls), or a list of them (for
        per-trajectory models, trajectory i uses coefficients i unless trajectory= is given).
        Models fitted on fields (grid=) return grid-shaped (T, *space, D) predictions; `grid`
        defaults to the fitted grid."""
        if self._grid() is not None:
            if u is not None:
                raise ValueError("PDE models have no controls; u must be None")
            from . import pde as _pde
            return _pde.predict_fields(self, x, grid, trajectory)
        if grid is not None:
            raise ValueError("grid= applies to models fitted on PDE fields (fit(..., grid=))")
        return self._predict(x, u, trajectory)

    def forecast(self, x0, steps: int | None = None, t=None, method: str = "LSODA",
                 rtol: float = 1e-12, atol: float = 1e-12, include_initial: bool = False, *,
                 u=None, control: str = "linear", trajectory=None, max_abs: float = 1e10,
                 **solver_options):
        """Integrate the model from x0.

        x0: one state (D,) → Forecast; or M states (M, D) → BatchForecast (member i uses
        coefficients i of a per-trajectory model unless trajectory= picks them).
        Give either `steps` (uses the fitted dt: times dt, ..., steps·dt after x0) or `t`
        (t[0] is the time of x0; a list of arrays gives each member its own grid and returns a
        list of Forecasts). u: a control callable u(t), or samples at the forecast times, one
        per member allowed, interpolated by `control` ("linear", "zoh" or "cubic") and never
        extrapolated. method="rk4" on a common grid integrates all members in one vectorized
        loop; adaptive methods integrate each member separately (per-member status).
        x0 of shape (D,) returns a Forecast, any (M, D) a BatchForecast.
        Zero-order-hold controls: adaptive methods restart at every forecast and control sample
        time (exact jumps); rk4 is exact only for jumps on the forecast grid and warns about
        jumps between forecast times (first-order error), see docs/guide/controls.md.
        By default only future states are returned (PR-08)."""
        self._refuse_field("forecast")
        x0m, coefs, single = self._members(x0, trajectory)
        m = x0m.shape[0]
        if (steps is None) == (t is None):
            raise ValueError("pass exactly one of steps or t")
        if steps is not None:
            h = self._get("dt")
            if isinstance(h, list):
                if len(set(h)) != 1 or h[0] is None:
                    raise ValueError("trajectories had different or irregular sampling; pass t=")
                h = h[0]
            if h is None:
                raise ValueError("the model was fitted on irregularly sampled data; pass t=")
            if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
                raise ValueError("steps must be a positive integer")
            t = h * np.arange(steps + 1)
        kw = dict(method=method, rtol=rtol, atol=atol, max_abs=max_abs, control=control,
                  solver_options=solver_options)
        if isinstance(t, (list, tuple)) and len(t) and np.ndim(t[0]) == 1:
            if len(t) != m:
                raise ValueError(f"got {len(t)} time grids for {m} initial states")
            us = list(u) if _is_member_list(u, m) else [u] * m
            return [self._one(x0m[i], coefs[i], np.asarray(ti, dtype=np.float64), us[i],
                              include_initial, **kw) for i, ti in enumerate(t)]
        t = np.asarray(t, dtype=np.float64)
        if single:
            return self._one(x0m[0], coefs[0], t, u, include_initial, **kw)
        us = list(u) if _is_member_list(u, m) else [u] * m
        if method == "rk4":
            if solver_options:
                raise ValueError(f"rk4 takes no solver options, got {sorted(solver_options)}")
            ufs = None if not self._get("n_control") else \
                [self._control(ui, t, control) for ui in us]
            hold = bool(ufs) and any(getattr(f, "kind", None) == "zoh" for f in ufs)
            if hold:
                _warn_off_grid(ufs, t)
                # zoh members hold their sample; the others see the grid time at the left-limit
                # stage that rk4 uses for the hold (review M4 re-review 3 nit)
                ufs = [_ctl.held_on(f, t) if getattr(f, "kind", None) == "zoh"
                       else _ctl.at_grid(f, t) for f in ufs]
            out = rk4_batch(self._batch_rhs(coefs, ufs), x0m, t, max_abs, left_end=hold)
        else:
            fs = [self._one(x0m[i], coefs[i], t, us[i], True, **kw) for i in range(m)]
            out = BatchForecast(t, np.stack([f.states for f in fs]), tuple(f.status for f in fs))
        return out if include_initial else _drop_first(out)

    def _control(self, u, t, kind):
        n_u = self._get("n_control")
        if not n_u:
            if u is not None:
                raise ValueError("the model was fitted without controls; u must be None")
            return None
        return _ctl.as_function(u, n_u, t, kind)

    def _one(self, x0, coef, t, u, include_initial, *, method, rtol, atol, max_abs, control,
             solver_options):
        uf = self._control(u, t, control)
        zoh = getattr(uf, "kind", None) == "zoh"
        if zoh and method != "rk4":
            out = self._held(x0, coef, t, uf, method=method, rtol=rtol, atol=atol,
                             max_abs=max_abs, solver_options=solver_options)
        else:
            if zoh:
                _warn_off_grid([uf], t)
                uf = _ctl.held_on(uf, t)
            out = simulate(self._rhs_for(coef, uf), x0, t, method=method, rtol=rtol, atol=atol,
                           max_abs=max_abs, left_end=zoh, **solver_options)
        if include_initial:
            return out
        st = out.status
        return Forecast(out.t[1:], out.states[1:],
                        RolloutStatus(st.ok, st.message, st.t_last_valid, max(st.n_valid - 1, 0),
                                      st.nfev))

    def _held(self, x0, coef, t, uf, *, method, rtol, atol, max_abs, solver_options):
        """Adaptive integration with zero-order-hold controls: one solver restart per interval
        between consecutive forecast times and control sample times, the control held at its
        left-end value, so no step straddles a jump (review M4 M-2; control sample times off the
        forecast grid, N-R1)."""
        grid = np.union1d(t, _ctl.jumps_inside(uf, t))
        rows = np.searchsorted(grid, t)
        xg = np.full((grid.size, x0.size), np.nan)
        xg[0] = x0
        nfev, msg, n_ok = 0, "", grid.size
        for k in range(grid.size - 1):
            uk = uf(0.5 * (grid[k] + grid[k + 1]))     # interior value (review M4 N-R3)
            seg = simulate(self._rhs_for(coef, lambda _t, uk=uk: uk), xg[k], grid[k:k + 2],
                           method=method, rtol=rtol, atol=atol, max_abs=max_abs,
                           **solver_options)
            nfev += seg.status.nfev
            if not seg.status.ok:
                msg, n_ok = seg.status.message, k + 1
                break
            xg[k + 1] = seg.states[1]
        x = xg[rows]
        n_valid = int(np.searchsorted(rows, n_ok - 1, side="right"))
        return Forecast(t, x, RolloutStatus(ok=not msg, message=msg or "success",
                                            t_last_valid=float(t[n_valid - 1]),
                                            n_valid=n_valid, nfev=nfev))

    # ------------------------------------------------------------------ scoring
    def score(self, x, dt=None, t=None, x_dot=None, *, u=None, trajectory=None,
              grid=None) -> float:
        """Derivative-level R² (uniform average over outputs), pooled over trajectories. The
        prediction is evaluated on the same state used to form the target (the smoothed state
        when the differentiator smooths; PySINDy predicts on the raw state, upstream CA-5.15).
        Field models: pooled over trajectories and grid points (sindy.pde.score_fields)."""
        if self._grid() is not None:
            if u is not None:
                raise ValueError("PDE models have no controls; u must be None")
            from . import pde as _pde
            return _pde.score_fields(self, x, dt, t, x_dot, grid, trajectory)
        xs, multi = _trajectories(x, "x")
        times = _times(xs, dt, t, multi) if x_dot is None else [None] * len(xs)
        used, xds = self._derivatives(xs, times, x_dot, multi)
        us = _per_trajectory(u, len(xs), multi, "u")
        ys, ps = [], []
        for i, (xu, xd) in enumerate(zip(used, xds)):
            keep = np.all(np.isfinite(xd), axis=1)
            tr = self._score_member(trajectory, i, len(xs), multi)
            ps.append(self._predict(xu, us[i], tr)[keep])
            ys.append(xd[keep])
        return r2_score(np.vstack(ys), np.vstack(ps))

    def rollout_error(self, x, dt=None, t=None, *, u=None, trajectory=None,
                      **forecast_kw) -> dict:
        """Forecast from x[0] over the sampling times of x and compare with x (PR-30, basic).
        rmse = ||X̂ - X||_F/sqrt(K·D) over valid rows; nrmse = rmse / std(X). With controls,
        u holds the control samples at the times of x (or a callable)."""
        x = as_states(x, min_samples=2)
        if t is None:
            h, _ = sample_times(x.shape[0], dt=dt)
            t = h * np.arange(x.shape[0])
        f = self.forecast(x[0], t=t, include_initial=True, u=u, trajectory=trajectory,
                          **forecast_kw)
        n = f.status.n_valid
        e = rmse(f.states[:n], x[:n])
        return {"rmse": e, "nrmse": e / float(np.std(x)) if np.std(x) > 0 else float("nan"),
                "ok": f.status.ok, "t_last_valid": f.status.t_last_valid, "n_valid": n}

    def _data_line(self, st):
        unit = f" {self._get('time_unit')}" if self._get("time_unit") else ""
        return (f"data: {st.n_trajectories} trajectory(ies), {st.n_samples} rows used, "
                f"{st.n_dropped} boundary rows dropped, dt={self._get('dt')}{unit}"
                + (f", irregular sampling in trajectories {list(st.irregular)}"
                   if st.irregular else "")
                + (", equal trajectory weights" if st.weights == "trajectories" else ""))

    def _target_line(self, st):
        fi = self._fit.get("field")
        if fi is not None and fi["form"] == "weak":
            w = fi["weak"][0]
            return (f"targets: weak form -∫u ∂_t φ, {w['n_windows']} windows of "
                    f"{w['window_points']} points per trajectory, p={w['p']}, {w['quadrature']}"
                    f"; grid {self._fit['grid']!r}")
        grid = "" if fi is None else f"; {fi['form']} PDE rows on {self._fit['grid']!r}"
        return "derivatives: " + ("supplied" if st.derivatives_supplied else
                                  f"{self.differentiation.params().get('type')}, regression on "
                                  + ("smoothed" if st.regressed_on_smoothed else "raw")
                                  + " state") + grid


class DiscreteSINDy(_Model):
    """Sparse identification of a discrete-time map x_{k+1} = Θ(x_k, u_k) Ξ (DSC-01..05).

    Targets are next states formed within each trajectory: by default x[1:] from x[:-1] (and
    u[:-1]); or explicit `x_next` with the same shape as x (then every row is used). No time
    step is involved. Equations print as "(x0)[k+1] = 0.500 x0[k]" (PRT-03)."""
    kind = "discrete"
    _lhs = "({})[k+1]"

    def __init__(self, library=None, optimizer=None):
        super().__init__(library, optimizer, None)

    def fit(self, x, x_next=None, feature_names=None, *, u=None, control_names=None,
            mode: str = "shared", weights: str = "samples",
            sample_weight=None) -> "DiscreteSINDy":
        """Fit on one trajectory (T, D), a list, or a (B, T, D) array; see SINDy.fit for
        u, mode, weights and sample_weight (weights of the rows that are used as sources)."""
        _refuse_pde_library(self.library)
        xs, multi, us, names, cnames = self._common(x, u, feature_names, control_names)
        nexts = _per_trajectory(x_next, len(xs), multi, "x_next")
        sws = _weights(_per_trajectory(sample_weight, len(xs), multi, "sample_weight"), xs, multi)
        thetas, targets, ws = [], [], []
        for i, xi in enumerate(xs):
            if nexts[i] is None:
                if xi.shape[0] < 2:
                    raise ValueError("each trajectory needs at least two samples")
                src, tgt, rows = xi[:-1], xi[1:], slice(0, -1)
            else:
                tgt = as_states(nexts[i], "x_next")
                if tgt.shape != xi.shape:
                    raise ValueError(f"x_next shape {tgt.shape} does not match x {xi.shape}")
                src, rows = xi, slice(None)
            z = src if us is None else np.hstack([src, us[i][rows]])
            thetas.append(self.library.transform(z))
            targets.append(tgt)
            if sws is not None:
                ws.append(sws[i][rows])
        self._fit_rows(thetas, targets, ws if sws is not None else None, n_state=xs[0].shape[1],
                       mode=mode, weights_mode=weights, names=names, control_names=cnames,
                       time=None, time_unit=None, n_dropped=0,
                       supplied=any(v is not None for v in nexts), smoothed=False, irregular=[])
        return self

    def _display_inputs(self, names, control_names):
        return [f"{n}[k]" for n in list(names) + list(control_names)]

    def predict_next(self, x, u=None, trajectory=None):
        """x_{k+1} predicted from states x_k (T, D) (and controls u_k), or a list of them."""
        return self._predict(x, u, trajectory)

    def forecast(self, x0, steps: int, *, u=None, trajectory=None, include_initial: bool = False,
                 stop=None, max_abs: float = 1e10):
        """Iterate the map `steps` times from x0 (D,) → Forecast, or from M states (M, D) →
        BatchForecast. u: controls (steps, n_u) where u[k] is used for x_{k+1} = f(x_k, u_k)
        (one array per member allowed: (M, steps, n_u)), or a callable u(k). stop: optional
        predicate on a new state; that member stops there and its status says so.
        Times in the result are step indices."""
        if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
            raise ValueError("steps must be a positive integer")
        x0m, coefs, single = self._members(x0, trajectory)
        m, n_u = x0m.shape[0], self._get("n_control")
        cols, c = self._active(coefs)
        feats = self._features(cols)
        same = all(np.array_equal(c[0], ci) for ci in c[1:])
        uk = self._step_controls(u, m, int(steps), n_u)

        def step(k, x):
            z = x if not n_u else np.hstack([x, uk(k)])
            ok = np.all(np.isfinite(z), axis=1)
            th = np.full((z.shape[0], cols.size), np.nan)      # stopped members stay NaN
            if ok.any():
                th[ok] = feats(z[ok])
            return th @ c[0] if same else np.einsum("mk,mkd->md", th, c)

        states, status = iterate(step, x0m, int(steps), max_abs, stop)
        out = BatchForecast(np.arange(steps + 1, dtype=np.float64), states, status)
        if not include_initial:
            out = _drop_first(out)
        return out[0] if single else out

    @staticmethod
    def _step_controls(u, m, steps, n_u):
        if not n_u:
            if u is not None:
                raise ValueError("the model was fitted without controls; u must be None")
            return None
        if u is None:
            raise ValueError(f"the model was fitted with {n_u} control input(s); pass u=")
        if callable(u):
            return lambda k: np.tile(_ctl._check_u(u(k), n_u, f"step {k}"), (m, 1))
        a = np.asarray(u, dtype=np.float64)
        if a.ndim == 1:
            a = a[:, None]
        if a.ndim == 2:
            a = np.broadcast_to(a, (m,) + a.shape)
        if a.shape != (m, steps, n_u):
            raise ValueError(f"u must have shape ({steps}, {n_u}) (or one per member: "
                             f"({m}, {steps}, {n_u})), got {np.shape(u)}")
        if not np.all(np.isfinite(a)):
            raise ValueError("controls must be finite")
        return lambda k: a[:, k]

    def score(self, x, x_next=None, *, u=None, trajectory=None) -> float:
        """Next-state R² (uniform average over outputs), pooled over trajectories."""
        xs, multi = _trajectories(x, "x")
        us = _per_trajectory(u, len(xs), multi, "u")
        nexts = _per_trajectory(x_next, len(xs), multi, "x_next")
        ys, ps = [], []
        for i, xi in enumerate(xs):
            tr = self._score_member(trajectory, i, len(xs), multi)
            if nexts[i] is None:
                ui = None if us[i] is None else as_states(us[i], "u")[:-1]
                ps.append(self._predict(xi[:-1], ui, tr))
                ys.append(xi[1:])
            else:
                ps.append(self._predict(xi, us[i], tr))
                ys.append(as_states(nexts[i], "x_next"))
        return r2_score(np.vstack(ys), np.vstack(ps))

    def _target_line(self, st):
        return "targets: next states " + ("(supplied x_next)" if st.derivatives_supplied
                                          else "x[k+1] from x[k]")

    def params(self) -> dict:
        return {"library": self.library.params(), "optimizer": self.optimizer.params()}


def _refuse_pde_library(lib):
    if hasattr(lib, "transform_field") or hasattr(lib, "weak_rows"):
        raise ValueError(f"{type(lib).__name__} needs PDE field data: pass the spatial grid, "
                         "fit(u, dt=..., grid=sindy.Grid(...)) with u of shape (T, *space, D)")


def _drop_first(out: BatchForecast) -> BatchForecast:
    st = tuple(RolloutStatus(s.ok, s.message, s.t_last_valid, max(s.n_valid - 1, 0), s.nfev)
               for s in out.status)
    return BatchForecast(out.t[1:], out.states[:, 1:], st)


def fit(x, dt=None, t=None, *, library=None, optimizer=None, differentiation=None,
        objective=None, tune: bool = False, validation=None, budget=None, horizons=None,
        refit: bool = True, **fit_kw) -> SINDy:
    """One-call fit with default components (PR-20): `sindy.fit(X, dt=0.01)`.

    tune=True selects the configuration on validation data (PR-15, sindy.select.tune):
    objective="discovery" | "forecasting", validation= explicit validation data (otherwise an
    internal split of the raw observations), budget= number of candidate fits, horizons=
    rollout horizons in steps, refit= refit on train + validation. The result carries
    `model.selection` (SelectionReport). Selection options of sindy.select.tune pass through."""
    if tune:
        from . import select as _sel
        return _sel.tune(x, dt, t, objective=objective or "discovery", validation=validation,
                         budget=budget, horizons=horizons, refit=refit, library=library,
                         optimizer=optimizer, differentiation=differentiation, **fit_kw)
    given = [k for k, v in (("objective", objective), ("validation", validation),
                            ("budget", budget), ("horizons", horizons)) if v is not None]
    if given or refit is not True:
        raise ValueError(f"{given or ['refit']} only apply with tune=True")
    return SINDy(library, optimizer, differentiation).fit(x, dt=dt, t=t, **fit_kw)


def _warn_off_grid(ufs, t):
    """rk4 steps on the forecast grid; a held control that jumps inside a step is integrated
    as given (first-order local error), so say so (review M4 N-R1)."""
    n = max(_ctl.jumps_inside(f, t).size for f in ufs)
    if n:
        warnings.warn(f"{n} zero-order-hold control sample time(s) fall between forecast "
                      "times; rk4 cannot respect those jumps (first-order error). Put them on "
                      "the forecast grid or use an adaptive method.", RuntimeWarning, stacklevel=3)
