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

import copy
import io as _io
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import controls as _ctl
from . import differentiation as _diff
from . import libraries as _lib
from . import optimizers as _opt
from ._validate import UNIFORM_RTOL, as_states, names as _names, sample_times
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


# ----------------------------------------------------------------------------- API v2 helpers
def _pairs(n_models, m, single, all_pairs):
    """Which model evaluates which input unit (§3.7 of the v2 design): [(input, model)] and the
    leading shape of the result (None: one unbatched result). n_models is None for a shared
    model, else the number of per-trajectory coefficient matrices B."""
    if n_models is None:
        if all_pairs:
            raise ValueError('all_pairs=True applies to per-trajectory models (mode="independent" '
                             'or "shared_support"); this model has one coefficient matrix')
        return [(i, None) for i in range(m)], (None if single else (m,))
    if all_pairs:
        return ([(i, j) for j in range(n_models) for i in range(m)],
                (n_models,) if single else (n_models, m))
    if single or m == 1:
        return [(0, j) for j in range(n_models)], (n_models,)
    if m == n_models:
        return [(i, i) for i in range(m)], (m,)
    raise ValueError(f"got {m} inputs for a model with {n_models} per-trajectory coefficient "
                     f"matrices: pass one input (evaluated by every member), {n_models} inputs "
                     "(input i by member i), or all_pairs=True (every member on every input)")


def _assemble(outs, lead, as_list):
    """Arrays from _pairs back into the leading shape (a list when shapes differ)."""
    if lead is None:
        return outs[0]
    if as_list or len({o.shape for o in outs}) > 1:
        if len(lead) == 2:
            return [outs[j * lead[1]:(j + 1) * lead[1]] for j in range(lead[0])]
        return outs
    return np.stack(outs).reshape(tuple(lead) + outs[0].shape)


def _per_member(v, idx, m):
    """Reindex a per-input argument (a list of m arrays/callables or an (m, ...) array) to the
    members of _pairs; anything else is shared by every member and passed unchanged."""
    if _is_member_list(v, m):
        return [v[i] for i in idx] if isinstance(v, (list, tuple)) else np.asarray(v)[idx]
    return v


def _join(out, lead):
    """Result of _rollout for the members of _pairs → the v2 result shape: a Forecast (lead None),
    a BatchForecast with leading axes `lead`, or a list where members have different lengths.
    A list of equally long Forecasts (members with their own times) becomes one BatchForecast
    whose t is (M, K)."""
    if lead is None:
        return out
    if isinstance(out, list):
        if len({f.states.shape for f in out}) > 1:
            return out if len(lead) == 1 else \
                [out[j * lead[1]:(j + 1) * lead[1]] for j in range(lead[0])]
        out = BatchForecast(np.stack([f.t for f in out]), np.stack([f.states for f in out]),
                            tuple(f.status for f in out))
    if len(lead) == 1:
        return out
    b, m = lead
    st = tuple(out.status[j * m:(j + 1) * m] for j in range(b))
    t = out.t if out.t.ndim == 1 else out.t.reshape((b, m) + out.t.shape[1:])
    return BatchForecast(t, out.states.reshape((b, m) + out.states.shape[1:]), st)


def _positive_steps(steps):
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    return int(steps)


def _same_step(a, b) -> bool:
    """Two steps agree to the package's uniformity tolerance (UNIFORM_RTOL, as sample_times)."""
    return a is not None and b is not None and abs(a - b) <= UNIFORM_RTOL * abs(b)


def _uniform_step(h):
    """The fitted uniform step: a float, None (irregular), or one per trajectory."""
    if isinstance(h, list):
        return h[0] if all(_same_step(v, h[0]) for v in h) else None
    return h


def _array_steps(xs, ts):
    """The uniform step of each time array (None where irregular), validated by sample_times."""
    return [sample_times(xi.shape[0], t=ti)[0] for xi, ti in zip(xs, ts)]


def _map_controls(u, steps):
    """Discrete maps step from t[j] to t[j+1] with u[j]: samples at the steps + 1 output times
    lose their last row (v1 also accepts exactly `steps` rows)."""
    if isinstance(u, np.ndarray) and u.ndim >= 2 and u.shape[-2] == steps + 1:
        return u[..., :steps, :]
    if isinstance(u, (list, tuple)) and u and all(isinstance(v, np.ndarray) for v in u):
        return [v[:steps] if v.ndim == 2 and v.shape[0] == steps + 1 else v for v in u]
    return u


def _is_step(t) -> bool:
    """t is one time step (a scalar), not sample times (an array, or a list of arrays that may
    differ in length)."""
    return t is not None and not isinstance(t, (list, tuple)) and np.ndim(t) == 0


class _Model:
    """Shared fitting, prediction and display; subclasses define the targets and forecasts."""
    kind = ""
    _lhs = "{}'"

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
                f"{what} is not supported for PDE models: use simulate(u0, t) to integrate the "
                "fitted PDE from an initial field (periodic grids; docs/pde.md) and "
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

    def coefficients(self, as_dict: bool = False):
        """A copy of Ξ, shape (P, D) (mode="shared") or (B, P, D) (per-trajectory modes): rows
        follow `term_names`, columns follow `state_names`.
        as_dict=True: {equation: {term: value}} with the nonzero coefficients only, keyed by
        state name and term name as printed (e.g. {"y": {"x": 28.0, "y": -1.0, "x z": -1.0}}).
        Per-trajectory models have one dictionary per trajectory: use model[i]."""
        if not as_dict:
            return self._get("coef").copy()
        return coefficient_dict(self._lookup_coef(), self._get("feature_names"),
                                self._get("term_names"))

    def coefficient(self, equation: str, term: str) -> float:
        """One coefficient by name: model.coefficient("y", "x z") is the coefficient of the
        term "x z" in the equation for y (0.0 when the term was not selected). equation: a
        state name, or the left-hand side as printed ("y'", or "y[k+1]" for discrete models);
        term: a name from `term_names`, as equations() prints it. Unknown names raise a
        ValueError listing the valid ones. Per-trajectory models: model[i].coefficient(...)."""
        return lookup_coefficient(self._lookup_coef(), self._get("feature_names"),
                                  self._get("term_names"), equation, term, self._lhs)

    def _lookup_coef(self):
        coef = self._get("coef")
        if coef.ndim == 3:
            raise ValueError(f"this model has one coefficient matrix per trajectory "
                             f"({coef.shape[0]}): look up trajectory i with model[i].coefficient"
                             "(...) or model[i].coefficients(as_dict=True)")
        return coef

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

    # ------------------------------------------------------------------ API v2
    @property
    def state_names(self) -> list[str]:
        return list(self._get("feature_names"))

    @property
    def discrete(self) -> bool:
        return self.kind == "discrete"

    @property
    def lags(self) -> int:
        return 1

    @property
    def settings(self) -> dict:
        """The resolved fit arguments: sindy.fit(x, t, **model.settings) refits this model's
        configuration (with the chosen values, without tuning) on new data. For a tuned model
        this is not the same fit as the returned one: tuning refits on train + validation only
        (sindy.select.Options(refit=...))."""
        out = {"library": self.library, "optimizer": self.optimizer}
        if self.kind == "continuous":
            out["differentiation"] = self.differentiation
        else:
            out["discrete"] = True
        out["mode"] = self._get("mode")
        if self._get("status").weights == "trajectories":
            out["balance_trajectories"] = True
        return out

    def _n_models(self):
        c = self._get("coef")
        return c.shape[0] if c.ndim == 3 else None

    def __len__(self) -> int:
        n = self._n_models()
        if n is None:
            raise TypeError('len() applies to per-trajectory models (mode="independent" or '
                            '"shared_support"); this model has one coefficient matrix')
        return n

    def __getitem__(self, i):
        """Trajectory i of a per-trajectory model, as an ordinary shared model."""
        n = len(self)
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not -n <= i < n:
            raise IndexError(f"trajectory index {i!r} out of range ({n} trajectories)")
        m = copy.copy(self)
        f = dict(self._fit)
        f.update(coef=f["coef"][i].copy(), support=f["support"][i].copy(), mode="shared")
        if f.get("ensemble"):
            f["ensemble"] = {k: v[i] for k, v in f["ensemble"].items()}
        if f.get("ends"):
            f["ends"] = {"x": [f["ends"]["x"][i]], "t": [f["ends"]["t"][i]], "multi": False}
        m._fit, m._rhs_cache = f, {}
        return m

    def __call__(self, x, u=None, *, grid=None, all_pairs=False):
        """The learned right-hand side evaluated on x: derivatives dx/dt (continuous models) or
        next states x[k+1] (discrete models). x: one trajectory (T, D), one state (D,), a batch
        (M, T, D) or a list of trajectories; PDE models take fields (on `grid`, default the
        fitted grid). Several models: one input is used by every model; M inputs with M =
        number of models are paired (input i with model i); all_pairs=True evaluates every model
        on every input."""
        if self._grid() is not None or grid is not None:
            if all_pairs:
                raise ValueError("all_pairs applies to ODE models")
            return self.predict_derivative(x, u, grid=grid)
        multi = _is_multi(x)
        xs, one = (list(x), False) if multi else ([x], False)
        if not multi and np.ndim(x) == 1 and self._get("n_state") > 1:   # one state (D,)
            xs, one = [np.asarray(x, dtype=np.float64)[None]], True
            u = None if u is None else np.atleast_2d(np.asarray(u, dtype=np.float64))
        us = _per_trajectory(u, len(xs), multi, "u")
        pairs, lead = _pairs(self._n_models(), len(xs), not multi, all_pairs)
        outs = [self._predict(xs[i], us[i], j) for i, j in pairs]
        return _assemble([o[0] for o in outs] if one else outs, lead,
                         isinstance(x, (list, tuple)))

    def _initial(self, x0):
        """Initial states (M, D) and whether a single unbatched state was given."""
        d = self._get("n_state")
        a = np.asarray(x0, dtype=np.float64)
        if a.ndim == 0 and d == 1:
            a = a.reshape(1)
        if a.ndim == 1 and a.size == d:
            return a[None], True
        if a.ndim == 2 and a.shape[1] == d:
            return a, False
        raise ValueError(f"initial states must have shape ({d},) for one state or (M, {d}) for "
                         f"M states, got {a.shape}"
                         + ("; with one state variable pass a scalar or an (M, 1) array"
                            if d == 1 else ""))

    def _drive(self, starts, single, all_pairs, u, run):
        """Run `run(x0, u, trajectory, idx)` for the members chosen by _pairs."""
        pairs, lead = _pairs(self._n_models(), len(starts), single, all_pairs)
        idx = [i for i, _ in pairs]
        traj = None if self._n_models() is None else np.array([j for _, j in pairs])
        x0 = starts[0] if lead is None else starts[idx]
        return _join(run(x0, _per_member(u, idx, len(starts)), traj, idx), lead)

    def _continuation(self, x, t):
        """(last rows, last times, step, single) of the trajectories forecast() continues."""
        lags, n = self.lags, self._get("n_state")
        if x is None:
            e = self._fit.get("ends")
            if e is None:
                raise ValueError("this model holds no fitted trajectory ends (it was loaded from "
                                 "a file written before API v2, which did not store them): pass "
                                 "the observations to continue, forecast(x, steps=...)")
            if t is not None:
                raise ValueError("t= gives the sample times of x; forecast(steps=...) continues "
                                 "the fitted trajectories from their stored last times")
            return e["x"], e["t"], self._forecast_step([]), not e["multi"]
        xs, multi = _trajectories(x, "x")
        for xi in xs:
            if xi.shape[1] != n or xi.shape[0] < lags:
                raise ValueError(f"observations must have {n} state variable(s) and at least "
                                 f"{lags} row(s), got {xi.shape}; forecast(x, steps) continues "
                                 "observed trajectories (T, D) - to start from initial states "
                                 "use simulate(x0, steps=...)")
        if t is None:
            last, steps = [None] * len(xs), []
        elif _is_step(t):
            last, steps = [(xi.shape[0] - 1) * float(t) for xi in xs], [float(t)]
        else:
            _times(xs, None, t, multi)                       # validates the time arrays
            ts = list(t) if multi and isinstance(t, (list, tuple)) else [t] * len(xs)
            last = [float(np.asarray(ti, dtype=np.float64)[-1]) for ti in ts]
            steps = _array_steps(xs, ts)                     # None where a t is irregular
        h = self._forecast_step(steps)
        last = [(xi.shape[0] - 1) * h if v is None else v for xi, v in zip(xs, last)]
        return [xi[-lags:] for xi in xs], last, h, not multi

    def _forecast_step(self, given):
        """Spacing of forecast times: the fitted uniform step; for a continuous model fitted on
        irregular samples, the uniform step of the t given with x. A discrete model is valid
        only at its fitted step. `given`: one step per given time array (None if irregular);
        steps agree within UNIFORM_RTOL, the tolerance under which fit calls t uniform."""
        h = _uniform_step(self._get("dt"))
        same = bool(given) and all(_same_step(g, given[0]) for g in given)
        if self.kind == "continuous":
            if h is not None:
                return h
            if given and same:
                return given[0]
            raise ValueError("no uniform time step: the model was fitted on irregular samples; "
                             "pass uniformly sampled t with x, or use simulate(x0, t) with "
                             "explicit times")
        if h is not None:
            bad = [g for g in given if not _same_step(g, h)]
            if bad:
                got = "t not uniformly spaced" if bad[0] is None else f"t with step {bad[0]}"
                raise ValueError(f"a discrete model is valid only at its fitted step dt={h}, "
                                 f"got {got}")
            return h
        if given and not same:
            raise ValueError("t must be uniformly spaced: a discrete model steps once per interval")
        return given[0] if given else 1.0

    def _store_ends(self, xs, dt, t, multi):
        """Keep what forecast(steps=...) continues: the raw last rows and last times."""
        if self._fit is None or self._fit.get("grid") is not None:
            return
        n = len(xs)
        if t is not None:
            ts = list(t) if multi and isinstance(t, (list, tuple)) else [t] * n
            last = [float(np.asarray(ti, dtype=np.float64)[-1]) for ti in ts]
        else:
            hs = list(dt) if dt is not None and np.ndim(dt) == 1 else [dt] * n
            last = [(xi.shape[0] - 1) * (1.0 if h is None else float(h)) for xi, h in zip(xs, hs)]
        self._fit["ends"] = {"x": [xi[-self.lags:].copy() for xi in xs], "t": last,
                             "multi": multi}

    def simulation_error(self, x, t=None, *, u=None, **kw) -> dict:
        """Simulate from x[0] over the times of x and compare with x: rmse over valid rows,
        nrmse = rmse / std(x), ok, t_last_valid, n_valid (v1: rollout_error)."""
        if self.kind == "discrete":
            x = as_states(x, min_samples=2)
            f = self.simulate(x[0], steps=x.shape[0] - 1, u=u, **kw)
            n = f.status.n_valid
            e = rmse(f.states[:n], x[:n])
            return {"rmse": e, "nrmse": e / float(np.std(x)) if np.std(x) > 0 else float("nan"),
                    "ok": f.status.ok, "t_last_valid": f.status.t_last_valid, "n_valid": n}
        if _is_step(t):
            return self.rollout_error(x, dt=t, u=u, **kw)
        return self.rollout_error(x, t=t, u=u, **kw)

    def __str__(self) -> str:
        if self._fit is None:
            return repr(self)
        with _io.StringIO() as buf:
            self.print(file=buf)
            return buf.getvalue().rstrip("\n")

    # ------------------------------------------------------------------ display
    def equations(self, precision: int = 3, trajectory=None) -> list:
        """Right-hand sides as strings, e.g. '-10.000 x0 + 10.000 x1 - 0.500'. Terms whose
        coefficient rounds to zero at this precision are hidden; summary() counts them.
        Per-trajectory models: pass trajectory=i, or get one list per trajectory."""
        return self._equations(precision, trajectory, pysindy=False)

    def _equations(self, precision, trajectory, pysindy):
        """pysindy=True: PySINDy's format (' 1.000 x0 + -0.500 1'), kept for the compat layer;
        otherwise signs join the terms and the constant term prints as a bare number (M8c U14)."""
        if self._per_traj and trajectory is None:
            return [self._equations(precision, i, pysindy)
                    for i in range(self._get("coef").shape[0])]
        coef, tn = self._coef_for(trajectory), self._get("term_names")
        out = []
        for j in range(coef.shape[1]):
            kept = [(c, n) for c, n in zip(coef[:, j], tn) if np.round(c, precision) != 0]
            if pysindy:
                parts = [f"{c: .{precision}f} {n}" for c, n in kept]
                out.append(" + ".join(parts) if parts else f"{0: .{precision}f}")
                continue
            text = ""
            for k, (c, n) in enumerate(kept):
                term = f"{abs(c):.{precision}f}" + ("" if n == "1" else f" {n}")
                text += (("-" if c < 0 else "") if k == 0 else (" - " if c < 0 else " + ")) + term
            out.append(text or f"{0:.{precision}f}")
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

    def simulate(self, x0, t=None, *, steps=None, u=None, u_interp: str = "linear", stop=None,
                 all_pairs: bool = False, method: str | None = None, rtol: float | None = None,
                 atol: float | None = None, max_abs: float = 1e10, **solver_options):
        """Integrate from initial state(s): x0 (D,) → one trajectory, (M, D) → a batch. Give
        times `t` (t[0] is the time of x0; a list gives each member its own times) or `steps`
        (times 0, dt, ..., steps·dt with the fitted dt). Row 0 of the result is x0. u: a
        callable u(t) or samples at the output times (one per member allowed), interpolated by
        u_interp ("linear", "zoh", "cubic"), never extrapolated. method: any solve_ivp method or
        "rk4" (a batch on common times in one vectorized loop; fixed step, so check the step is
        small enough: much faster than the default LSODA with rtol=atol=1e-12 for large
        batches). Divergence past max_abs or a solver failure ends that member (NaN after it;
        .status says when and why).
        Several models (mode="independent" or "shared_support"): one input is used by every
        model; M inputs with M = number of models are PAIRED, input i with model i (not crossed,
        even if every combination was meant); all_pairs=True evaluates every model on every
        input, giving (model, input, time, state). The result has .x, .t, .status and works
        with np.asarray(result).
        method, rtol, atol default to "LSODA", 1e-12, 1e-12 (ODE models) and "RK45", 1e-6,
        1e-8 (PDE models).
        PDE models (fitted with grid=): x0 is one initial field (*space, D) on the fitted grid
        and the result's .x is the field (T, *space, D). Method of lines: the fitted right-hand
        side, with the library's spatial derivatives, is integrated in time; every spatial axis
        must be periodic (boundary conditions are not part of the fitted model). Weak-form
        models are simulated with the identified strong-form equation (docs/pde.md)."""
        if stop is not None:
            raise ValueError("stop= applies to discrete models; a continuous simulation ends at "
                             "the last time or on divergence (max_abs)")
        if self._grid() is not None:
            for k, v in (("u", u), ("all_pairs", all_pairs or None)):
                if v is not None:
                    raise ValueError(f"{k}= does not apply to PDE models")
            from . import pde as _pde
            return _pde.simulate_field(self, x0, t, steps, method=method or "RK45",
                                       rtol=1e-6 if rtol is None else rtol,
                                       atol=1e-8 if atol is None else atol, max_abs=max_abs,
                                       **solver_options)
        method = method or "LSODA"
        rtol = 1e-12 if rtol is None else rtol
        atol = 1e-12 if atol is None else atol
        self._refuse_field("simulate")
        x0s, single = self._initial(x0)

        def run(x0m, um, traj, idx):
            tt = _per_member(t, idx, len(x0s)) if isinstance(t, (list, tuple)) else t
            return self._rollout(x0m, steps, tt, method, rtol, atol, True, u=um,
                                 control=u_interp, trajectory=traj, max_abs=max_abs,
                                 **solver_options)
        return self._drive(x0s, single, all_pairs, u, run)

    def forecast(self, x=None, *, steps, t=None, u=None, u_interp: str = "linear",
                 all_pairs: bool = False, method: str = "LSODA", rtol: float = 1e-12,
                 atol: float = 1e-12, max_abs: float = 1e10, **solver_options):
        """Continue observed trajectories `steps` samples into the future, from their last raw
        observation (nothing is refitted, smoothed or differentiated). x=None continues the
        trajectories given to fit; otherwise x holds new observations (T, D), (M, T, D) or a
        list, sampled at `t` (a step or times; default the fitted step). Forecast times are
        t[-1] + dt, ..., t[-1] + steps·dt. u: inputs at the last observation time and at each
        forecast time (steps + 1 rows) or a callable. Returns only the future samples.
        Several models (mode="independent" or "shared_support"): one input is used by every
        model; M inputs with M = number of models are PAIRED, input i with model i (not crossed,
        even if every combination was meant); all_pairs=True evaluates every model on every
        input, giving (model, input, time, state). The result has .x, .t, .status and works
        with np.asarray(result)."""
        self._refuse_field("forecast")
        steps = _positive_steps(steps)
        rows, last, h, single = self._continuation(x, t)
        grids = [tl + h * np.arange(steps + 1) for tl in last]
        same = all(g[0] == grids[0][0] for g in grids)

        def run(x0m, um, traj, idx):
            tt = grids[0] if same else [grids[i] for i in idx]
            return self._rollout(x0m, None, tt, method, rtol, atol, False, u=um,
                                 control=u_interp, trajectory=traj, max_abs=max_abs,
                                 **solver_options)
        return self._drive(np.stack([r[-1] for r in rows]), single, all_pairs, u, run)

    def _rollout(self, x0, steps: int | None = None, t=None, method: str = "LSODA",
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
        self._refuse_field("simulate")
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
        f = self._rollout(x[0], t=t, include_initial=True, u=u, trajectory=trajectory,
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
    step is involved. Equations print as "x0[k+1] = 0.500 x0[k]" (PRT-03)."""
    kind = "discrete"
    _lhs = "{}[k+1]"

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

    def simulate(self, x0, t=None, *, steps=None, u=None, stop=None, all_pairs: bool = False,
                 max_abs: float = 1e10):
        """Iterate the map from initial state(s) x0 (D,) or (M, D): `steps` steps, or one step per
        interval of `t` (uniform, at the fitted step). Row 0 is x0. u: inputs, u[j] used for the
        step from row j to j + 1 (steps rows; samples at all steps + 1 output times lose the
        last row), one array per member allowed, or a callable u(k). stop: a predicate on a new
        state that ends that member. Times: t, or 0, dt, ... (step indices without a fitted dt)."""
        x0s, single = self._initial(x0)
        if (steps is None) == (t is None):
            raise ValueError("pass exactly one of t or steps")
        if t is not None:
            tt = np.asarray(t, dtype=np.float64)
            if tt.ndim != 1 or tt.size < 2:
                raise ValueError("t must be a 1-D array of at least two times")
            h = self._forecast_step([sample_times(tt.size, t=tt)[0]])
            steps, t0 = tt.size - 1, float(tt[0])
        else:
            h = self._forecast_step([])
            steps, t0 = _positive_steps(steps), 0.0

        def run(x0m, um, traj, idx):
            out = self._rollout(x0m, steps, u=_map_controls(um, steps), trajectory=traj,
                                include_initial=True, stop=stop, max_abs=max_abs)
            return _retime(out, t0, h)
        return self._drive(x0s, single, all_pairs, u, run)

    def forecast(self, x=None, *, steps, t=None, u=None, all_pairs: bool = False,
                 stop=None, max_abs: float = 1e10):
        """Continue observed trajectories `steps` steps from their last raw observation. x=None
        continues the trajectories given to fit; otherwise new observations (T, D), (M, T, D)
        or a list, with optional times t. u: inputs at the last observation and at each future
        step (steps + 1 rows, the last unused) or `steps` rows. Returns the future samples.
        Several models (mode="independent" or "shared_support"): one input is used by every
        model; M inputs with M = number of models are PAIRED, input i with model i (not crossed,
        even if every combination was meant); all_pairs=True evaluates every model on every
        input, giving (model, input, time, state). The result has .x, .t, .status and works
        with np.asarray(result)."""
        steps = _positive_steps(steps)
        rows, last, h, single = self._continuation(x, t)

        def run(x0m, um, traj, idx):
            out = self._rollout(x0m, steps, u=_map_controls(um, steps), trajectory=traj,
                                stop=stop, max_abs=max_abs)
            if len({last[i] for i in idx}) == 1:
                return _retime(out, last[idx[0]], h)
            members = [out] if isinstance(out, Forecast) else [out[k] for k in range(len(out))]
            return [_retime(f, last[i], h) for f, i in zip(members, idx)]
        return self._drive(np.stack([r[-1] for r in rows]), single, all_pairs, u, run)

    def _rollout(self, x0, steps: int, *, u=None, trajectory=None, include_initial: bool = False,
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


def _name_index(what, given, valid, alternatives=()):
    """Position of `given` in `valid` (whitespace-normalized; `alternatives` are other spellings
    with the same positions). Unknown or ambiguous names raise a ValueError naming the valid
    ones."""
    if not isinstance(given, str):
        raise TypeError(f"{what} must be a name (str), got {type(given).__name__}")
    key = " ".join(given.split())
    for names in (list(valid), list(alternatives)):
        if names.count(key) > 1:
            raise ValueError(f"the {what} name {key!r} is not unique in this model "
                             f"(positions {[i for i, n in enumerate(names) if n == key]}); "
                             "index coefficients() by position instead")
        if key in names:
            return names.index(key)
    raise ValueError(f"unknown {what} {given!r}; valid {what}s: {list(valid)}")


def lookup_coefficient(coef, eq_names, term_names, equation, term, lhs="{}'"):
    """coef[term, equation] by name (see _Model.coefficient)."""
    j = _name_index("equation", equation, eq_names, [lhs.format(n) for n in eq_names])
    i = _name_index("term", term, term_names)
    return float(coef[i, j])


def coefficient_dict(coef, eq_names, term_names):
    """{equation: {term: value}} of the nonzero entries of a (P, D) coefficient matrix."""
    for n in term_names:
        _name_index("term", n, term_names)          # duplicate names cannot be dictionary keys
    return {e: {n: float(coef[i, j]) for i, n in enumerate(term_names) if coef[i, j] != 0}
            for j, e in enumerate(eq_names)}


def _refuse_pde_library(lib):
    if hasattr(lib, "transform_field") or hasattr(lib, "weak_rows"):
        raise ValueError(f"{type(lib).__name__} needs PDE field data: pass the spatial grid, "
                         "fit(u, dt=..., grid=sindy.Grid(...)) with u of shape (T, *space, D)")


def _retime(out, t0, h):
    """Discrete rollouts count steps from 0 at the start state; give them times t0 + k·h."""
    if t0 == 0.0 and h == 1.0:
        return out
    if isinstance(out, Forecast):
        s = out.status
        return Forecast(t0 + h * out.t, out.states, RolloutStatus(
            s.ok, s.message, t0 + h * s.t_last_valid, s.n_valid, s.nfev))
    st = tuple(RolloutStatus(s.ok, s.message, t0 + h * s.t_last_valid, s.n_valid, s.nfev)
               for s in out.status)
    return BatchForecast(t0 + h * out.t, out.states, st)


def _drop_first(out: BatchForecast) -> BatchForecast:
    st = tuple(RolloutStatus(s.ok, s.message, s.t_last_valid, max(s.n_valid - 1, 0), s.nfev)
               for s in out.status)
    return BatchForecast(out.t[1:], out.states[:, 1:], st)


def fit(x, t=None, *, u=None, x_dot=None, x_next=None, discrete=None, lags=None,
        lag_step: int = 1, library=None, optimizer=None, differentiation=None, mode: str = "shared",
        balance_trajectories: bool = False, sample_weight=None, grid=None, state_names=None,
        control_names=None, time_unit=None, autotune: bool = False, objective=None,
        validation=None, tuning=None, **v1):
    """Fit a SINDy model: `model = sindy.fit(X, t)`.

    x: one trajectory (T, D), a list of trajectories (lengths may differ), or a stacked
    (B, T, D) array of B trajectories (with grid=, a field (T, *spatial, D) or a list of
    fields). t: the time step (scalar) or the sample times (one array, or one per trajectory);
    required for continuous models, optional for discrete ones. u: inputs sampled with x.
    x_dot / x_next: measured derivatives (continuous) / next states (discrete) instead of
    differentiating / shifting x.
    discrete=True fits a map x[k+1] = f(x[k]); lags=L a delay model on the last L samples
    (discrete implied); lag_step=s spaces those samples s steps apart, x[k], x[k-s], ...,
    x[k-(L-1)s] (default 1: consecutive samples; lags="auto" still tunes only L). library, optimizer, differentiation: components (defaults
    Polynomial(2), STLSQ(threshold=0.1, alpha=0.05), FiniteDifference(order=2); PDELibrary()
    when grid is given). mode: "shared" (one Ξ), "independent" (one Ξ per trajectory) or
    "shared_support" (common support, own values). balance_trajectories: equal total weight per
    trajectory (mode="shared"). sample_weight: one weight array per trajectory.
    Tuning: a setting given as "auto" or as a list of candidates (STLSQ(threshold=), STLSQ(alpha=),
    SR3(lam=), Lasso(alpha=), Polynomial(degree=), SmoothedFiniteDifference(window_length=),
    differentiation=, lags=, library=[...]) is chosen on validation data; autotune=True does
    that for every component you did not pass. objective: "discovery" (default) or
    "forecasting"; validation: explicit validation trajectories; tuning: sindy.select.Options.
    Settings you give explicitly are never changed. After tuning, diagnostics in
    model.selection.checks are raised as UserWarnings (e.g. the discovery and forecasting
    criteria disagree; a tuned delay model diverges in a long rollout). See
    docs/guide/selection.md and docs/guide/trajectories.md."""
    if isinstance(lag_step, bool) or not isinstance(lag_step, (int, np.integer)) or lag_step < 1:
        raise ValueError(f"lag_step must be a positive integer, got {lag_step!r}")
    if lag_step != 1 and (lags is None or (not isinstance(lags, (str, list, tuple)) and
                                           int(lags) == 1)):
        raise ValueError("lag_step applies to delay models: pass lags=L with L > 1 (or "
                         "lags=\"auto\" / a list of lags)")
    if v1:
        t, state_names, balance_trajectories, legacy = _v1_arguments(
            v1, t, state_names, balance_trajectories)
        if legacy is not None:
            if lag_step != 1:
                raise ValueError("lag_step is not available with the v1 tune=True; use "
                                 "sindy.fit(x, t, lags=\"auto\", lag_step=...)")
            from . import select as _sel
            return _sel.tune(x, legacy.pop("dt"), legacy.pop("t"), library=library,
                             optimizer=optimizer, differentiation=differentiation, u=u,
                             feature_names=state_names, control_names=control_names,
                             time_unit=time_unit, objective=objective or "discovery",
                             validation=validation, **legacy, **{k: v for k, v in (
                                 ("lags", lags), ("grid", grid), ("x_dot", x_dot),
                                 ("sample_weight", sample_weight),
                                 ("mode", None if mode == "shared" else mode),
                                 ("weights", "trajectories" if balance_trajectories else None))
                                 if v is not None})
    if lags is not None and discrete is False:
        raise ValueError("lags applies to discrete models: continuous delay equations are not "
                         "supported (omit discrete=False)")
    is_map = bool(discrete) or lags is not None
    dt, tt = (t, None) if _is_step(t) else (None, t)
    weights = "trajectories" if balance_trajectories else "samples"
    from . import _auto
    if grid is not None:
        if is_map:
            raise ValueError("discrete and lags do not apply to PDE field data (grid=)")
        if x_next is not None:
            raise ValueError("x_next applies to discrete models")
        _auto.refuse_tuning("PDE field data (grid=)", autotune, library, optimizer,
                            differentiation, lags)
        if library is None:
            from .pde import PDELibrary
            library = PDELibrary()          # D1: a pointwise Polynomial fits nothing useful
        return SINDy(library, optimizer, differentiation).fit(
            x, dt, tt, x_dot=x_dot, feature_names=state_names, time_unit=time_unit, u=u,
            control_names=control_names, mode=mode, weights=weights,
            sample_weight=sample_weight, grid=grid)
    if is_map:
        for k, v in (("differentiation", differentiation), ("x_dot", x_dot)):
            if v is not None:
                raise ValueError(f"{k} does not apply to discrete models (they regress x[k+1] "
                                 "on x[k], nothing is differentiated)")
    else:
        if x_next is not None:
            raise ValueError("x_next applies to discrete models (discrete=True)")
        if t is None:
            raise ValueError("continuous models need the sampling: sindy.fit(x, t) with t the "
                             "time step or the sample times (for a map pass discrete=True)")
    model = _auto.fit(x, dt=dt, t=tt, u=u, x_dot=x_dot, x_next=x_next, is_map=is_map, lags=lags,
                      lag_step=int(lag_step), library=library, optimizer=optimizer, differentiation=differentiation,
                      mode=mode, weights=weights, sample_weight=sample_weight,
                      state_names=state_names, control_names=control_names,
                      time_unit=time_unit, autotune=autotune, objective=objective,
                      validation=validation, tuning=tuning)
    xs, multi = _trajectories(x, "x")
    model._store_ends(xs, dt, tt, multi)
    return model


_V1_FIT = {"dt": "t", "feature_names": "state_names",
           "weights": 'balance_trajectories=True (for weights="trajectories")',
           "tune": "autotune=True or a setting given as \"auto\"", "budget": "tuning=",
           "horizons": "tuning=", "refit": "tuning="}


def _v1_arguments(v1, t, state_names, balance):
    """API v1 keyword arguments of fit, accepted for one release with a FutureWarning.
    tune=True keeps its v1 meaning exactly (sindy.select.tune); returns its options."""
    bad = sorted(set(v1) - set(_V1_FIT))
    if bad and not v1.get("tune"):
        raise TypeError(f"fit() got unexpected keyword argument(s) {bad}")
    warnings.warn("sindy.fit: " + ", ".join(f"{k}= is the v1 name, use {_V1_FIT[k]}"
                                            for k in v1 if k in _V1_FIT),
                  FutureWarning, stacklevel=3)
    dt = v1.pop("dt", None)
    if dt is not None and t is not None:
        raise ValueError("pass exactly one of dt or t (t is the step or the sample times)")
    names = v1.pop("feature_names", None)
    if names is not None:
        if state_names is not None:
            raise ValueError("pass state_names only (feature_names is its v1 name)")
        state_names = names
    w = v1.pop("weights", "samples")
    if w not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, got {w!r}")
    balance = balance or w == "trajectories"
    if v1.pop("tune", False):
        return t, state_names, balance, {"dt": dt, "t": t, **v1}
    if v1:
        raise ValueError(f"{sorted(v1)} only apply with tune=True")
    if dt is not None:
        t = dt
    return t, state_names, balance, None


def _warn_off_grid(ufs, t):
    """rk4 steps on the forecast grid; a held control that jumps inside a step is integrated
    as given (first-order local error), so say so (review M4 N-R1)."""
    n = max(_ctl.jumps_inside(f, t).size for f in ufs)
    if n:
        warnings.warn(f"{n} zero-order-hold control sample time(s) fall between forecast "
                      "times; rk4 cannot respect those jumps (first-order error). Put them on "
                      "the forecast grid or use an adaptive method.", RuntimeWarning, stacklevel=3)
