"""Validation-based model selection (MASTER_PLAN §7.2, FEATURE_MATRIX PR-15, PR-06).

    model = sindy.fit(X, t, autotune=True)                                 # internal split
    model = sindy.fit(X, t, autotune=True, objective="forecasting", validation=X_valid)
    model.selection                                                        # SelectionReport
    model.selection.checks                                                 # diagnostics

Pipeline (docs/guide/selection.md):
  1. split the RAW observations (`split`): several trajectories → hold out complete trajectories;
     one trajectory → chronological blocks train | gap | valid (or rolling origins), with an
     optional sealed tail (`test_fraction`) that is never read. The purge gap is the largest
     stencil reach over the pool's differentiations and the reference, plus one. Differentiation and smoothing are then
     applied to every block separately, so no filter reads across a boundary.
  2. build the candidate pool from the TRAINING block only (`candidate_pool`): data-scaled
     thresholds (or alpha/lam), ridge alpha, polynomial degree, differentiation settings.
     A pool is a list of plain config dicts; every criterion sees the same pool.
  3. fit every candidate on the training block(s) and score it on validation data only
     (`evaluate`): derivative error against a fixed reference differentiation, one-step error,
     multi-step rollout error at prespecified horizons (failures charged), support stability,
     sparsity–accuracy frontier, AIC/BIC (where the i.i.d. Gaussian assumption is defensible).
  4. choose with a predeclared rule (`select`): one standard error with independent validation
     units, otherwise a frozen 5 % tolerance; ties → fewer terms, larger threshold, pool order.
  5. refit the chosen configuration on train + validation (predeclared, `refit=True`).
Ground truth is never an input. The oracle pick used by the benchmark lives outside src/.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import differentiation as _diff
from . import libraries as _lib
from . import optimizers as _opt
from ._validate import as_states

__all__ = ["Segment", "Fold", "Split", "SelectionReport", "split", "reach",
           "candidate_pool", "evaluate", "select", "tune", "Options", "CRITERIA", "TOLERANCE",
           "MAX_ERROR"]

TOLERANCE = 0.05          # frozen relative tolerance when no independent validation units exist
ABS_TOL = 1e-8            # losses closer than this to the best are ties (numerical resolution)
MAX_ERROR = 10.0          # normalized rollout error charged to a failed rollout (and the cap)
MIN_TRAIN = 20            # fallback rule: fewer training samples than max(MIN_TRAIN, 2 P) ...
MIN_VALID = 10            # ... or a validation unit shorter than max(MIN_VALID, 2 reach + 3)
IC_RHO_MAX = 0.3          # AIC/BIC applicable iff |lag-1 autocorrelation| of thinned residuals ≤
DEFAULT_HORIZONS = (10, 25, 50)
DEFAULT_BUDGET = 200
UNKNOWN_REACH = 10        # samples assumed for a differentiation that declares no reach
# fixed reference for validation derivatives: the same target for every candidate, whatever its
# own differentiation (§7.2: no candidate gets cleaner validation derivatives). Local cubic fit
# over 9 samples: O(h^4) on clean data, ~20x lower derivative noise variance than a central
# difference.
DEFAULT_REFERENCE = _diff.SavitzkyGolay(left=4, right=4, order=3, iwindow=True)

# criterion → (table column, sense); "max" columns are turned into losses by select()
CRITERIA = {"derivative": ("derivative", "min"), "one_step": ("one_step", "min"),
            "rollout": ("rollout", "min"), "stability": ("stability", "max"),
            "aic": ("aic", "min"), "bic": ("bic", "min")}
# E1 (D-0046; evidence M6.5a and M8f Phase B): both objectives score candidates by validation
# simulation (rollout) error; discovery over short horizons (fidelity of the identified equations),
# forecasting over long ones. Before E1 discovery used the derivative criterion; pass
# criterion="derivative" (and horizons=(10, 25, 50) for forecasting) to reproduce it.
OBJECTIVES = {"discovery": "rollout", "forecasting": "rollout"}
OBJECTIVE_HORIZONS = {"discovery": DEFAULT_HORIZONS, "forecasting": (100, 250, 500)}
CRITERION_LABELS = {"derivative": "derivative error", "one_step": "one-step prediction error",
                    "rollout": "simulation error", "stability": "support stability",
                    "aic": "AIC", "bic": "BIC"}
REPORT_SCHEMA = 2         # as_dict() layout version; 2 adds "schema" (E1, D-0046)


# =========================================================================== splits
@dataclass(frozen=True)
class Segment:
    """Half-open sample range [start, stop) of trajectory `traj` (raw observation indices)."""
    traj: int
    start: int
    stop: int

    @property
    def n(self) -> int:
        return self.stop - self.start

    def as_dict(self) -> dict:
        return {"traj": self.traj, "start": self.start, "stop": self.stop}


@dataclass(frozen=True)
class Fold:
    """One training/validation arrangement. `valid` holds validation units (each a list of
    segments scored together); `gap` the purged samples, read by nobody."""
    train: tuple
    valid: tuple
    gap: tuple = ()

    def as_dict(self) -> dict:
        return {"train": [s.as_dict() for s in self.train],
                "valid": [[s.as_dict() for s in u] for u in self.valid],
                "gap": [s.as_dict() for s in self.gap]}


@dataclass(frozen=True)
class Split:
    """Index ranges on the raw observations. kind: "trajectories" (held-out trajectories),
    "block" (chronological train | gap | valid), "rolling" (rolling origins) or "explicit"
    (validation= data: trajectories n_train.. are the validation data). `test` segments are the
    sealed tail: never read by fitting, selection or refit."""
    kind: str
    folds: tuple
    purge: int
    lengths: tuple
    test: tuple = ()
    n_train_trajectories: int | None = None

    @property
    def n_units(self) -> int:
        return sum(len(f.valid) for f in self.folds)

    def as_dict(self) -> dict:
        return {"kind": self.kind, "purge": self.purge, "lengths": list(self.lengths),
                "folds": [f.as_dict() for f in self.folds],
                "test": [s.as_dict() for s in self.test], "n_units": self.n_units}

    def describe(self) -> str:
        f = self.folds[-1]
        tr = sum(s.n for s in f.train)
        va = sum(s.n for u in f.valid for s in u)
        return (f"{self.kind} split, {len(self.folds)} fold(s), {self.n_units} validation "
                f"unit(s), last fold {tr} train / {va} valid samples, purge {self.purge}"
                + (f", {sum(s.n for s in self.test)} sealed test samples" if self.test else ""))


def split(lengths, *, valid_fraction: float = 0.25, test_fraction: float = 0.0,
          purge: int = 0, scheme: str = "block", n_folds: int = 3, n_valid_blocks: int = 1,
          n_explicit: int = 0) -> Split:
    """Split raw observations given by their per-trajectory lengths (ints).

    Several trajectories (scheme="block"): the final round(test_fraction·B) trajectories are
    sealed test, the max(1, round(valid_fraction·B)) before them are validation units (one unit
    each), the others train (input order decides). One trajectory: chronological
    train | gap(purge) | valid [| gap | test]; n_valid_blocks > 1 cuts the validation range
    into that many units separated by purge gaps; scheme="rolling" gives n_folds rolling origins
    (fold j trains on [0, a_j) and validates on the j-th of n_folds equal blocks of the
    validation range). n_explicit > 0: the last n_explicit entries of `lengths` are explicit
    validation trajectories (validation=), each one unit; the others are all training."""
    lengths = tuple(int(n) for n in lengths)
    purge = int(purge)
    if not 0 < valid_fraction < 1 or not 0 <= test_fraction < 1 \
            or valid_fraction + test_fraction >= 1:
        raise ValueError("need 0 < valid_fraction, 0 <= test_fraction, and their sum < 1")
    if purge < 0:
        raise ValueError("purge must be non-negative")
    if scheme not in ("block", "rolling"):
        raise ValueError(f"scheme must be 'block' or 'rolling', got {scheme!r}")
    if n_explicit:
        n_tr = len(lengths) - n_explicit
        if n_tr < 1:
            raise ValueError("no training trajectories")
        fold = Fold(tuple(Segment(i, 0, lengths[i]) for i in range(n_tr)),
                    tuple((Segment(i, 0, lengths[i]),) for i in range(n_tr, len(lengths))))
        return Split("explicit", (fold,), 0, lengths, (), n_tr)
    b = len(lengths)
    if b >= 2 and scheme == "block":
        n_te = int(round(test_fraction * b))
        n_va = max(1, int(round(valid_fraction * b)))
        if b - n_te - n_va < 1:
            raise ValueError(f"{b} trajectories cannot provide train, validation and test")
        tr = tuple(Segment(i, 0, lengths[i]) for i in range(b - n_va - n_te))
        va = tuple((Segment(i, 0, lengths[i]),) for i in range(b - n_va - n_te, b - n_te))
        te = tuple(Segment(i, 0, lengths[i]) for i in range(b - n_te, b))
        return Split("trajectories", (Fold(tr, va),), 0, lengths, te)
    if b >= 2:
        raise NotImplementedError("rolling origins are defined for one trajectory; with several "
                                  "trajectories hold out complete trajectories (scheme='block')")
    n = lengths[0]
    n_te = int(math.floor(test_fraction * n))
    end = n - n_te - (purge if n_te else 0)          # validation ends before the sealed tail
    test = (Segment(0, n - n_te, n),) if n_te else ()
    n_va = int(math.floor(valid_fraction * n))
    if scheme == "rolling":
        if n_folds < 2:
            raise ValueError("rolling origins need n_folds >= 2")
        v = n_va // n_folds
        folds = []
        for j in range(n_folds):
            vs = end - (n_folds - j) * v
            ve = vs + v
            a = vs - purge
            folds.append(Fold((Segment(0, 0, max(a, 0)),), ((Segment(0, vs, ve),),),
                              (Segment(0, max(a, 0), vs),)))
        return Split("rolling", tuple(folds), purge, lengths, test)
    if n_valid_blocks < 1:
        raise ValueError("n_valid_blocks must be >= 1")
    vstart = end - n_va
    a = vstart - purge
    m = n_valid_blocks
    v = (n_va - (m - 1) * purge) // m
    units, gaps, s = [], [Segment(0, max(a, 0), vstart)], vstart
    for j in range(m):
        units.append((Segment(0, s, s + v),))
        if j < m - 1:
            gaps.append(Segment(0, s + v, s + v + purge))
        s += v + purge
    if n_te:
        gaps.append(Segment(0, end, n - n_te))
    return Split("block", (Fold((Segment(0, 0, max(a, 0)),), tuple(units), tuple(gaps)),),
                 purge, lengths, test)


def reach(differentiation, h_min: float | None = None) -> int:
    """Largest number of samples on either side that `differentiation` reads to produce one
    output row (the purge needs at least this). FiniteDifference: its stencil (interior or
    one-sided); SmoothedFiniteDifference: Savitzky–Golay window half-width plus the stencil (the
    savgol boundary fit reads a full window: window - 1); SavitzkyGolay: its window (in samples,
    or time / smallest step). Anything else: its `reach` attribute (int, or callable(h_min)),
    otherwise UNKNOWN_REACH with a warning."""
    if isinstance(differentiation, _diff.FiniteDifference):
        return _fd_reach(differentiation.order, differentiation.d, differentiation.boundary)
    if isinstance(differentiation, _diff.SmoothedFiniteDifference):
        fd = _fd_reach(differentiation.order, differentiation.d, differentiation.boundary)
        if differentiation.smoother is not None:
            r = getattr(differentiation, "reach", None)
            if r is None:
                warnings.warn("custom smoother without a declared reach: assuming "
                              f"{UNKNOWN_REACH} samples for the purge", UserWarning, stacklevel=2)
                return UNKNOWN_REACH + fd
            return int(r(h_min) if callable(r) else r) + fd
        return differentiation.window_length - 1 + fd
    if isinstance(differentiation, _diff.SavitzkyGolay):
        w = max(differentiation.left, differentiation.right)
        if differentiation.iwindow:
            return int(w)
        if h_min is None:
            raise ValueError("SavitzkyGolay reach in samples needs the smallest sample step")
        return int(math.ceil(w / h_min)) + 1
    r = getattr(differentiation, "reach", None)
    if r is None:
        warnings.warn(f"{type(differentiation).__name__} declares no reach: assuming "
                      f"{UNKNOWN_REACH} samples for the purge", UserWarning, stacklevel=2)
        return UNKNOWN_REACH
    return int(r(h_min) if callable(r) else r)


def _fd_reach(order, d, boundary):
    width = 2 * ((d + 1) // 2) - 1 + order
    half = (width - 1) // 2
    r = max(half, width - 1 - half)
    if boundary == "one_sided":
        r = max(r, d + order - 1)
    return r


# =========================================================================== data handling
@dataclass
class _Data:
    """Validated trajectories: states, sampling (float step or time array), controls."""
    xs: list
    times: list
    us: list | None
    names: object = None
    cnames: object = None
    time_unit: object = None

    def seg(self, s: Segment):
        x = self.xs[s.traj][s.start:s.stop]
        h = self.times[s.traj]
        tt = h if np.ndim(h) == 0 else h[s.start:s.stop]
        u = None if self.us is None else self.us[s.traj][s.start:s.stop]
        return x, tt, u

    def h_min(self) -> float:
        return float(min(h if np.ndim(h) == 0 else np.min(np.diff(h)) for h in self.times))

    @property
    def n_state(self):
        return self.xs[0].shape[1]


def _seg_times(tt, n):
    return tt * np.arange(n) if np.ndim(tt) == 0 else np.asarray(tt, dtype=np.float64)


def _fit_kwargs(data, segs):
    """(x, sampling kwargs, u) for SINDy.fit on a list of segments; one segment → an array."""
    parts = [data.seg(s) for s in segs]
    if len(parts) == 1:
        x, tt, u = parts[0]
        return x, ({"dt": tt} if np.ndim(tt) == 0 else {"t": tt}), u
    xs = [p[0] for p in parts]
    us = None if data.us is None else [p[2] for p in parts]
    if all(np.ndim(p[1]) == 0 for p in parts):
        return xs, {"dt": [p[1] for p in parts]}, us
    return xs, {"t": [_seg_times(p[1], p[0].shape[0]) for p in parts]}, us


# =========================================================================== candidate pool
def _params(v):
    return v.params() if hasattr(v, "params") else v


def _build(c, key):
    """Component object of a pool entry: entries hold params dicts (restored with the module's
    from_params) or, for components that cannot be serialized, the object itself."""
    v = c[key]
    if not isinstance(v, dict):
        return v
    return {"differentiation": _diff.from_params, "library": _lib.from_params,
            "optimizer": _opt.from_params}[key](v)


def _sparsity_param(opt):
    """(name, value) of the optimizer's sparsity knob, used by the tie-break."""
    if isinstance(opt, _opt.STLSQ):
        return opt.threshold
    if isinstance(opt, _opt.SR3):
        return opt.lam
    if isinstance(opt, _opt.Lasso):
        return opt.alpha
    return float("nan")


def _rows(data, segs, differentiation, library):
    """(Θ, Ẋ) of `segs` exactly as SINDy.fit forms them (within each segment)."""
    thetas, ys = [], []
    for s in segs:
        x, tt, u = data.seg(s)
        xd, xu = differentiation.apply(x, tt)
        keep = np.all(np.isfinite(xd), axis=1)
        z = xu if u is None else np.hstack([xu, u])
        thetas.append(library.transform(z)[keep])
        ys.append(xd[keep])
    return np.vstack(thetas), np.vstack(ys)


_LAGS_MSG = ("history length belongs to delay models, not to the state-space SINDy tuned by "
             "sindy.select.tune: use sindy.fit(x, t, lags=\"auto\") (or a list of lags) "
             "or sindy.select.tune_context(context, kind='history', lags=None, ...)")


def candidate_pool(data, train_segments, *, library, optimizer, differentiation,
                   n_thresholds: int = 10, thresholds=None, alphas=None, degrees=None,
                   differentiations=None, lags=None, budget: int | None = None,
                   libraries=None, raw: bool = False):
    """Candidate configurations built from the training segments only.

    Entry 0 is the base configuration (the given library/optimizer/differentiation: the
    default arm). Then, for every differentiation × library × alpha, a threshold grid:
    `thresholds` if given, else n_thresholds values log-spaced between
    max(5th percentile, 1e-4·max) and max of |ξ_LS|, the unregularized least-squares
    coefficient magnitudes of that (differentiation, library) on the training rows. STLSQ uses
    them as thresholds, SR3 (l0) as lam = threshold²/(2ν) (l1: lam = threshold/ν), Lasso uses
    the grid alpha_max·geomspace(1e-4, 1, n) with alpha_max = max|Θᵀẏ|/N.
    Axes: differentiations (default: the base, plus FiniteDifference(order=4) and
    SmoothedFiniteDifference windows 7 and 15 that fit the training block), degrees (Polynomial
    base only; default 1, 2, 3), alphas (STLSQ ridge; default the base alpha only). lags is
    refused (history length is a delay-model axis: tune_context(kind="history")). Budget:
    the pool is thinned deterministically (base kept, evenly spaced entries of the rest) to
    `budget` entries. libraries: explicit library candidates (replaces the degree axis).
    raw=True: `thresholds` are the optimizer's own sparsity values (SR3 lam), not thresholds.
    Returns (pool, info)."""
    base = {"differentiation": _params(differentiation), "library": _params(library),
            "optimizer": _params(optimizer), "sparsity": _sparsity_param(optimizer),
            "base": True}
    n_tr = min(s.n for s in train_segments)
    if differentiations is None:
        differentiations = [differentiation]
        for d in (_diff.FiniteDifference(order=4), _diff.SmoothedFiniteDifference(window_length=7),
                  _diff.SmoothedFiniteDifference(window_length=15)):
            if _params(d) != _params(differentiation) and \
                    getattr(d, "window_length", 0) <= max(n_tr // 4, 0):
                differentiations.append(d)
    if degrees is None:
        degrees = (1, 2, 3) if isinstance(library, _lib.Polynomial) else None
    libs = list(libraries) if libraries is not None else [library] if not degrees else \
        [library.replace(degree=int(g)) if hasattr(library, "replace") else
         _lib.Polynomial(int(g), library.include_bias, library.interaction_only,
                         library.include_interaction) for g in degrees]
    if lags is not None:
        raise ValueError(_LAGS_MSG)
    if alphas is None:
        alphas = (getattr(optimizer, "alpha", None),)
    pool, seen = [base], {repr(_key(base))}
    for dif in differentiations:
        for lib in libs:
            grid = thresholds
            if grid is not None and len(grid) == 0:          # optimizer axis fixed
                grid = [None]
            elif grid is None:
                theta, y = _rows(data, train_segments, dif, lib)
                grid = _grid(theta, y, optimizer, n_thresholds)
            for a in alphas:
                for thr in grid:
                    opt = _with_sparsity(optimizer, None if thr is None else float(thr), a, raw)
                    c = {"differentiation": _params(dif), "library": _params(lib),
                         "optimizer": _params(opt), "sparsity": _sparsity_param(opt)}
                    k = repr(_key(c))
                    if k not in seen:
                        seen.add(k)
                        pool.append(c)
    info = {"n_generated": len(pool), "truncated": 0}
    if budget is not None and len(pool) > budget:
        if budget < 1:
            raise ValueError("budget must allow at least one candidate")
        rest = pool[1:]
        idx = np.unique(np.round(np.linspace(0, len(rest) - 1, budget - 1)).astype(int)) \
            if budget > 1 else np.array([], dtype=int)
        pool = [pool[0]] + [rest[i] for i in idx]
        info["truncated"] = info["n_generated"] - len(pool)
    return pool, info


def _key(c):
    return (_params(c["differentiation"]), _params(c["library"]), _params(c["optimizer"]))


def _grid(theta, y, optimizer, n):
    if isinstance(optimizer, _opt.Lasso):
        amax = float(np.max(np.abs(theta.T @ y))) / max(theta.shape[0], 1)
        return list(amax * np.geomspace(1e-4, 1.0, n)) if amax > 0 else [optimizer.alpha]
    xi = np.linalg.lstsq(theta, y, rcond=None)[0]
    mags = np.abs(xi[np.abs(xi) > 0])
    if mags.size == 0:
        return [_sparsity_param(optimizer)]
    hi = float(np.max(mags))
    lo = max(float(np.percentile(mags, 5)), 1e-4 * hi)
    return list(np.geomspace(lo, hi, n)) if hi > lo else [hi]


def _with_sparsity(opt, thr, alpha, raw=False):
    if thr is None:
        return opt if alpha is None or not isinstance(opt, _opt.STLSQ) else \
            opt.replace(alpha=float(alpha))
    if isinstance(opt, _opt.STLSQ):
        return opt.replace(threshold=thr, **({} if alpha is None else {"alpha": float(alpha)}))
    if isinstance(opt, _opt.SR3) and raw:
        return opt.replace(lam=thr)
    if isinstance(opt, _opt.SR3):
        lam = thr ** 2 / (2 * opt.nu) if opt.regularizer.lower().endswith("l0") else thr / opt.nu
        return opt.replace(lam=lam)
    if isinstance(opt, _opt.Lasso):
        return opt.replace(alpha=thr)
    raise NotImplementedError(f"no sparsity axis for {type(opt).__name__}; pass pool= "
                              "explicitly (STLSQ, SR3 and Lasso are supported)")


@dataclass(frozen=True)
class Options:
    """Rarely changed tuning settings for sindy.fit(..., tuning=Options(...)); the defaults are
    those of sindy.select.tune. refit: True (training + validation segments), "all" (all of x)
    or False (the training fit). criterion: "derivative", "one_step", "rollout" (simulation
    error), "stability", "aic", "bic"; None follows the objective (simulation error for both).
    horizons: validation simulation horizons in steps; None follows the objective (discovery
    10/25/50, forecasting 100/250/500)."""
    max_fits: int = DEFAULT_BUDGET
    validation_fraction: float = 0.25
    split: str = "block"
    n_folds: int = 3
    n_validation_blocks: int = 1
    criterion: str | None = None
    rule: str = "auto"
    tolerance: float = TOLERANCE
    horizons: tuple | None = None
    n_origins: int = 20
    n_bootstrap: int = 8
    n_thresholds: int = 10
    seed: int = 0
    refit: object = True

    def as_kwargs(self) -> dict:
        """The non-default settings as sindy.select.tune keyword arguments."""
        names = {"max_fits": "budget", "validation_fraction": "valid_fraction",
                 "split": "scheme", "n_validation_blocks": "n_valid_blocks"}
        default = Options()
        return {names.get(k, k): getattr(self, k) for k in self.__dataclass_fields__
                if getattr(self, k) != getattr(default, k)}


# =========================================================================== report
@dataclass
class SelectionReport:
    """Result of a validation-based selection (model.selection). `table` has one row per pool
    entry with every criterion (NaN where unavailable, `failed` message where the fit failed).
    `coefficients[i][f]` are candidate i's training coefficients in fold f (not serialized)."""
    objective: str | None
    criterion: str | None
    rule: str | None
    pool: list
    table: list
    chosen: int | None
    selection: dict
    split: dict
    n_fits: int
    wall_time: float
    failures: list
    warnings: list
    settings: dict
    refit: dict | None = None
    fallback: bool = False
    coefficients: list = field(default_factory=list, repr=False)
    checks: list = field(default_factory=list)     # M8c diagnostics (U1, U3); not warnings

    @property
    def chosen_config(self) -> dict | None:
        return None if self.chosen is None else _config_dict(self.pool[self.chosen])

    def as_dict(self) -> dict:
        return _jsonable({
            "schema": REPORT_SCHEMA, "objective": self.objective, "criterion": self.criterion,
            "rule": self.rule,
            "pool": [_config_dict(c) for c in self.pool], "table": self.table,
            "chosen": self.chosen, "chosen_config": self.chosen_config,
            "selection": self.selection, "split": self.split, "n_fits": self.n_fits,
            "wall_time": self.wall_time, "failures": self.failures, "warnings": self.warnings,
            "settings": self.settings, "refit": self.refit, "fallback": self.fallback})
        # `checks` stays out of as_dict(): the frozen M7 adapters serialize as_dict() (review
        # M8d M-1); read report.checks or summary() instead

    def summary_lines(self) -> list:
        sel = self.selection
        hz = (self.settings or {}).get("horizons_used") or (self.settings or {}).get("horizons")
        label = CRITERION_LABELS.get(self.criterion, self.criterion)
        if self.criterion == "rollout" and hz:
            label += " over " + "/".join(str(h) for h in hz) + " steps"
        lines = [f"selection: objective={self.objective}, criterion={label} "
                 f"(\"{self.criterion}\"), rule={self.rule}"
                 + (f" (SE {sel['se']:.3g})" if sel.get("se") is not None
                    else f" (tolerance {sel.get('tolerance')})" if self.rule == "tolerance"
                    else "")]
        c = self.chosen_config
        if c is not None:
            lines.append(f"  chosen #{self.chosen}: {_short(c)}")
            row = self.table[self.chosen] if self.table else {}
            scores = ", ".join(f"{k}={row[k]:.3g}" for k in ("derivative", "one_step", "rollout",
                                                             "stability")
                               if isinstance(row.get(k), float) and np.isfinite(row[k]))
            if scores:
                lines.append(f"  validation: {scores}")
        lines.append(f"  pool {len(self.pool)} candidates, {self.n_fits} fits, "
                     f"{self.wall_time:.3g} s; {self.split.get('describe', '')}")
        lines += self.candidate_lines()
        if self.refit:
            lines.append(f"  refit on {self.refit['data']}")
        for w in self.warnings:
            lines.append(f"  warning: {w}")
        for c in self.checks:
            lines.append(f"  check: {c}")
        return lines

    def candidate_lines(self, n: int = 8) -> list:
        """A readable table of the chosen candidate and the n best by the criterion: one
        configuration column per tuned setting (differentiation, degree, threshold / alpha /
        lam, lags) plus the selected terms and the validation score (display only)."""
        col = CRITERIA.get(self.criterion, (None,))[0]
        if not self.table or col is None or self.chosen is None:
            return []
        rows = {r.get("index", i): r for i, r in enumerate(self.table)}

        def loss(i):
            v = _f(rows.get(i, {}).get(col))
            ok = np.isfinite(v) and rows.get(i, {}).get("failed") is None
            return (0, 1.0 - v if col == "stability" else v) if ok else (1, 0.0)
        order = sorted(range(len(self.pool)), key=lambda i: (loss(i), i))[:n]
        if self.chosen not in order:
            order = order[:-1] + [self.chosen] if order else [self.chosen]
        every = [_config_columns(c) for c in self.pool]
        cfgs = [every[i] for i in order]
        # one column per setting that varies over the pool (the tuned settings)
        keys = [k for k in ("differentiation", "degree", "threshold", "alpha", "lam", "lags")
                if len({c.get(k, "-") for c in every}) > 1]
        head = ["#"] + keys + ["terms", col]
        body = []
        for i, c in zip(order, cfgs):
            r = rows.get(i, {})
            v = _f(r.get(col))
            score = "failed" if r.get("failed") else (f"{v:.4g}" if np.isfinite(v) else "-")
            nt = r.get("n_terms")
            body.append([("*" if i == self.chosen else " ") + str(i)]
                        + [c.get(k, "-") for k in keys] + ["-" if nt is None else str(nt), score])
        w = [max(len(x[j]) for x in [head] + body) for j in range(len(head))]
        shown = f"best {min(n, len(self.pool))} of {len(self.pool)}" \
            if len(self.pool) > n else f"all {len(self.pool)}"
        out = [f"  candidates ({shown} by validation {CRITERION_LABELS.get(col, col)}; "
               "* = chosen):"]
        out += ["    " + "  ".join(x.ljust(wj) for x, wj in zip(row, w)).rstrip()
                for row in [head] + body]
        return out


def _config_dict(c):
    out = {k: _params(v) for k, v in c.items()}
    for k in ("differentiation", "library", "optimizer"):
        if c.get(k) is not None and not isinstance(c[k], dict) and not hasattr(c[k], "params"):
            out[k] = {"type": type(c[k]).__name__}
    return out


def _config_columns(c) -> dict:
    """Display strings of one candidate's settings (summary tables)."""
    c = _config_dict(c)
    out = {}
    d = c.get("differentiation")
    if isinstance(d, dict) and d:
        out["differentiation"] = d.get("type", "?") + (
            f"(w={d['window_length']})" if "window_length" in d else "") + (
            f"[o={d['order']}]" if "order" in d else "")
    lib, o = c.get("library") or {}, c.get("optimizer") or {}
    if isinstance(lib, dict) and "degree" in lib:
        out["degree"] = str(lib["degree"])
    for k in ("threshold", "alpha", "lam"):
        if isinstance(o, dict) and isinstance(o.get(k), (int, float)):
            out[k] = f"{o[k]:.4g}"
    if c.get("lags"):
        out["lags"] = str(c["lags"]) + (f" (step {c['lag_step']})" if c.get("lag_step") else "")
    return out


def _short(c):
    d, lib, o = c.get("differentiation") or {}, c["library"], c["optimizer"]
    dd = d.get("type", "?") + ("" if "window_length" not in d else f"(w={d['window_length']})") \
        + ("" if "order" not in d else f"[o={d['order']}]") if d else \
        (f"{c.get('kind', 'map')}(L={c['lags']}" + (f", step {c['lag_step']})" if
                                                    c.get("lag_step") else ")")
         if c.get("lags") else c.get("kind", "map"))
    ll = lib.get("type", "?") + (f"({lib['degree']})" if "degree" in lib else "")
    knob = {k: o[k] for k in ("threshold", "alpha", "lam") if k in o}
    return f"{dd}, {ll}, {o.get('type', '?')}({', '.join(f'{k}={v:.4g}' for k, v in knob.items())})"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if np.isfinite(f) else None
    if o is None or isinstance(o, (int, str)):
        return o
    return repr(o)


# =========================================================================== criteria
def _rk4_paths(f, x0, times, u):
    """Vectorized RK4 along each member's own sample grid. x0 (M, D); times (M, H+1);
    u (M, H+1, n_u) or None (linear interpolation at the half step). Members that become
    non-finite or exceed `bound` stay NaN (caller marks failure)."""
    m, hp1 = times.shape
    out = np.full((m, hp1, x0.shape[1]), np.nan)
    out[:, 0] = x0
    x = x0.copy()
    with np.errstate(all="ignore"):
        for k in range(hp1 - 1):
            h = (times[:, k + 1] - times[:, k])[:, None]
            ua = ub = um = None
            if u is not None:
                ua, ub = u[:, k], u[:, k + 1]
                um = 0.5 * (ua + ub)
            k1 = f(x, ua)
            k2 = f(x + 0.5 * h * k1, um)
            k3 = f(x + 0.5 * h * k2, um)
            k4 = f(x + h * k3, ub)
            x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            out[:, k + 1] = x
    return out


def _rhs(model):
    """Vectorized right-hand side on the active terms only (the model's own PR-14 evaluator)."""
    cols, c = model._active(model.coefficients())
    if cols.size == 0:
        return lambda x, u: np.zeros_like(x)
    feats = model._features(cols)

    def f(x, u):
        z = x if u is None else np.hstack([x, u])
        with np.errstate(all="ignore"):
            return feats(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)) @ c
    return f


def _bad_rows(paths, bound):
    """(M, H+1) mask: True from the first non-finite or out-of-bound state on."""
    fin = np.isfinite(paths)
    bad = ~np.all(fin, axis=2) | (np.max(np.abs(np.where(fin, paths, 0.0)), axis=2) > bound)
    return np.maximum.accumulate(bad, axis=1)


def _origins(n, hmax, n_origins):
    last = n - 1 - hmax
    if last < 0:
        return np.array([], dtype=int)
    return np.unique(np.round(np.linspace(0, last, min(n_origins, last + 1))).astype(int))


def _unit_scores(model, data, unit, refs, scales, horizons, n_origins, bound, ic_stride):
    """Validation criteria of one fitted candidate on one validation unit. refs: the fixed
    reference (x_dot, x_used) of every segment of the unit, computed from that segment alone."""
    s_x, s_d = scales
    f = _rhs(model)
    res = []
    one_num, one_den = 0.0, 0
    roll = np.zeros(len(horizons))
    n_members, n_fail = 0, 0
    for s, (xd, xu) in zip(unit, refs):
        x, tt, u = data.seg(s)
        tg = _seg_times(tt, x.shape[0])
        # derivative error against the fixed reference differentiation of this segment alone
        keep = np.all(np.isfinite(xd), axis=1)
        z = xu if u is None else np.hstack([xu, u])
        with np.errstate(all="ignore"):
            pred = model.library.transform(z) @ model.coefficients()
        r = (pred - xd)[keep] / s_d
        res.append(r)
        # one-step: one RK4 step from every sample to the next
        p1 = _rk4_paths(f, x[:-1], np.stack([tg[:-1], tg[1:]], axis=1),
                        None if u is None else np.stack([u[:-1], u[1:]], axis=1))[:, 1]
        with np.errstate(all="ignore"):
            e1 = ((p1 - x[1:]) / s_x) ** 2
        e1 = np.where(np.isfinite(e1), np.minimum(e1, MAX_ERROR ** 2), MAX_ERROR ** 2)
        one_num += float(np.sum(np.mean(e1, axis=1)))
        one_den += e1.shape[0]
        # rollouts at the prespecified horizons
        hmax = max(horizons)
        org = _origins(x.shape[0], hmax, n_origins)
        if org.size:
            idx = org[:, None] + np.arange(hmax + 1)[None, :]
            paths = _rk4_paths(f, x[org], tg[idx], None if u is None else u[idx])
            bad = _bad_rows(paths, bound)
            with np.errstate(all="ignore"):
                se = np.mean(((paths - x[idx]) / s_x) ** 2, axis=2)      # (M, H+1)
            se = np.where(bad, MAX_ERROR ** 2, se)
            csum = np.cumsum(se[:, 1:], axis=1)
            for j, hz in enumerate(horizons):
                e = np.sqrt(csum[:, hz - 1] / hz)
                e = np.where(bad[:, hz], MAX_ERROR, np.minimum(e, MAX_ERROR))
                roll[j] += float(np.sum(e))
            n_members += org.size
            n_fail += int(np.sum(bad[:, -1]))
    r_all = np.vstack(res)
    deriv = float(np.mean(np.where(np.isfinite(r_all), r_all ** 2, MAX_ERROR ** 2)))
    by_h = (roll / n_members).tolist() if n_members else [float("nan")] * len(horizons)
    out = {"derivative": deriv, "one_step": one_num / one_den if one_den else float("nan"),
           "rollout": float(np.mean(by_h)), "rollout_by_horizon": by_h,
           "rollout_members": n_members, "rollout_failures": n_fail}
    ic_res = [r[::ic_stride] for r in res]
    return out, ic_res


def _information(ic_res, coef, n_state):
    """AIC, BIC, AICc on thinned validation derivative residuals (Gaussian i.i.d. per output),
    or NaN with applicable=False when the thinned residuals are autocorrelated."""
    r = np.vstack(ic_res)
    n = r.shape[0]
    if n < 8 or not np.all(np.isfinite(r)):
        return {"aic": float("nan"), "bic": float("nan"), "aicc": float("nan"),
                "ic_applicable": False, "ic_rho1": float("nan")}
    rho = []
    for q in ic_res:
        if q.shape[0] >= 3:
            a, b = q[:-1], q[1:]
            den = np.sqrt(np.sum(a * a, axis=0) * np.sum(b * b, axis=0))
            rho.append(np.where(den > 0, np.sum(a * b, axis=0) / np.where(den > 0, den, 1), 0))
    rho1 = float(np.max(np.abs(np.mean(rho, axis=0)))) if rho else float("nan")
    ok = bool(np.isfinite(rho1) and rho1 <= IC_RHO_MAX)
    k = np.sum(coef != 0, axis=0)
    rss = np.maximum(np.sum(r * r, axis=0), 1e-300)
    ll = n * np.log(rss / n)
    aic = float(np.sum(ll + 2 * k))
    bic = float(np.sum(ll + k * np.log(n)))
    aicc = float(np.sum(ll + 2 * k + np.where(n - k - 1 > 0, 2 * k * (k + 1) /
                                              np.maximum(n - k - 1, 1), np.inf)))
    if not ok:
        aic = bic = aicc = float("nan")
    return {"aic": aic, "bic": bic, "aicc": aicc, "ic_applicable": ok, "ic_rho1": rho1}


def _stability(model, rows_of, n_boot, n_blocks, seed):
    """Fraction of block-bootstrap refits (training rows only) reproducing the support, and
    their mean Jaccard similarity with it. rows_of() gives the training (Θ, Ẋ)."""
    if n_boot <= 0:
        return float("nan"), float("nan"), 0
    theta, y = rows_of()
    rows = theta.shape[0]
    nb = max(2, min(n_blocks, rows // 5))
    edges = np.linspace(0, rows, nb + 1).astype(int)
    rng = np.random.default_rng(seed)
    ref = model.support()
    same, jac = 0, []
    for _ in range(n_boot):
        pick = rng.integers(0, nb, nb)
        idx = np.concatenate([np.arange(edges[i], edges[i + 1]) for i in pick])
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sup = model.optimizer.fit(theta[idx], y[idx]).support
        except Exception:                                             # noqa: BLE001
            jac.append(0.0)
            continue
        same += bool(np.array_equal(sup, ref))
        u = np.sum(sup | ref)
        jac.append(float(np.sum(sup & ref) / u) if u else 1.0)
    return same / n_boot, float(np.mean(jac)), n_boot


def _scales(data, segs, ref):
    """Training-scale denominators: per-output std of the training states and of the
    reference derivative on the training segments, each floored at 1e-6·max + 1e-12."""
    xs = np.vstack([data.seg(s)[0] for s in segs])
    ds = []
    for s in segs:
        x, tt, _ = data.seg(s)
        xd = ref.apply(x, tt)[0]
        ds.append(xd[np.all(np.isfinite(xd), axis=1)])
    ds = np.vstack(ds)
    sx, sd = np.std(xs, axis=0), np.std(ds, axis=0)
    sx = np.maximum(sx, 1e-6 * np.max(sx) + 1e-12)
    sd = np.maximum(sd, 1e-6 * np.max(sd) + 1e-12)
    return sx, sd, float(np.max(np.abs(xs)))


def evaluate(pool, data, sp: Split, *, reference=None, horizons=DEFAULT_HORIZONS,
             n_origins: int = 20, n_bootstrap: int = 8, n_blocks: int = 10, seed: int = 0,
             fit_options=None):
    """Fit every pool entry on each fold's training segments and score it on that fold's
    validation units. Returns (table, coefficients, failures, n_fits)."""
    from .model import SINDy
    fit_options = fit_options or {}
    ref = reference
    horizons = tuple(int(h) for h in horizons)
    table, coefs, failures, n_fits = [], [], [], 0
    fold_scales = [_scales(data, f.train, ref) for f in sp.folds]
    ic_stride = 2 * reach(ref, data.h_min()) + 1
    refs = [[[ref.apply(*data.seg(s)[:2]) for s in unit] for unit in f.valid] for f in sp.folds]
    row_cache = {}

    def rows_of(c, fi):
        k = (repr(_params(c["differentiation"])), repr(_params(c["library"])), fi)
        if k not in row_cache:
            row_cache[k] = _rows(data, sp.folds[fi].train, _build(c, "differentiation"),
                                 _build(c, "library"))
        return row_cache[k]
    for i, c in enumerate(pool):
        row = {"index": i}
        unit_rows, ic_res, cf = [], [], []
        last = None
        try:
            for fi, (f, (sx, sd, xmax)) in enumerate(zip(sp.folds, fold_scales)):
                m = SINDy(_build(c, "library"), _build(c, "optimizer"),
                          _build(c, "differentiation"))
                x, samp, u = _fit_kwargs(data, f.train)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    m.fit(x, u=u, **samp, **fit_options)
                n_fits += 1
                cf.append(m.coefficients())
                bound = 1e3 * max(xmax, 1e-12)
                for unit, rf in zip(f.valid, refs[fi]):
                    sc, ic = _unit_scores(m, data, unit, rf, (sx, sd), horizons, n_origins,
                                          bound, ic_stride)
                    unit_rows.append(sc)
                    ic_res += ic
                last = (m, fi)
        except Exception as exc:                                      # noqa: BLE001
            failures.append({"index": i, "error": f"{type(exc).__name__}: {exc}"})
            row.update({"failed": f"{type(exc).__name__}: {exc}", "n_terms": None,
                        "sparsity": c.get("sparsity")})
            for k in ("derivative", "one_step", "rollout"):
                row[k], row[k + "_units"] = float("inf"), []
            row.update({"stability": float("nan"), "jaccard": float("nan"), "aic": float("nan"),
                        "bic": float("nan"), "aicc": float("nan"), "ic_applicable": False})
            table.append(row)
            coefs.append(cf)
            continue
        m, fi = last
        row["n_terms"] = int(np.sum(m.coefficients() != 0))
        row["solver_state"] = m.status.solver.state
        row["sparsity"] = c.get("sparsity")
        for k in ("derivative", "one_step", "rollout"):
            vals = [u[k] for u in unit_rows]
            row[k + "_units"] = vals
            row[k] = float(np.mean(vals))
        row["rollout_by_horizon"] = np.mean([u["rollout_by_horizon"] for u in unit_rows],
                                            axis=0).tolist()
        row["rollout_failures"] = int(sum(u["rollout_failures"] for u in unit_rows))
        row["rollout_members"] = int(sum(u["rollout_members"] for u in unit_rows))
        st, jc, nb = _stability(m, lambda: rows_of(c, fi), n_bootstrap, n_blocks, seed)
        n_fits += nb
        row["stability"], row["jaccard"] = st, jc
        row.update(_information(ic_res, m.coefficients(), data.n_state))
        table.append(row)
        coefs.append(cf)
    _pareto(table)
    return table, coefs, failures, n_fits


def _pareto(table):
    """Mark the sparsity–accuracy frontier: candidates not dominated in (n_terms, derivative)."""
    pts = [(r["n_terms"], r["derivative"]) if r.get("n_terms") is not None else None
           for r in table]
    for i, p in enumerate(pts):
        if p is None or not np.isfinite(p[1]):
            table[i]["pareto"] = False
            continue
        table[i]["pareto"] = not any(q is not None and q[0] <= p[0] and q[1] <= p[1]
                                     and (q[0] < p[0] or q[1] < p[1]) for q in pts)


# =========================================================================== selection rule
def select(results, criterion: str, rule: str = "auto", tolerance: float = TOLERANCE):
    """Choose a pool entry from scored results (a SelectionReport or its `table`).

    loss L_i = the criterion column (stability: 1 - stability). best = argmin L (failed / NaN
    entries excluded). rule "1se": eligible L_i <= L_best + SE_best, SE_best =
    std(unit losses of best, ddof=1)/sqrt(n_units) (needs >= 2 validation units); "tolerance":
    L_i <= L_best + tolerance·|L_best| (both with a floor ABS_TOL = 1e-8 on the margin: losses
    that close are numerically tied, e.g. clean data); "min": L_i <= L_best; "auto": "1se" when the best entry
    has >= 2 validation units, else "tolerance" (AIC/BIC: "min"). Among eligible entries:
    fewest active terms, then largest sparsity parameter, then pool order.
    Returns (index, info)."""
    table = results.table if isinstance(results, SelectionReport) else results
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {sorted(CRITERIA)}, got {criterion!r}")
    col, sense = CRITERIA[criterion]
    loss = np.array([_f(r.get(col)) for r in table], dtype=np.float64)
    if sense == "max":
        loss = 1.0 - loss
    units = [r.get(col + "_units") or [] for r in table]
    if sense == "max":
        units = [[1.0 - v for v in u] for u in units]
    ok = np.isfinite(loss) & np.array([r.get("failed") is None for r in table])
    if not ok.any():
        return None, {"criterion": criterion, "rule": rule, "reason": "no candidate has a "
                      f"finite {criterion} score (not applicable or all failed)"}
    best = int(np.flatnonzero(ok)[np.argmin(loss[ok])])
    n_units = len(units[best])
    if rule == "auto":
        rule = "min" if criterion in ("aic", "bic") else ("1se" if n_units >= 2 else "tolerance")
    se = None
    if rule == "1se":
        if n_units < 2:
            raise ValueError("the one-standard-error rule needs >= 2 independent validation "
                             "units; use rule='tolerance'")
        se = float(np.std(units[best], ddof=1) / np.sqrt(n_units))
        bound = loss[best] + max(se, ABS_TOL)
    elif rule == "tolerance":
        bound = loss[best] + max(tolerance * abs(loss[best]), ABS_TOL)
    elif rule == "min":
        bound = loss[best]
    else:
        raise ValueError(f"rule must be 'auto', '1se', 'tolerance' or 'min', got {rule!r}")
    elig = np.flatnonzero(ok & (loss <= bound))

    def key(i):
        sp = _f(table[i].get("sparsity"))
        return (table[i]["n_terms"], -sp if np.isfinite(sp) else 0.0, i)
    chosen = int(min(elig, key=key))
    return chosen, {"criterion": criterion, "rule": rule, "best_index": best,
                    "best_score": float(loss[best]), "bound": float(bound), "se": se,
                    "tolerance": tolerance if rule == "tolerance" else None,
                    "n_eligible": int(elig.size), "n_units": n_units,
                    "chosen_score": float(loss[chosen])}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


# =========================================================================== orchestration
def _data(x, dt, t, u, feature_names=None, control_names=None, time_unit=None):
    from .model import _controls, _per_trajectory, _times, _trajectories
    xs, multi = _trajectories(x, "x")
    if any(xi.shape[1] != xs[0].shape[1] for xi in xs):
        raise ValueError("all trajectories must have the same number of state variables")
    times = _times(xs, dt, t, multi)
    us, _ = _controls(_per_trajectory(u, len(xs), multi, "u"), xs, multi)
    return _Data(xs, times, us, feature_names, control_names, time_unit), multi


def _validation_data(validation, dt, t, has_u):
    """Explicit validation data: an array / list of arrays (sampled with the training dt), or
    a dict {"x": ..., "dt" | "t": ..., "u": ...}."""
    if isinstance(validation, dict):
        v = dict(validation)
        if "x" not in v:
            raise ValueError("validation dict needs 'x' (and 'dt' or 't', optionally 'u')")
        vdt, vt = v.get("dt"), v.get("t")
        if vdt is None and vt is None:
            vdt = dt if dt is not None and np.ndim(dt) == 0 else None
            if vdt is None:
                raise ValueError("pass the validation sampling: validation={'x': ..., 't': ...}")
        d, _ = _data(v["x"], vdt, vt, v.get("u"))
    else:
        if dt is None or np.ndim(dt) != 0:
            raise ValueError("validation given as arrays uses the training dt, which must be a "
                             "scalar; pass validation={'x': ..., 't': ...} otherwise")
        if has_u:
            raise ValueError("the model has controls: pass validation={'x': ..., 'u': ...}")
        d, _ = _data(validation, dt, None, None)
    if has_u != (d.us is not None):
        raise ValueError("validation data must have controls exactly when the training data do")
    return d


def tune(x, dt=None, t=None, *, objective: str = "discovery", validation=None,
         budget: int | None = None, horizons=None, refit=True, library=None,
         optimizer=None, differentiation=None, u=None, feature_names=None, control_names=None,
         time_unit=None, valid_fraction: float = 0.25, test_fraction: float = 0.0,
         scheme: str = "block", n_folds: int = 3, n_valid_blocks: int = 1, pool=None,
         criterion: str | None = None, rule: str = "auto", tolerance: float = TOLERANCE,
         reference=None, n_thresholds: int = 10, thresholds=None, alphas=None, degrees=None,
         differentiations=None, lags=None, n_origins: int = 20, n_bootstrap: int = 8,
         seed: int = 0, libraries=None, raw: bool = False, **unsupported):
    """Validation-based selection and refit; returns a fitted SINDy with `.selection`.
    See the module docstring and docs/guide/selection.md for every step and default."""
    from .model import SINDy
    if unsupported.get("mode", None) == "shared" and unsupported.get("weights", "samples") \
            == "samples":
        unsupported.pop("mode")
        unsupported.pop("weights", None)
    if unsupported:
        bad = sorted(unsupported)
        if "grid" in unsupported:
            raise NotImplementedError("tune=True is not implemented for PDE fields (grid=); "
                                      "select PDE settings explicitly (FEATURE_MATRIX PR-15)")
        raise NotImplementedError(f"tune=True does not support {bad} (supported: u, "
                                  "feature_names, control_names, time_unit and the selection "
                                  "options of sindy.select.tune)")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be 'discovery' or 'forecasting', got {objective!r}")
    if lags is not None:
        raise ValueError(_LAGS_MSG)
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, np.integer))
                               or budget < 1):
        raise ValueError("budget must be a positive integer (number of candidate fits)")
    t0 = time.perf_counter()
    library = _lib.Polynomial(2) if library is None else library
    optimizer = _opt.STLSQ() if optimizer is None else optimizer
    differentiation = _diff.FiniteDifference() if differentiation is None else differentiation
    if hasattr(library, "transform_field") or hasattr(library, "weak_rows"):
        raise NotImplementedError("tune=True is not implemented for PDE / weak libraries")
    criterion = criterion or OBJECTIVES[objective]
    data, _ = _data(x, dt, t, u, feature_names, control_names, time_unit)
    n_train_traj = len(data.xs)
    if validation is not None:
        # review M6-R8: the internal-split options do not apply to explicit validation data
        ignored = [f"{k}={val!r}" for k, val, default in (
            ("valid_fraction", valid_fraction, 0.25), ("test_fraction", test_fraction, 0.0),
            ("scheme", scheme, "block"), ("n_folds", n_folds, 3),
            ("n_valid_blocks", n_valid_blocks, 1)) if val != default]   # + re-review N-3
        if ignored:
            raise ValueError(f"validation= was given, so {', '.join(ignored)} would be ignored: "
                             "with explicit validation data all of x trains and every "
                             "validation trajectory is one unit (nothing is sealed or cut into "
                             "blocks); drop these options, or omit validation= to use the "
                             "internal split")
        v = _validation_data(validation, dt, t, data.us is not None)
        if v.n_state != data.n_state:
            raise ValueError("validation data have a different number of state variables")
        data = _Data(data.xs + v.xs, data.times + v.times,
                     None if data.us is None else data.us + v.us,
                     feature_names, control_names, time_unit)
    reference = DEFAULT_REFERENCE if reference is None else reference
    warn, checks = [], []
    hz = tuple(OBJECTIVE_HORIZONS[objective] if horizons is None else
               (int(h) for h in horizons))
    if not hz or min(hz) < 1:
        raise ValueError("horizons must be positive step counts")
    # purge from the pool's differentiation/lag axes (known before any data-scaled threshold)
    if differentiations is None and pool is None:
        probe = [differentiation, _diff.FiniteDifference(order=4),
                 _diff.SmoothedFiniteDifference(window_length=7),
                 _diff.SmoothedFiniteDifference(window_length=15)]
    else:
        probe = list(differentiations or []) + [differentiation] + \
            ([_build(c, "differentiation") for c in pool] if pool is not None else [])
    h_min = data.h_min()
    purge = max([reach(d, h_min) for d in probe] + [reach(reference, h_min)]) + 1 \
        + (max(lags) - 1 if lags else 0)
    n_explicit = len(data.xs) - n_train_traj
    sp = split([xi.shape[0] for xi in data.xs], valid_fraction=valid_fraction,
               test_fraction=test_fraction, purge=purge, scheme=scheme, n_folds=n_folds,
               n_valid_blocks=n_valid_blocks, n_explicit=n_explicit)
    settings = {"objective": objective, "criterion": criterion, "rule": rule,
                "tolerance": tolerance, "horizons": list(hz), "reference": _params(reference),
                "valid_fraction": valid_fraction, "test_fraction": test_fraction,
                "scheme": scheme, "n_folds": n_folds, "n_valid_blocks": n_valid_blocks,
                "n_origins": n_origins, "n_bootstrap": n_bootstrap, "seed": seed,
                "budget": budget if budget is not None else DEFAULT_BUDGET,
                "refit": refit, "max_error": MAX_ERROR}
    if n_explicit:                  # explicit validation: the internal-split options are unused
        settings.update(dict.fromkeys(("valid_fraction", "test_fraction", "scheme", "n_folds",
                                       "n_valid_blocks")))
    budget = DEFAULT_BUDGET if budget is None else int(budget)
    # fallback: too little data for a reliable split → the frozen defaults, flagged
    p_base = len(library.terms(data.n_state + (0 if data.us is None else data.us[0].shape[1])))
    min_tr = max(MIN_TRAIN, 2 * p_base)
    min_va = max(MIN_VALID, 2 * reach(reference, h_min) + 3)
    short = [f for f in sp.folds if sum(s.n for s in f.train) < min_tr
             or any(sum(s.n for s in un) < min_va for un in f.valid)]
    vlen = min(sum(s.n for s in un) for f in sp.folds for un in f.valid)
    if not short and horizons is None and objective == "forecasting":
        # E1 defaults: keep the long horizons that still leave n_origins rollout origins per
        # validation unit; if none do, use the short defaults (so selection never rests on a
        # single rollout per candidate). Reported as a check.
        fit = tuple(h for h in hz if h <= vlen - 1 - n_origins)
        if fit != hz:
            new_hz = fit or DEFAULT_HORIZONS
            checks.append(f"horizons {[h for h in hz if h not in fit]} need more validation "
                          f"data ({vlen} samples, {n_origins} rollout origins); using "
                          f"{list(new_hz)}")
            hz = new_hz
            settings["horizons_used"] = list(hz)
    if not short and max(hz) > vlen - 1:
        kept = tuple(h for h in hz if h <= vlen - 1)
        # default horizons that do not fit are reported as a check, explicit ones as a warning
        (warn if horizons is not None else checks).append(
            f"horizons {[h for h in hz if h > vlen - 1]} exceed the validation length "
            f"({vlen} samples) and were dropped" + ("" if kept else
                                                    f"; using horizon {vlen - 1}"))
        hz = kept or (vlen - 1,)
        settings["horizons_used"] = list(hz)
    folds_used = len(sp.folds)
    base_entry = {"differentiation": _params(differentiation), "library": _params(library),
                  "optimizer": _params(optimizer), "sparsity": _sparsity_param(optimizer),
                  "base": True}
    if short:
        warn.append(f"frozen-default fallback: too few samples for a reliable split (need "
                    f">= {min_tr} training and >= {min_va} validation samples per unit); fitted "
                    "the base configuration on all non-test data without selection")
        pool_used, table, coefs, failures, n_fits = [base_entry], [], [], [], 0
        chosen, info, fallback, pinfo = 0, {"rule": "fallback"}, True, {}
    else:
        fallback = False
        if pool is None:
            pool_used, pinfo = candidate_pool(
                data, sp.folds[0].train, library=library, optimizer=optimizer,
                differentiation=differentiation, n_thresholds=n_thresholds,
                thresholds=thresholds, alphas=alphas, degrees=degrees,
                differentiations=differentiations, lags=lags,
                budget=max(1, budget // folds_used), libraries=libraries, raw=raw)
        else:
            pool_used, pinfo = list(pool), {"n_generated": len(pool), "truncated": 0}
            if len(pool_used) * folds_used > budget:
                keep = max(1, budget // folds_used)
                pinfo["truncated"] = len(pool_used) - keep
                pool_used = pool_used[:keep]
        if pinfo.get("truncated"):
            warn.append(f"pool truncated to {len(pool_used)} candidates by budget {budget} "
                        f"({pinfo['truncated']} dropped deterministically)")
        table, coefs, failures, n_fits = evaluate(
            pool_used, data, sp, reference=reference, horizons=hz, n_origins=n_origins,
            n_bootstrap=n_bootstrap, seed=seed,
            fit_options={k: v for k, v in (("feature_names", feature_names),
                                           ("control_names", control_names)) if v is not None})
        chosen, info = select(table, criterion, rule, tolerance)
        if chosen is None:
            warn.append(f"no candidate could be scored by {criterion}: base configuration kept")
            chosen = 0
        elif objective == "discovery" and criterion == "derivative":
            checks.extend(_criteria_disagree(table, coefs, chosen, pool_used, rule, tolerance))
    c = pool_used[chosen]
    model = SINDy(_build(c, "library"), _build(c, "optimizer"), _build(c, "differentiation"))
    last = sp.folds[-1]
    if fallback:
        segs = [s for f in sp.folds for s in f.train] + [s for f in sp.folds for un in f.valid
                                                         for s in un]
        segs = _merge(sorted(set(segs), key=lambda s: (s.traj, s.start)), sp)
        what = "all non-test data (fallback)"
    elif refit == "all":
        segs = _merge([s for f in sp.folds for s in f.train] +
                      [s for f in sp.folds for un in f.valid for s in un], sp)
        what = "all non-test data (refit='all', gap included)"
    elif refit:
        segs = list(last.train) + [s for un in last.valid for s in un]
        what = "train + validation (" + {
            "trajectories": "held-out trajectories", "explicit": "validation= data",
            "rolling": "last fold, gap excluded", "block": "gap excluded"}[sp.kind] + ")"
    else:
        segs = list(last.train)
        what = "training block only (refit=False)"
    xf, samp, uf = _fit_kwargs(data, segs)
    model.fit(xf, u=uf, feature_names=feature_names, control_names=control_names,
              time_unit=time_unit, **samp)
    n_fits += 1
    # diagnostic (M6c smoke): the refit on more data can change the selected support, e.g. a
    # coefficient at the threshold; selection itself saw the training-block support
    refit_changed = None
    if not fallback and coefs and coefs[chosen] and coefs[chosen][-1] is not None:
        before = np.abs(np.asarray(coefs[chosen][-1])) > 0
        after = np.abs(np.asarray(model.coefficients())) > 0
        if before.shape == after.shape:
            refit_changed = bool(np.any(before != after))
            if refit_changed and refit is not False:
                warn.append(f"the refit on {what} changed the selected support "
                            f"({int(before.sum())} -> {int(after.sum())} active "
                            "coefficients); some coefficients lie near the sparsity threshold")
    split_d = sp.as_dict()
    split_d["describe"] = sp.describe()
    report = SelectionReport(
        objective=objective, criterion=criterion, rule=info.get("rule"), pool=pool_used,
        table=table, chosen=chosen, selection={**info, "pool_info": pinfo}, split=split_d,
        n_fits=n_fits, wall_time=time.perf_counter() - t0, failures=failures, warnings=warn,
        settings=settings, refit={"data": what, "segments": [s.as_dict() for s in segs],
                                  "support_changed": refit_changed},
        fallback=fallback, coefficients=coefs, checks=checks)
    model.selection = report
    return model


def _criteria_disagree(table, coefs, chosen, pool, rule, tolerance):
    """M8c U1 diagnostic (selection unchanged): the rollout criterion on the same scored
    candidates prefers a model with a different support. M6.5 found the discovery rule's
    preference for fewer terms can drop true terms under noise; the user is told, not
    overruled."""
    alt, _ = select(table, "rollout", rule, tolerance)
    if alt is None or alt == chosen:
        return []
    a, b = (coefs[i][-1] if coefs and coefs[i] else None for i in (chosen, alt))
    if a is not None and b is not None and np.shape(a) == np.shape(b):
        if not np.any((np.asarray(a) != 0) != (np.asarray(b) != 0)):
            return []
    elif table[chosen].get("n_terms") == table[alt].get("n_terms"):
        return []                # different libraries: supports are compared by size only
    na, nb = table[chosen].get("n_terms"), table[alt].get("n_terms")
    why = ("On noisy data the discovery rule's preference for fewer terms can drop true terms"
           if isinstance(na, int) and isinstance(nb, int) and na < nb else
           "The two criteria select different terms on this data")
    return [f"the discovery criterion chose #{chosen} ({na} active coefficients: "
            f"{_short(_config_dict(pool[chosen]))}); the simulation-error (rollout) criterion "
            f"on the same candidates prefers #{alt} ({nb}: {_short(_config_dict(pool[alt]))}). "
            f"{why}: compare with the default criterion (omit criterion=\"derivative\") and "
            "model.selection.table"]


def _merge(segs, sp):
    """Fallback refit data: each trajectory's samples from 0 to the end of its last train or
    validation segment, as one contiguous segment (the sealed test tail stays unread)."""
    out = []
    for b in range(len(sp.lengths)):
        mine = [s for s in segs if s.traj == b]
        if mine:
            out.append(Segment(b, 0, max(s.stop for s in mine)))
    return out


# =========================================================================== context hook
def tune_context(context, *, kind, dt, u, lags, library, optimizer, differentiation, fit_kw,
                 horizons=None):
    """Context-internal selection for sindy.forecast(..., tune=True) (PR-10, PR-15).

    Uses only the context: chronological train | purge gap | valid inside it, objective
    "forecasting" (rollout criterion, frozen 5 % tolerance: one validation unit), then a refit
    on the whole context. A library / optimizer / differentiation given by the user fixes that
    pool axis. kind: "state" (SINDy; axes differentiation, degree, threshold), "discrete"
    (DiscreteSINDy; degree, threshold) or "history" (HistoryModel; lags=None tunes L over
    (1, 2, 4, 8) capped by the training block, an int fixes it; degree, threshold).
    horizons: validation rollout horizons in steps (None: DEFAULT_HORIZONS, unchanged
    behaviour); horizons longer than the validation block allows are reduced as for the default.
    Returns (fitted model, SelectionReport, fallback message: "" when selection ran, else why
    the frozen defaults were fitted; the report is then flagged fallback=True)."""
    fit_kw = dict(fit_kw or {})
    if horizons is not None:
        horizons = tuple(horizons)
        if not horizons or any(isinstance(h, bool) or int(h) != h or h < 1 for h in horizons):
            raise ValueError("horizons must be positive step counts")
        horizons = tuple(int(h) for h in horizons)
    if kind == "state":
        axes = {}
        if library is not None:
            axes["degrees"] = ()
        if differentiation is not None:
            axes["differentiations"] = [differentiation]
        if optimizer is not None:
            axes["thresholds"] = ()
        # v1 context selection keeps the short horizons (documented; E1 changes sindy.fit only)
        m = tune(context, dt=dt, u=u, objective="forecasting", refit="all", library=library,
                 optimizer=optimizer, differentiation=differentiation,
                 horizons=DEFAULT_HORIZONS if horizons is None else horizons,
                 **axes, **fit_kw)
        rep = m.selection
        msg = next((w for w in rep.warnings if w.startswith("frozen-default")), "") \
            if rep.fallback else ""
        return m, rep, msg
    if kind not in ("discrete", "history"):
        raise ValueError(f"kind must be 'state', 'discrete' or 'history', got {kind!r}")
    if differentiation is not None:
        raise ValueError(f'differentiation applies to kind="state" only, not "{kind}"')
    return _tune_map(context, kind, dt, u, lags, library, optimizer, fit_kw, horizons)


def _long_rollout_check(model, kind, xt, xv, uv, hz):
    """M8c U3 diagnostic (selection unchanged): simulate the refitted map across the whole
    validation block from its first full window. Validation scored only rollouts of `hz` steps,
    so a model that diverges later passes unnoticed; the user is told."""
    L = int(getattr(model, "window_rows", None) or getattr(model, "lags", 1) or 1)
    steps = xv.shape[0] - L
    if steps <= max(hz):
        return []
    win = xv[None, :L] if kind == "history" else xv[None, 0]
    uf = None if uv is None else uv[None, L - 1:L - 1 + steps]
    bound = 1e3 * max(float(np.max(np.abs(xt))), 1e-12)
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            paths = model._rollout(win, steps=steps, u=uf).states
    except Exception as exc:                                          # noqa: BLE001
        return [f"the selected model could not be simulated across the validation block "
                f"({type(exc).__name__}: {exc})"]
    bad = _bad_rows(np.asarray(paths), bound)[0]
    if not bad.any():
        return []
    return [f"the selected model diverges after {int(np.argmax(bad))} of {steps} steps when "
            "simulated across the validation block (|x| > 1000 x the training range or "
            f"non-finite); validation scored rollouts of only {list(hz)} steps, so forecasts "
            f"longer than {max(hz)} steps may be unreliable"]


def _map_model(kind, c, lags_default=1):
    from .model import DiscreteSINDy
    lib, opt = _build(c, "library"), _build(c, "optimizer")
    if kind == "discrete":
        return DiscreteSINDy(lib, opt)
    from .forecasting import HistoryModel
    return HistoryModel(int(c["lags"]), lib, opt, int(c.get("lag_step", 1)))


def _map_rows(kind, x, u, lags, library, lag_step=1):
    """(Θ, next-state targets) of one block for a discrete map or delay map (within the block)."""
    if kind == "discrete":
        z, y = x[:-1], x[1:]
        zu = z if u is None else np.hstack([z, u[:-1]])
    else:
        from .forecasting import delay_windows
        z, y, k = delay_windows(x, lags, step=lag_step)
        zu = z if u is None else np.hstack([z, u[k]])
    return library.transform(zu), y


def _tune_map(context, kind, dt, u, lags, library, optimizer, fit_kw, horizons=None, *,
              lag_list=None, degrees=None, thresholds="v1", raw=False, lag_step=1):
    """Selection of a discrete map or delay map on one trajectory (chronological split,
    simulation criterion). Without the keyword arguments: v1 context tuning (unchanged).
    sindy.fit (API v2) passes the axes explicitly: lag_list (history lengths, the first is the
    base), degrees (() keeps the library), thresholds (None: the data grid, []: fixed, a list:
    the candidates; raw=True: SR3 lam values). lag_step: the delay spacing of every history
    candidate (only the lag count is searched)."""
    t0 = time.perf_counter()
    x = as_states(context, "context")
    uu = None if u is None else as_states(u, "u")
    n, d = x.shape
    n_u = 0 if uu is None else uu.shape[1]
    lib0 = _lib.Polynomial(2) if library is None else library
    opt0 = _opt.STLSQ() if optimizer is None else optimizer
    if kind == "history":
        from .forecasting import DEFAULT_LAGS
        lag_axis = (1, 2, 4, 8) if lags is None else (int(lags),)
        base_l = DEFAULT_LAGS if lags is None else int(lags)
        if lag_list is not None:
            lag_axis, base_l = tuple(lag_list), int(lag_list[0])
    else:
        lag_axis, base_l = (1,), 1
    s = int(lag_step) if kind == "history" else 1
    span = lambda L: (int(L) - 1) * s + 1              # noqa: E731  raw rows of one window
    purge = span(max(lag_axis)) + 1                # window length - 1 + target reach (1) + 1
    sp = split([n], valid_fraction=0.25, purge=purge)
    f = sp.folds[0]
    (tr,), ((va,),) = f.train, f.valid
    warn = []
    n_in = (base_l * d if kind == "history" else d) + n_u
    min_tr = max(MIN_TRAIN, 2 * len(lib0.terms(n_in)))
    hz_all = DEFAULT_HORIZONS if horizons is None else horizons
    min_va = max(MIN_VALID, span(base_l) + min(hz_all) + 1)
    base = {"kind": kind, "lags": base_l if kind == "history" else None,
            "library": _params(lib0), "optimizer": _params(opt0),
            "sparsity": _sparsity_param(opt0), "base": True}
    if s != 1 and base_l > 1:           # a one-lag window has no spacing
        base["lag_step"] = s
    split_d = sp.as_dict()
    split_d["describe"] = sp.describe()
    settings = {"objective": "forecasting", "criterion": "rollout", "kind": kind,
                "valid_fraction": 0.25, "max_error": MAX_ERROR, "refit": "all"}

    def finish(model, pool, table, chosen, info, n_fits, fallback, msg):
        model.fit(x, **({} if kind == "discrete" else {"dt": dt}), u=uu, **fit_kw)
        if kind == "history":       # review M6-R3: the history length searched and chosen
            settings["lags"] = sorted({int(c["lags"]) for c in pool})
            settings["lags_chosen"] = int(model.lags)
            if s != 1:
                settings["lag_step"] = s
        checks = [] if fallback else _long_rollout_check(model, kind, xt, xv, uv, hz)
        rep = SelectionReport(
            objective="forecasting", criterion="rollout", rule=info.get("rule"), pool=pool,
            table=table, chosen=chosen, selection=info, split=split_d, n_fits=n_fits + 1,
            wall_time=time.perf_counter() - t0, failures=[r for r in table if r.get("failed")],
            warnings=warn, settings=settings,
            refit={"data": "whole context", "segments": [Segment(0, 0, n).as_dict()]},
            fallback=fallback, checks=checks)
        return model, rep, msg

    if tr.n < min_tr or va.n < min_va:
        msg = (f"frozen-default fallback: context of {n} samples too short for a reliable "
               f"split (need >= {min_tr} training and >= {min_va} validation samples)")
        warn.append(msg)
        return finish(_map_model(kind, base), [base], [], 0, {"rule": "fallback"}, 0, True, msg)
    xt, ut = x[tr.start:tr.stop], None if uu is None else uu[tr.start:tr.stop]
    xv, uv = x[va.start:va.stop], None if uu is None else uu[va.start:va.stop]
    lag_axis = tuple(L for L in lag_axis if L == base_l or
                     2 * len(lib0.terms(L * d + n_u)) <= tr.n - span(L))
    # delay libraries grow fast (P ~ (L·D)^degree): degree <= 2 for history maps, and a
    # (L, library) pair is skipped unless the training block has >= 2 P windows
    if degrees is None:
        degrees = () if library is not None else ((1, 2) if kind == "history" else (1, 2, 3))
        libs = [lib0] if not degrees else [_lib.Polynomial(g) for g in degrees]
    else:
        libs = [lib0] if not degrees else [lib0.replace(degree=int(g)) for g in degrees]
    pool, seen = [base], {repr((base["lags"], base["library"], base["optimizer"]))}
    for L in lag_axis:
        for lib in libs:
            if 2 * len(lib.terms(L * d + n_u if kind == "history" else d + n_u)) > \
                    tr.n - span(L):
                continue
            if thresholds == "v1":
                grid = [None] if optimizer is not None else None
            else:
                grid = [None] if thresholds is not None and len(thresholds) == 0 else thresholds
            if grid is None:
                theta, y = _map_rows(kind, xt, ut, L, lib, s)
                grid = _grid(theta, y, opt0, 10)
            for thr in grid:
                opt = _with_sparsity(opt0, None if thr is None else float(thr), None, raw)
                c = {"kind": kind, "lags": L if kind == "history" else None,
                     "library": _params(lib), "optimizer": _params(opt),
                     "sparsity": _sparsity_param(opt)}
                if s != 1 and kind == "history" and L > 1:
                    c["lag_step"] = s
                k = repr((c["lags"], c["library"], c["optimizer"]))
                if k not in seen:
                    seen.add(k)
                    pool.append(c)
    if len(pool) > DEFAULT_BUDGET:
        rest = pool[1:]
        idx = np.unique(np.round(np.linspace(0, len(rest) - 1, DEFAULT_BUDGET - 1)).astype(int))
        warn.append(f"pool truncated to {DEFAULT_BUDGET} candidates")
        pool = [pool[0]] + [rest[i] for i in idx]
    lmax = max(span(c["lags"] or 1) for c in pool)
    hz = tuple(h for h in hz_all if h <= va.n - lmax) or (va.n - lmax,)
    if hz != hz_all:
        warn.append(f"horizons {list(hz_all)} reduced to {list(hz)} by the validation length")
    settings["horizons_used"] = list(hz)
    sx = np.std(xt, axis=0)
    sx = np.maximum(sx, 1e-6 * np.max(sx) + 1e-12)
    bound = 1e3 * max(float(np.max(np.abs(xt))), 1e-12)
    hmax = max(hz)
    table, n_fits = [], 0
    for i, c in enumerate(pool):
        row = {"index": i, "sparsity": c.get("sparsity"), "derivative": float("nan"),
               "stability": float("nan"), "aic": float("nan"), "bic": float("nan"),
               "ic_applicable": False}
        try:
            m = _map_model(kind, c)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(xt, **({} if kind == "discrete" else {"dt": dt}), u=ut, **fit_kw)
            n_fits += 1
            L = span(c["lags"] or 1)
            org = np.arange(L - 1, va.n - hmax)
            org = org[np.unique(np.round(np.linspace(0, org.size - 1, min(20, org.size)))
                                .astype(int))]
            win = np.stack([xv[o - L + 1:o + 1] for o in org]) if kind == "history" \
                else xv[org]
            uf = None if uv is None else np.stack([uv[o:o + hmax] for o in org])
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                out = m._rollout(win, steps=hmax, u=uf)
            paths = out.states
            truth = np.stack([xv[o + 1:o + hmax + 1] for o in org])
            bad = _bad_rows(paths, bound)
            with np.errstate(all="ignore"):
                se = np.mean(((paths - truth) / sx) ** 2, axis=2)
            se = np.where(bad, MAX_ERROR ** 2, se)
            cs = np.cumsum(se, axis=1)
            by_h = []
            for hzz in hz:
                e = np.sqrt(cs[:, hzz - 1] / hzz)
                by_h.append(float(np.mean(np.where(bad[:, hzz - 1], MAX_ERROR,
                                                   np.minimum(e, MAX_ERROR)))))
            row.update({"n_terms": int(m.complexity), "rollout": float(np.mean(by_h)),
                        "rollout_units": [float(np.mean(by_h))], "rollout_by_horizon": by_h,
                        "one_step": float(np.mean(np.minimum(se[:, 0], MAX_ERROR ** 2))),
                        "rollout_failures": int(np.sum(bad[:, -1])),
                        "rollout_members": int(org.size)})
        except Exception as exc:                                      # noqa: BLE001
            row.update({"failed": f"{type(exc).__name__}: {exc}", "n_terms": None,
                        "rollout": float("inf"), "rollout_units": []})
        table.append(row)
    chosen, info = select(table, "rollout")
    if chosen is None:
        warn.append("no candidate could be scored: base configuration kept")
        chosen = 0
    return finish(_map_model(kind, pool[chosen]), pool, table, chosen, info, n_fits, False, "")
