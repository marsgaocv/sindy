"""sindy.fit's component resolution and tuning (API v2).

Fixed components fit directly. A setting given as "auto" or as a list of candidates (see
_tunable), or autotune=True for the components you did not pass, becomes a candidate pool for
the existing selection code: sindy.select.tune for continuous models (pool order
differentiation → library → ridge alpha → sparsity value, the fixed default first, as in v1)
and select._tune_map for discrete and delay models (one trajectory, simulation criterion).
"""
from __future__ import annotations

import warnings

import numpy as np

from . import _tunable
from . import differentiation as _diff
from . import libraries as _lib
from . import optimizers as _opt
from ._tunable import AUTO, is_spec

ALPHAS = (0.05, 0.0, 1e-3, 1e-2, 0.1)      # STLSQ ridge "auto": the default first
WINDOWS = (11, 7, 15)                      # SmoothedFiniteDifference window "auto": default first
LAGS = (1, 2, 4, 8)                        # v1 history-length axis
_SPARSITY = {"STLSQ": "threshold", "SR3": "lam", "ConstrainedSR3": "lam", "Lasso": "alpha"}


def _field_default(obj, name):
    return type(obj).__dataclass_fields__[name].default


def refuse_tuning(where, autotune, library, optimizer, differentiation, lags):
    """Tuning is not implemented here (PDE fields): refuse specifications and autotune."""
    found = autotune or is_spec(lags) or isinstance(library, list) or is_spec(differentiation) \
        or any(_specs(c) for c in (library, optimizer, differentiation) if c is not None)
    if found:
        raise NotImplementedError(f"tuning is not implemented for {where}: give every setting "
                                  "a value (FEATURE_MATRIX PR-15)")


def _specs(c) -> dict:
    if c is None or isinstance(c, (str, list)):
        return {}
    names = [n for n in ("threshold", "alpha", "lam", "degree", "window_length")
             if n in getattr(c, "__dataclass_fields__", {})]
    return _tunable.specs(c, *names)


def _resolved(c):
    """The component with every specification replaced by its default (or first candidate)."""
    s = _specs(c)
    if not s:
        return c
    return c.replace(**{k: (_field_default(c, k) if v == AUTO else v[0]) for k, v in s.items()}) \
        if hasattr(c, "replace") else type(c)(**{**c.__dict__, **{
            k: (_field_default(c, k) if v == AUTO else v[0]) for k, v in s.items()}})


def _replace(c, **kw):
    if hasattr(c, "replace"):
        return c.replace(**kw)
    from dataclasses import replace
    return replace(c, **kw)


def fit(x, *, dt, t, u, x_dot, x_next, is_map, lags, library, optimizer, differentiation, mode,
        weights, sample_weight, state_names, control_names, time_unit, autotune, objective,
        validation, tuning, lag_step=1):
    if autotune:
        if library is None:
            library = _lib.Polynomial(degree=AUTO)
        if optimizer is None:
            optimizer = _opt.STLSQ(threshold=AUTO)
        if differentiation is None and not is_map:
            differentiation = AUTO
    tuned = is_spec(lags) or isinstance(library, list) or is_spec(differentiation) or \
        any(_specs(c) for c in (library, optimizer, differentiation))
    if not tuned:
        given = [k for k, v in (("objective", objective), ("validation", validation),
                                ("tuning", tuning)) if v is not None]
        if given:
            raise ValueError(f"{given} only apply when something is tuned: pass autotune=True "
                             "or give a setting as \"auto\" / a list of candidates")
        return _plain(x, dt, t, u, x_dot, x_next, is_map, lags, library, optimizer,
                      differentiation, mode, weights, sample_weight, state_names, control_names,
                      time_unit, lag_step)
    if mode != "shared" or sample_weight is not None or weights != "samples":
        raise NotImplementedError(
            "tuning supports mode=\"shared\" without sample weights; for one setting per "
            "trajectory tune each trajectory separately: [sindy.fit(xi, t, autotune=True) for "
            "xi in trajectories]")
    if objective is not None and objective not in ("discovery", "forecasting"):
        raise ValueError(f"objective must be 'discovery' or 'forecasting', got {objective!r}")
    opts = {} if tuning is None else tuning.as_kwargs()
    if is_map:
        model = _tune_map(x, dt, t, u, x_next, lags, library, optimizer, state_names,
                          control_names, validation, opts, lag_step)
    else:
        model = _tune_continuous(x, dt, t, u, x_dot, library, optimizer, differentiation,
                                 state_names, control_names, time_unit, objective, validation,
                                 opts)
    for c in model.selection.checks:     # M8c U1/U3: diagnostics surface where users look
        warnings.warn(f"sindy.fit: {c}", UserWarning, stacklevel=3)
    return model


def _plain(x, dt, t, u, x_dot, x_next, is_map, lags, library, optimizer, differentiation, mode,
           weights, sample_weight, state_names, control_names, time_unit, lag_step=1):
    from .model import DiscreteSINDy, SINDy
    if not is_map:
        return SINDy(library, optimizer, differentiation).fit(
            x, dt, t, x_dot=x_dot, feature_names=state_names, time_unit=time_unit, u=u,
            control_names=control_names, mode=mode, weights=weights, sample_weight=sample_weight)
    h = _map_step(x, dt, t)
    L = 1 if lags is None else int(lags)
    if L == 1:
        m = DiscreteSINDy(library, optimizer).fit(
            x, x_next, feature_names=state_names, u=u, control_names=control_names, mode=mode,
            weights=weights, sample_weight=sample_weight)
        m._fit["dt"] = h
        if time_unit is not None:
            m._fit["time_unit"] = time_unit
        return m
    if x_next is not None:
        raise ValueError("x_next applies to lags=1 (a delay model shifts within each trajectory)")
    if mode != "shared" or sample_weight is not None or weights != "samples":
        raise NotImplementedError("delay models (lags > 1) support mode=\"shared\" without "
                                  "sample weights (FEATURE_MATRIX PR-09)")
    from .forecasting import HistoryModel
    return HistoryModel(L, library, optimizer, lag_step).fit(
        x, h, u=u, feature_names=state_names, control_names=control_names)


def _map_step(x, dt, t):
    """The uniform step of a discrete model's t (labels and forecast spacing), or None."""
    if dt is None and t is None:
        return None
    from .forecasting import _regular_step
    from .model import _trajectories
    xs, multi = _trajectories(x, "x")
    return _regular_step(xs, dt, t, multi)


# --------------------------------------------------------------------------- continuous
def _tune_continuous(x, dt, t, u, x_dot, library, optimizer, differentiation, state_names,
                     control_names, time_unit, objective, validation, opts):
    from . import select as _sel
    from .model import _trajectories
    if x_dot is not None:
        raise NotImplementedError("tuning with measured derivatives (x_dot) is not supported")
    lib = _lib.Polynomial(2) if library is None else library
    opt = _opt.STLSQ() if optimizer is None else optimizer
    dif = _diff.FiniteDifference() if differentiation is None else differentiation
    kw = {}
    # library axis
    if isinstance(lib, list):
        if not lib or any(_specs(c) for c in lib):
            raise ValueError("library candidates must be a non-empty list of libraries")
        kw["libraries"], kw["degrees"], lib = list(lib), (), lib[0]
    elif "degree" in _specs(lib):
        v = lib.degree
        kw["degrees"] = (1, 2, 3) if v == AUTO else tuple(v)
        lib = _resolved(lib)
    else:
        kw["degrees"] = ()
    # optimizer axes
    name = type(opt).__name__
    s = _specs(opt)
    field = _SPARSITY.get(name)
    if s and (field is None or set(s) - {field, "alpha" if name == "STLSQ" else field}):
        raise ValueError(f"{name}: only {field} (and alpha for STLSQ) can be tuned")
    if field in s:
        kw["thresholds"] = None if s[field] == AUTO else list(s[field])
        kw["raw"] = s[field] != AUTO
    else:
        kw["thresholds"] = []
    if name == "STLSQ" and "alpha" in s:
        kw["alphas"] = ALPHAS if s["alpha"] == AUTO else tuple(s["alpha"])
    opt = _resolved(opt)
    if name == "STLSQ" and "alpha" in s:
        opt = opt.replace(alpha=kw["alphas"][0])
    # differentiation axis
    n_min = min(xi.shape[0] for xi in _trajectories(x, "x")[0])
    if isinstance(dif, str) and dif == AUTO:
        kw["differentiations"], dif = None, _diff.FiniteDifference()
    else:
        cands = [d for c in (dif if isinstance(dif, list) else [dif]) for d in _expand(c, n_min)]
        if not cands:
            raise ValueError("differentiation candidates must be a non-empty list")
        kw["differentiations"], dif = cands, cands[0]
    kw.update(opts)
    return _sel.tune(x, dt, t, objective=objective or "discovery", validation=validation,
                     library=lib, optimizer=opt, differentiation=dif, u=u,
                     feature_names=state_names, control_names=control_names,
                     time_unit=time_unit, **kw)


def _expand(d, n_min):
    """A differentiator with window_length="auto" or a list becomes its candidates (windows
    longer than a quarter of the shortest trajectory are skipped, except the first)."""
    if isinstance(d, str):
        raise ValueError(f"unknown differentiation {d!r} (give \"auto\", a differentiator or a "
                         "list of differentiators)")
    s = _specs(d)
    if "window_length" not in s:
        return [d]
    ws = WINDOWS if s["window_length"] == AUTO else tuple(s["window_length"])
    keep = [w for i, w in enumerate(ws) if i == 0 or w <= max(n_min // 4, 0)]
    return [_replace(d, window_length=w) for w in keep]


# --------------------------------------------------------------------------- maps
def _tune_map(x, dt, t, u, x_next, lags, library, optimizer, state_names, control_names,
              validation, opts, lag_step=1):
    from . import select as _sel
    from .model import _is_multi
    if _is_multi(x):
        if len(x) != 1:
            raise NotImplementedError("tuning a discrete or delay model uses one trajectory "
                                      "(chronological split); fit each trajectory separately")
        x = x[0]
        u = None if u is None else u[0]
    if validation is not None or x_next is not None:
        raise NotImplementedError("tuning a discrete or delay model splits the trajectory "
                                  "itself; validation= and x_next are not supported")
    extra = set(opts) - {"horizons"}
    if extra:
        raise NotImplementedError(f"tuning options {sorted(extra)} do not apply to discrete or "
                                  "delay models (only horizons)")
    h = _map_step(x, dt, t)
    if is_spec(lags):
        kind = "history"
        lag_arg, lag_list = (None, None) if lags == AUTO else (None, tuple(int(v) for v in lags))
    else:
        L = 1 if lags is None else int(lags)
        kind, lag_arg, lag_list = ("history", L, None) if L > 1 else ("discrete", None, None)
    lib = _lib.Polynomial(2) if library is None else library
    if isinstance(lib, list):
        raise NotImplementedError("library candidate lists are tuned for continuous models only")
    degrees = ()
    if "degree" in _specs(lib):
        v = lib.degree
        degrees = ((1, 2) if kind == "history" else (1, 2, 3)) if v == AUTO else tuple(v)
        lib = _resolved(lib)
    opt = _opt.STLSQ() if optimizer is None else optimizer
    s = _specs(opt)
    field = _SPARSITY.get(type(opt).__name__)
    if set(s) - {field}:
        raise ValueError(f"{type(opt).__name__}: only {field} can be tuned for discrete and "
                         "delay models")
    thresholds = [] if not s else (None if s[field] == AUTO else list(s[field]))
    model, rep, _ = _sel._tune_map(
        x, kind, h, u, lag_arg, lib, _resolved(opt),
        {k: v for k, v in (("feature_names", state_names), ("control_names", control_names))
         if v is not None}, opts.get("horizons"), lag_list=lag_list, degrees=degrees,
        thresholds=thresholds, raw=thresholds is not None and len(thresholds) > 0,
        lag_step=lag_step)
    if kind == "discrete":
        model._fit["dt"] = h
    model.selection = rep
    return model
