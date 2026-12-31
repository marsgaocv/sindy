"""Versioned model serialization (CONTRACTS C8, PR-17): one JSON document.

Floats are written with Python's shortest round-trip repr, so coefficients reload bit-exactly.
Libraries holding user functions (Custom, FunctionLibrary) store their configuration only and
must be passed back as `library=` when loading.
Format version 2 (M4) adds the model kind (continuous/discrete), trajectory mode, per-trajectory
coefficients (B, P, D), controls, per-trajectory sampling and all solver statuses. Version 3 adds
delay models (kind "delay": lags, lag_step, window convention, sampling and fitted window ends)
and PDE models (the grid, the field form and PDE / weak-form library parameters; the spatial
derivative settings are library parameters). Version 1 and 2 documents are still read.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from . import differentiation as _diff
from . import libraries as _lib
from . import optimizers as _opt
from .model import DiscreteSINDy, FitStatus, SINDy
from .pde import _is_pde_library

FORMAT = "sindy-model"
FORMAT_VERSION = 3
READABLE = (1, 2, 3)
WINDOW = ("causal delay coordinates, newest first: [y_k, y_{k-s}, ..., y_{k-(L-1)s}, u_k] -> "
          "y_{k+1}, s = lag_step")


def _jsonable(o):
    if isinstance(o, tuple):
        return [_jsonable(v) for v in o]
    if isinstance(o, list):
        return [_jsonable(v) for v in o]
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else repr(f)
    return o


def _term_json(t):
    if not isinstance(t, tuple):
        return t
    return [_term_json(v) if isinstance(v, tuple) else v for v in t]


def to_dict(model) -> dict:
    from .forecasting import HistoryModel
    if isinstance(model, HistoryModel):
        return _delay_dict(model)
    if not hasattr(model, "_get"):     # re-review N-2: DirectForecaster, baselines
        from ._validate import unsupported
        raise unsupported("PR-17", f"saving a {type(model).__name__} (models from sindy.fit, "
                          "SINDy, DiscreteSINDy and delay models are saved; refit from the "
                          "recorded configuration)")
    f = model._get("coef") is not None and model._fit
    grid = f.get("grid")
    st = f["status"]
    n_in = len(f["feature_names"]) + len(f["control_names"])
    doc = _jsonable({
        # plain ODE/map models keep format version 2, readable by earlier releases
        "format": FORMAT, "format_version": FORMAT_VERSION if grid is not None else 2,
        "kind": model.kind,
        "mode": f["mode"],
        "library": model.library.params(),
        "optimizer": model.optimizer.params(),
        "differentiation": model.differentiation.params() if model.kind == "continuous" else None,
        "feature_names": f["feature_names"],
        "control_names": f["control_names"],
        "terms": [_term_json(t) for t in f["terms"]],
        "term_names": f["term_names"],
        "coefficients": f["coef"].tolist(),
        "support": f["support"].astype(int).tolist(),
        "dt": f["dt"], "time_unit": f["time_unit"],
        "status": st.as_dict(),
        # what forecast(steps=...) continues (API v2); optional, so format version 2 is unchanged
        "ends": None if f.get("ends") is None else {
            "x": [e.tolist() for e in f["ends"]["x"]], "t": list(f["ends"]["t"]),
            "multi": bool(f["ends"]["multi"])},
        # library values on a fixed probe input (M8c U9; optional key): load(..., library=)
        # checks that the library passed back computes the same features
        "library_probe": _probe(model.library, n_in, grid),
        # PDE models (format version 3): grid and field form; None for ODE models
        "pde": None if grid is None else {
            "grid": {"coords": [c.tolist() for c in grid.coords],
                     "periodic": list(grid.periodic), "names": list(grid.names)},
            "field": f.get("field")},
    })
    if grid is None:                     # format version 2 content exactly
        del doc["pde"]
    return doc


def _delay_dict(model) -> dict:
    """A delay model: its sparse map (as a discrete model on the delay inputs) plus the window
    convention, lags, lag_step, sampling and the fitted window ends."""
    doc = to_dict(model._fitted())
    e = model._m("ends")
    doc["kind"] = "delay"
    doc["format_version"] = FORMAT_VERSION
    doc["delay"] = _jsonable({
        "lags": model.lags, "lag_step": model.lag_step, "window": WINDOW,
        "window_rows": model.window_rows, "dt": model._m("dt"), "names": model._m("names"),
        "control_names": model._m("control_names"),
        "n_trajectories": model._m("n_trajectories"),
        "ends": {"x": [v.tolist() for v in e["x"]], "t": list(e["t"]), "multi": e["multi"]}})
    return doc


PROBE_ROWS = 7


def _probe_input(n_in):
    k = np.arange(PROBE_ROWS * n_in, dtype=np.float64).reshape(PROBE_ROWS, n_in)
    return 0.1 + 0.9 * (1.0 + np.sin(1.3 * k + 0.5))       # in [0.1, 1.9]: log/sqrt defined


def _probe(library, n_in, grid=None):
    """Library values on a fixed input. PDE libraries (strong form of a weak library): on a
    small uniform field with the fitted grid's axis names and periodic flags."""
    try:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            lib = getattr(library, "strong", library)
            if grid is not None and hasattr(lib, "transform_field"):
                from .pde import Grid
                n = {1: 12, 2: 10}.get(grid.ndim, 6)
                g = Grid.uniform((n,) * grid.ndim, 0.5, periodic=grid.periodic,
                                 names=grid.names)
                z = _probe_input(n_in * n ** grid.ndim)[:2].reshape((2,) + g.shape + (n_in,))
                v = np.asarray(lib.transform_field(z, g), dtype=np.float64).reshape(-1)
            else:
                v = np.asarray(library.transform(_probe_input(n_in)), dtype=np.float64)
    except Exception:                                                 # noqa: BLE001
        return None
    return v.tolist()


def _library_from_params(p):
    """Library from params(), including the PDE (type "pde") and weak-form ("weak_pde") ones."""
    if p.get("type") in ("pde", "weak_pde"):
        from .pde import PDELibrary
        from .weak import WeakPDELibrary
        q = dict(p)
        kind = q.pop("type")
        q["function_library"] = _lib.from_params(q["function_library"])
        if q.get("multiindices") is not None:
            q["multiindices"] = tuple(tuple(a) for a in q["multiindices"])
        if isinstance(q.get("window"), list):
            q["window"] = tuple(q["window"])
        return (PDELibrary if kind == "pde" else WeakPDELibrary)(**q)
    return _lib.from_params(p)


def _restorable(params, from_params):
    try:
        from_params(params)
        return True
    except Exception:                                                 # noqa: BLE001
        return False


def save(model, path) -> Path:
    """Write a fitted model to `path` as one JSON document and return the path.

    Stored: coefficients (bit-exact), term and state names, library, optimizer and
    differentiation settings, fit status, and the last samples that forecast(steps=) continues.
    Delay models also store lags, lag_step and the window convention; PDE models store the grid
    and the PDE library (with its spatial derivative settings). Not stored: the training data
    and tuning reports. Libraries holding your own functions (Custom, FunctionLibrary, also
    inside a PDE library) and custom smoothers store only their configuration: pass the same
    object back with load(path, library=...) / differentiation=. DirectForecaster and baselines
    cannot be saved.
    """
    doc = to_dict(model)
    if not _restorable(doc["library"], _library_from_params):
        warnings.warn(f"sindy.save: the {type(model.library).__name__} library holds your own "
                      "functions, which JSON cannot store; load this file with "
                      "sindy.load(path, library=<the same library>)", UserWarning, stacklevel=2)
    path = Path(path)
    path.write_text(json.dumps(doc, indent=1))
    return path


def _term(t):
    if isinstance(t, list) and t and isinstance(t[0], str):
        return tuple(_term(v) if isinstance(v, list) else v for v in t)
    if isinstance(t, list):
        return tuple(_term(v) if isinstance(v, list) else (int(v) if isinstance(v, int) else v)
                     for v in t)
    return t


def _solver(s):
    return _opt.SolverStatus(s["state"], s["iterations"], s["message"], tuple(s["rank"]),
                             tuple(s["n_columns"]), tuple(float(c) for c in s["cond"]),
                             tuple(tuple(v) for v in s["near_threshold"]),
                             None if s["column_scale"] is None else tuple(s["column_scale"]),
                             tuple(float(v) for v in s.get("objective", [])),
                             tuple(s.get("solve_method", [])),
                             s.get("constraint_residual"),
                             tuple(float(v) for v in s.get("duality_gap", [])))


def from_dict(doc: dict, library=None, differentiation=None):
    """Rebuild a fitted model. A custom/callable library or a custom smoother cannot be stored as
    JSON; pass the same object back via `library=` / `differentiation=` (no silent substitute)."""
    if doc.get("format") != FORMAT:
        raise ValueError("not a sindy model document")
    if doc.get("format_version") not in READABLE:
        raise ValueError(f"unsupported format_version {doc.get('format_version')} "
                         f"(this package reads {list(READABLE)})")
    kind = doc.get("kind", "continuous")
    lib = library if library is not None else _library_from_params(doc["library"])
    opt = _opt.from_params(doc["optimizer"])
    if kind == "delay":
        from .forecasting import _DelaySINDy
        m = _DelaySINDy(lib, opt)
    elif kind == "discrete":
        m = DiscreteSINDy(lib, opt)
    else:
        if differentiation is not None:
            dif = differentiation
        else:
            try:
                dif = _diff.from_params(doc["differentiation"])
            except ValueError as e:
                raise ValueError(f"cannot restore the differentiation method "
                                 f"{doc['differentiation']}: {e}; pass the original object as "
                                 "load(..., differentiation=...)") from e
        m = SINDy(lib, opt, dif)
    names = list(doc["feature_names"])
    cnames = list(doc.get("control_names", []))
    terms = [_term(t) for t in doc["terms"]]
    pde = doc.get("pde")
    grid = None
    if pde is not None:
        from .pde import Grid
        g = pde["grid"]
        grid = Grid(*[np.array(c, dtype=np.float64) for c in g["coords"]],
                    periodic=g["periodic"], names=g["names"])
    field_lib = grid is not None and _is_pde_library(lib)
    want = lib.terms(len(names), grid.ndim) if field_lib else lib.terms(len(names) + len(cnames))
    if want != terms:
        raise ValueError("library terms do not match the saved term list (order or content)")
    probe = doc.get("library_probe")
    if library is not None and probe is not None:
        _check_probe(lib, probe, len(names) + len(cnames), grid)
    st = doc["status"]
    solvers = tuple(_solver(s) for s in st.get("solvers", [st["solver"]]))
    g = st.get("group")
    group = None if g is None else {"support": np.array(g["support"], dtype=bool),
                                    "weak_members": tuple(tuple(v) for v in g["weak_members"])}
    status = FitStatus(_solver(st["solver"]), st["n_samples"], st["n_dropped"],
                       st["n_trajectories"], st["derivatives_supplied"],
                       st["regressed_on_smoothed"], st.get("mode", "shared"), solvers,
                       st.get("weights", "samples"), group, tuple(st.get("irregular", [])))
    coef = np.array(doc["coefficients"], dtype=np.float64)
    support = np.array(doc["support"], dtype=bool)
    if coef.shape[-2:] != (len(terms), len(names)) or support.shape != coef.shape \
            or coef.ndim not in (2, 3):
        raise ValueError(f"coefficients {coef.shape} / support {support.shape} do not match "
                         f"(n_terms, n_states) = {(len(terms), len(names))}")
    disp = m._display_inputs(names, cnames)
    m._fit = {"coef": coef, "support": support, "feature_names": names,
              "control_names": cnames, "terms": terms,
              "term_names": lib.names(names, grid.names) if field_lib else lib.names(disp),
              "dt": doc["dt"], "time_unit": doc["time_unit"], "status": status,
              "n_state": len(names), "n_control": len(cnames),
              "mode": doc.get("mode", "shared"), "grid": grid}
    if grid is not None:
        m._fit["field"] = pde.get("field")
    e = doc.get("ends")
    if e is not None:
        m._fit["ends"] = {"x": [np.array(v, dtype=np.float64).reshape(-1, len(names))
                                for v in e["x"]],
                          "t": [float(v) for v in e["t"]], "multi": bool(e["multi"])}
    if kind == "delay":
        return _delay_model(m, doc["delay"])
    return m


def _delay_model(inner, dd):
    from .forecasting import HistoryModel
    hm = HistoryModel(int(dd["lags"]), inner.library, inner.optimizer, int(dd["lag_step"]))
    names, cnames = list(dd["names"]), list(dd["control_names"])
    d = len(names)
    hm._meta = {"dt": dd["dt"], "n_obs": d, "n_control": len(cnames), "names": names,
                "control_names": cnames, "n_trajectories": int(dd["n_trajectories"])}
    if inner._fit["control_names"] != hm.delay_names()[d:] or inner._fit["feature_names"] != names:
        raise ValueError("the saved delay inputs do not match lags, lag_step and the variable "
                         "names of the document")
    e = dd["ends"]
    hm._meta["ends"] = {"x": [np.array(v, dtype=np.float64).reshape(-1, d) for v in e["x"]],
                        "t": [float(v) for v in e["t"]], "multi": bool(e["multi"])}
    hm._model = inner
    return hm


def _check_probe(lib, probe, n_in, grid=None):
    flat = grid is not None and _is_pde_library(lib)
    want = np.array([float(v) for v in probe] if flat else
                    [[float(v) for v in row] for row in probe], dtype=np.float64)
    got = _probe(lib, n_in, grid)
    got = None if got is None else np.asarray(got, dtype=np.float64)
    if got is None or got.shape != want.shape or not np.allclose(got, want, rtol=1e-10,
                                                                 atol=1e-12, equal_nan=True):
        diff = "" if got is None or got.shape != want.shape else \
            f" (largest difference {np.nanmax(np.abs(got - want)):.3g})"
        raise ValueError("the library passed to load() does not compute the same features as "
                         f"the saved model's library on a probe input{diff}: pass the library "
                         "the model was fitted with")


def load(path, library=None, differentiation=None):
    """Read a model written by sindy.save (format versions 1-3). Pass library= (and
    differentiation=) when the model used your own functions; the library is checked against values stored at save time, so a
    different library with the same term names is refused instead of silently changing the
    predictions. Files saved before this check existed are loaded without it."""
    return from_dict(json.loads(Path(path).read_text()), library=library,
                     differentiation=differentiation)
