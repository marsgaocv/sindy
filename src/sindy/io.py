"""Versioned model serialization (CONTRACTS C8, PR-17): one JSON document.

Floats are written with Python's shortest round-trip repr, so coefficients reload bit-exactly.
Libraries holding user functions (Custom, FunctionLibrary) store their configuration only and
must be passed back as `library=` when loading.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import differentiation as _diff
from . import libraries as _lib
from . import optimizers as _opt
from .model import FitStatus, SINDy

FORMAT = "sindy-model"
FORMAT_VERSION = 1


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


def to_dict(model: SINDy) -> dict:
    f = model._get("coef") is not None and model._fit
    st = f["status"]
    return _jsonable({
        "format": FORMAT, "format_version": FORMAT_VERSION,
        "kind": "continuous",
        "library": model.library.params(),
        "optimizer": model.optimizer.params(),
        "differentiation": model.differentiation.params(),
        "feature_names": f["feature_names"],
        "terms": [list(t) if not isinstance(t[0], str) else [t[0], *[list(v) if isinstance(v, tuple) else v for v in t[1:]]]
                  for t in f["terms"]],
        "term_names": f["term_names"],
        "coefficients": f["coef"].tolist(),
        "support": f["support"].astype(int).tolist(),
        "dt": f["dt"], "time_unit": f["time_unit"],
        "status": st.as_dict(),
    })


def save(model: SINDy, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(to_dict(model), indent=1))
    return path


def _term(t):
    if isinstance(t[0], str):
        return tuple(tuple(v) if isinstance(v, list) else v for v in t)
    return tuple(int(v) for v in t)


def from_dict(doc: dict, library=None, differentiation=None) -> SINDy:
    """Rebuild a fitted model. A custom/callable library or a custom smoother cannot be stored as
    JSON; pass the same object back via `library=` / `differentiation=` (no silent substitute)."""
    if doc.get("format") != FORMAT:
        raise ValueError("not a sindy model document")
    if doc.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version {doc.get('format_version')} "
                         f"(this package reads {FORMAT_VERSION})")
    lib = library if library is not None else _lib.from_params(doc["library"])
    opt = _opt.from_params(doc["optimizer"])
    if differentiation is not None:
        dif = differentiation
    else:
        try:
            dif = _diff.from_params(doc["differentiation"])
        except ValueError as e:
            raise ValueError(f"cannot restore the differentiation method {doc['differentiation']}: "
                             f"{e}; pass the original object as load(..., differentiation=...)") from e
    m = SINDy(lib, opt, dif)
    names = list(doc["feature_names"])
    terms = [_term(t) for t in doc["terms"]]
    if lib.terms(len(names)) != terms:
        raise ValueError("library terms do not match the saved term list (order or content)")
    s = doc["status"]["solver"]
    solver = _opt.SolverStatus(s["state"], s["iterations"], s["message"], tuple(s["rank"]),
                               tuple(s["n_columns"]), tuple(float(c) for c in s["cond"]),
                               tuple(tuple(v) for v in s["near_threshold"]),
                               None if s["column_scale"] is None else tuple(s["column_scale"]),
                               tuple(float(v) for v in s.get("objective", [])),
                               tuple(s.get("solve_method", [])))
    st = doc["status"]
    status = FitStatus(solver, st["n_samples"], st["n_dropped"], st["n_trajectories"],
                       st["derivatives_supplied"], st["regressed_on_smoothed"])
    coef = np.array(doc["coefficients"], dtype=np.float64)
    support = np.array(doc["support"], dtype=bool)
    if coef.shape != (len(terms), len(names)) or support.shape != coef.shape:
        raise ValueError(f"coefficients {coef.shape} / support {support.shape} do not match "
                         f"(n_terms, n_states) = {(len(terms), len(names))}")
    m._fit = {"coef": coef,
              "support": support, "feature_names": names,
              "terms": terms, "term_names": lib.names(names), "dt": doc["dt"],
              "time_unit": doc["time_unit"], "status": status, "n_state": len(names)}
    return m


def load(path, library=None, differentiation=None) -> SINDy:
    return from_dict(json.loads(Path(path).read_text()), library=library,
                     differentiation=differentiation)
