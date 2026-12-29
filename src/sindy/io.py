"""Versioned model serialization (CONTRACTS C8, PR-17): one JSON document.

Floats are written with Python's shortest round-trip repr, so coefficients reload bit-exactly.
Libraries holding user functions (Custom, FunctionLibrary) store their configuration only and
must be passed back as `library=` when loading.
Format version 2 (M4) adds the model kind (continuous/discrete), trajectory mode, per-trajectory
coefficients (B, P, D), controls, per-trajectory sampling and all solver statuses. Version 1
documents (M3) are still read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import differentiation as _diff
from . import libraries as _lib
from . import optimizers as _opt
from .model import DiscreteSINDy, FitStatus, SINDy

FORMAT = "sindy-model"
FORMAT_VERSION = 2
READABLE = (1, 2)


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
    if not hasattr(model, "_get"):     # re-review N-2: HistoryModel, DirectForecaster, baselines
        from ._validate import unsupported
        raise unsupported("PR-17", f"saving a {type(model).__name__} (only SINDy models are "
                          "serialized; refit from the recorded configuration)")
    f = model._get("coef") is not None and model._fit
    if f.get("grid") is not None:
        from ._validate import unsupported
        raise unsupported("PDE/PR-17", "saving a model fitted on PDE fields (grid metadata and "
                          "PDE libraries are not serialized yet)")
    st = f["status"]
    return _jsonable({
        "format": FORMAT, "format_version": FORMAT_VERSION,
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
    })


def save(model, path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(to_dict(model), indent=1))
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
    lib = library if library is not None else _lib.from_params(doc["library"])
    opt = _opt.from_params(doc["optimizer"])
    if kind == "discrete":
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
    if lib.terms(len(names) + len(cnames)) != terms:
        raise ValueError("library terms do not match the saved term list (order or content)")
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
              "control_names": cnames, "terms": terms, "term_names": lib.names(disp),
              "dt": doc["dt"], "time_unit": doc["time_unit"], "status": status,
              "n_state": len(names), "n_control": len(cnames),
              "mode": doc.get("mode", "shared")}
    e = doc.get("ends")
    if e is not None:
        m._fit["ends"] = {"x": [np.array(v, dtype=np.float64).reshape(-1, len(names))
                                for v in e["x"]],
                          "t": [float(v) for v in e["t"]], "multi": bool(e["multi"])}
    return m


def load(path, library=None, differentiation=None):
    return from_dict(json.loads(Path(path).read_text()), library=library,
                     differentiation=differentiation)
