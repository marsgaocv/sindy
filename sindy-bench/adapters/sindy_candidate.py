"""Candidate adapter: the native `sindy` package (src/sindy), sindy-bench adapter contract v1.

Same contract and the same timing loop as adapters/pysindy_ref.py, so the differential runner
compares the two implementations case by case on identical serialized inputs.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from harness.worker_io import main  # noqa: E402

import sindy  # noqa: E402


def _library(L):
    t = L["type"]
    if t == "polynomial":
        return sindy.Polynomial(L["degree"], include_bias=L.get("include_bias", True))
    if t == "fourier":
        return sindy.Fourier(L.get("n_frequencies", 1))
    if t == "polynomial+fourier":
        return sindy.Polynomial(L["degree"], include_bias=L.get("include_bias", True)) + \
            sindy.Fourier(L.get("n_frequencies", 1))
    if t == "polynomial+tensor":                 # M4: Polynomial(d) + prod_k Poly(d_k) on inputs_k
        fs = [sindy.Polynomial(f["degree"], include_bias=False).on(f["inputs"])
              for f in L["factors"]]
        prod = fs[0]
        for f in fs[1:]:
            prod = prod * f
        return sindy.Polynomial(L["degree"], include_bias=L.get("include_bias", True)) + prod
    raise NotImplementedError(f"library {t} (PDE libraries are M5)")


def _optimizer(o):
    if o["type"] == "stlsq":
        return sindy.STLSQ(threshold=o["threshold"], alpha=o.get("alpha", 0.05),
                           max_iter=o.get("max_iter", 20),
                           normalize_columns=o.get("normalize_columns", False))
    if o["type"] == "sr3":
        return sindy.SR3(lam=o["threshold"], regularizer=o.get("regularizer", "L0").lower(),
                         nu=o.get("nu", 1.0), max_iter=o.get("max_iter", 30),
                         tol=o.get("tol", 1e-5))
    if o["type"] == "lasso":
        return sindy.Lasso(alpha=o["alpha"], max_iter=o.get("max_iter", 1000),
                           tol=o.get("tol", 1e-4), unbias=o.get("unbias", False),
                           normalize_columns=o.get("normalize_columns", False))
    raise NotImplementedError(f"optimizer {o['type']}")


def _differentiation(d):
    kind = d.get("type", "finite_difference")
    if kind == "finite_difference":
        return sindy.FiniteDifference(order=d.get("order", 2), boundary=d.get("boundary", "one_sided"))
    if kind == "smoothed_finite_difference":
        return sindy.SmoothedFiniteDifference(order=d.get("order", 2),
                                              window_length=d.get("window_length", 11),
                                              polyorder=d.get("polyorder", 3))
    raise NotImplementedError(f"differentiation {kind}")


def _canon_term(t, d):
    """native term -> canonical (exponents over all d inputs, or [sin|cos, k, i])."""
    if isinstance(t[0], str) and t[0] in ("sin", "cos"):
        return [t[0], int(t[1]), int(t[2])]
    if isinstance(t[0], str) and t[0] == "on":
        sub = _canon_term(t[2], len(t[1]))
        e = [0] * d
        for j, k in enumerate(t[1]):
            e[k] += sub[j]
        return e
    if isinstance(t[0], str) and t[0] == "tensor":
        parts = [_canon_term(p, d) for p in t[1:]]
        return [sum(v) for v in zip(*parts)]
    if isinstance(t[0], str):
        raise NotImplementedError(f"term {t!r}")
    return [int(v) for v in t]


def _spline(t, u):
    """the same cubic control interpolant on both sides (adapters/pysindy_ref.py)."""
    from scipy.interpolate import make_interp_spline
    s = make_interp_spline(t, u, k=3)
    return lambda tt: np.asarray(s(tt), dtype=np.float64)


def run_case(inp):
    spec = inp["spec"]
    if spec["kind"] not in ("ode", "map"):
        raise NotImplementedError("PDE cases are M5 (FEATURE_MATRIX PDE-*)")
    m = spec["method"]
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    t = fit["t"]
    xs = [x.astype(np.float64) for x in fit["x_train"]]
    us = [u.astype(np.float64) for u in fit["u_train"]] if "u_train" in fit.files else None
    mode = m.get("mode", "shared")
    one = len(xs) == 1 and mode == "shared"
    if spec["kind"] == "map":
        kw = {}
    elif "t_train" in fit.files:                          # irregular per-trajectory grids
        kw = {"t": fit["t_train"][0] if one else list(fit["t_train"])}
    else:
        kw = {"dt": float(t[1] - t[0])}
    if us is not None:
        kw["u"] = us[0] if one else us
    if mode != "shared":
        kw["mode"] = mode
    timing = spec.get("timing") or {}
    warm, reps = int(timing.get("warmups", 0)), int(timing.get("repeats", 1))
    fit_times = []
    for i in range(warm + reps):
        if spec["kind"] == "map":
            model = sindy.DiscreteSINDy(_library(m["library"]), _optimizer(m["optimizer"]))
        else:
            model = sindy.SINDy(_library(m["library"]), _optimizer(m["optimizer"]),
                                _differentiation(m.get("differentiation", {})))
        t0 = time.perf_counter()
        model.fit(xs[0] if one else xs, **kw)
        if i >= warm:
            fit_times.append(time.perf_counter() - t0)
    n_in = xs[0].shape[1] + (us[0].shape[1] if us is not None else 0)
    coef = np.asarray(model.coefficients)
    if coef.ndim == 3:                                    # (B, P, D) -> (P, B*D), block-major
        coef = np.concatenate(list(coef), axis=1)
    out = {"coef": coef, "terms_json": np.array(json.dumps(
        [_canon_term(tm, n_in) for tm in model.terms])),
        "feature_names_json": np.array(json.dumps(model.term_names))}
    timings = {"fit_s_median": float(np.median(fit_times)), "fit_s_all": fit_times,
               "fit_repeats": reps, "fit_warmups": warm}
    tr = {} if mode == "shared" else {"trajectory": 0}    # per-trajectory models: member 0
    t0 = time.perf_counter()
    if spec["kind"] == "map":
        out["deriv_pred"] = np.stack([model.predict_next(xq, **tr) for xq in query["x_query"]])
    else:
        uq = query["u_query"] if "u_query" in query.files else [None] * len(query["x_query"])
        out["deriv_pred"] = np.stack([model.predict_derivative(xq, u=u, **tr)
                                      for xq, u in zip(query["x_query"], uq)])
    timings["predict_s"] = time.perf_counter() - t0
    st = model.status
    extra = {"solver": st.solver.as_dict() if st.solver is not None else
             [s.as_dict() for s in st.solvers], "n_features": len(model.terms)}
    if spec["task"] in ("forecasting", "discovery", "timing"):
        sim = dict(m.get("simulate", {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12}))
        tf = query["t_forecast"]
        fc, fails = [], 0
        t0 = time.perf_counter()
        for j, x0 in enumerate(query["x0"]):
            if spec["kind"] == "map":
                f = model.forecast(x0, steps=len(tf) - 1, include_initial=True, **tr)
            else:
                uk = {"u": _spline(tf, query["u_forecast"][j])} if us is not None else {}
                f = model.forecast(x0, t=tf, include_initial=True, **uk, **tr, **sim)
            fails += int(not f.status.ok)
            fc.append(f.states)
        timings["simulate_s"] = time.perf_counter() - t0
        out["forecast"] = np.stack(fc)
        extra["simulate_failed"] = fails
    np.savez(spec["output_path"], **out)
    return {"metrics": {}, "timings": timings, "extra": extra,
            "artifacts": {"output": spec["output_path"]}}


if __name__ == "__main__":
    main(run_case, modules=["sindy", "numpy", "scipy"])
