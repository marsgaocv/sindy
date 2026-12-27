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


def _term_json(t):
    return [t[0], int(t[1]), int(t[2])] if isinstance(t[0], str) else [int(v) for v in t]


def run_case(inp):
    spec = inp["spec"]
    if spec["kind"] != "ode":
        raise NotImplementedError("PDE cases are M5 (FEATURE_MATRIX PDE-*)")
    m = spec["method"]
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    t = fit["t"]
    xs = [x.astype(np.float64) for x in fit["x_train"]]
    dt = float(t[1] - t[0])
    timing = spec.get("timing") or {}
    warm, reps = int(timing.get("warmups", 0)), int(timing.get("repeats", 1))
    fit_times = []
    for i in range(warm + reps):
        model = sindy.SINDy(_library(m["library"]), _optimizer(m["optimizer"]),
                            _differentiation(m.get("differentiation", {})))
        t0 = time.perf_counter()
        model.fit(xs if len(xs) > 1 else xs[0], dt=dt)
        if i >= warm:
            fit_times.append(time.perf_counter() - t0)
    out = {"coef": model.coefficients, "terms_json": np.array(json.dumps(
        [_term_json(tm) for tm in model.terms])),
        "feature_names_json": np.array(json.dumps(model.term_names))}
    timings = {"fit_s_median": float(np.median(fit_times)), "fit_s_all": fit_times,
               "fit_repeats": reps, "fit_warmups": warm}
    t0 = time.perf_counter()
    out["deriv_pred"] = np.stack([model.predict_derivative(xq) for xq in query["x_query"]])
    timings["predict_s"] = time.perf_counter() - t0
    st = model.status
    extra = {"solver": st.solver.as_dict(), "n_features": len(model.terms)}
    if spec["task"] in ("forecasting", "discovery", "timing"):
        sim = dict(m.get("simulate", {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12}))
        tf = query["t_forecast"]
        fc, fails = [], 0
        t0 = time.perf_counter()
        for x0 in query["x0"]:
            f = model.forecast(x0, t=tf, include_initial=True, **sim)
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
