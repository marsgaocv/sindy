"""API v2 copy of sindy_candidate.py (M8b, D-0039): the same benchmark calls written with the
v2 public API, for the bitwise identity gate against the frozen M7 baselines.

Candidate adapter: the native `sindy` package (src/sindy), sindy-bench adapter contract v1.

Same contract and the same timing loop as adapters/pysindy_ref.py, so the differential runner
compares the two implementations case by case on identical serialized inputs.

M7 options (SINDy-Bench panel, docs/bench/SINDY_BENCH_PROTOCOL.md §4), both absent by default so
the default behaviour is unchanged:
  method.fit_data: "train+valid"  fit on the training and validation trajectories together
                   (default "train": the training trajectories only, as since M1);
  method.select: {...}            validation-selected setting: sindy.fit(train, tune=True,
                   validation=valid, objective=..., refit=True) with the registered search space
                   (select_kwargs); the selection pool's training fits are saved for the
                   evaluator-only oracle diagnostic (pool_coef, pool_chosen).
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
sys.path.insert(0, str(ROOT / "sindy-bench"))
from harness.worker_io import main  # noqa: E402
from sindy_bench import variants  # noqa: E402

import sindy  # noqa: E402


def _library(L, n_state=None, n_u=0):
    t = L["type"]
    if t == "parameterized":                     # M5c: SINDy-CP (LIB-17); parameters = controls
        f, q = L["feature"], L["parameter"]
        return sindy.libraries.parameterized(
            sindy.Polynomial(f["degree"], include_bias=f.get("include_bias", True)),
            sindy.Polynomial(q["degree"], include_bias=q.get("include_bias", True)), n_state, n_u)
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


def _optimizer(o, terms=None, n_out=None):
    """`terms` (canonical) and `n_out` are needed by the M5c variant specs only."""
    if o["type"] == "ensemble":                  # M5c (ENS-01..03)
        return sindy.Ensemble(_optimizer(o["base"], terms, n_out),
                              bagging=o.get("bagging", True),
                              library_ensemble=o.get("library_ensemble", False),
                              n_models=o["n_models"], n_subset=o.get("n_subset"),
                              with_replacement=o.get("replace", True),
                              n_candidates_to_drop=o.get("n_candidates_to_drop", 1),
                              aggregator=o.get("aggregator", "median"), seed=o["seed"])
    if o["type"] == "constrained_sr3":           # M5c (OPT-17)
        c, d = variants.constraint_matrix(o["constraints"], terms, n_out)
        order = o.get("order", "feature")
        return sindy.ConstrainedSR3(
            lam=o["threshold"], regularizer=o.get("regularizer", "L0").lower(),
            nu=o.get("nu", 1.0), max_iter=o.get("max_iter", 30), tol=o.get("tol", 1e-5),
            constraint_lhs=c if order == "feature" else variants.to_target_order(c, len(terms)),
            constraint_rhs=d, constraint_order=order,
            project_output=o.get("project_output", True))
    if o["type"] == "stlsq":
        kw = {}
        if "sparse_ind" in o:                    # M5c (OPT-10)
            kw = {"sparse_ind": variants.sparse_columns(o["sparse_ind"], terms),
                  "unbias": o.get("unbias", True)}
        return sindy.STLSQ(threshold=o["threshold"], alpha=o.get("alpha", 0.05),
                           max_iter=o.get("max_iter", 20),
                           normalize_columns=o.get("normalize_columns", False), **kw)
    if o["type"] == "sr3":
        kw = {}
        if "weights" in o:                       # M5c (OPT-13)
            kw = {"weights": variants.term_weights(o["weights"], terms, n_out)}
        return sindy.SR3(lam=o["threshold"], regularizer=o.get("regularizer", "L0").lower(),
                         nu=o.get("nu", 1.0), max_iter=o.get("max_iter", 30),
                         tol=o.get("tol", 1e-5), **kw)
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


def _pde_library(m):
    """M5b: strong (PDELibrary) or weak (WeakPDELibrary) form with the same term set."""
    L = m["library"]
    kw = dict(function_library=sindy.Polynomial(L["degree"], include_bias=False),
              derivative_order=L["derivative_order"], include_bias=L.get("include_bias", True),
              include_interaction=L.get("include_interaction", True),
              method=L.get("space_method", "finite_difference"), order=L.get("space_order", 2))
    if m["form"] == "strong":
        return sindy.PDELibrary(**kw)
    if m["form"] == "weak":
        w = m["weak"]
        return sindy.WeakPDELibrary(**kw, n_windows=w["n_windows"], window=tuple(w["window"]),
                                    p=w["p"], seed=w.get("seed", 0))
    raise NotImplementedError(f"PDE form {m['form']}")


def _canon_pde_term(t, d):
    """("pde", f, (alpha, c)) -> ["pde", exponents over d channels, alpha, c] (c=-1: none)."""
    _, f, dc = t
    fe = [0] * d if f is None else [int(v) for v in f]
    return ["pde", fe, [] if dc is None else [int(v) for v in dc[0]],
            -1 if dc is None else int(dc[1])]


def run_pde(inp):
    import resource
    import tracemalloc
    spec = inp["spec"]
    m = spec["method"]
    if m.get("select") is not None:                      # M7: the package's own refusal
        f = np.load(spec["fit_path"])
        g = sindy.Grid(*[f[f"grid_{k}"] for k in range(int(spec["space_dims"]))],
                       periodic=[bool(v) for v in f["periodic"]])
        sindy.fit(f["x_train"][0], float(f["t"][1] - f["t"][0]), grid=g, autotune=True,
                  library=_pde_library(m))
        raise RuntimeError("tune=True unexpectedly accepted a PDE field")
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    ndim = int(spec["space_dims"])
    grid = sindy.Grid(*[fit[f"grid_{k}"] for k in range(ndim)],
                      periodic=[bool(v) for v in fit["periodic"]])
    t = fit["t"]
    xs = fit["x_train"].astype(np.float64)
    mode = m.get("mode", "shared")
    one = xs.shape[0] == 1 and mode == "shared"
    data = xs[0] if one else xs
    kw = {"dt": float(t[1] - t[0]), "grid": grid}
    if mode != "shared":
        kw["mode"] = mode

    def make():
        return sindy.SINDy(_pde_library(m), _optimizer(m["optimizer"]),
                           _differentiation(m.get("differentiation", {})))
    timing = spec.get("timing") or {}
    warm, reps = int(timing.get("warmups", 0)), int(timing.get("repeats", 1))
    fit_times = []
    for i in range(warm + reps):
        model = make()
        t0 = time.perf_counter()
        model.fit(data, **kw)
        if i >= warm:
            fit_times.append(time.perf_counter() - t0)
    tracemalloc.start()                                   # one extra, untimed fit
    make().fit(data, **kw)
    alloc_peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    coef = np.asarray(model.coefficients())
    if coef.ndim == 3:                                    # (B, P, D) -> (P, B*D), block-major
        coef = np.concatenate(list(coef), axis=1)
    d = xs.shape[-1]
    out = {"coef": coef,
           "terms_json": np.array(json.dumps([_canon_pde_term(tm, d) for tm in model.terms])),
           "feature_names_json": np.array(json.dumps(model.term_names))}
    t0 = time.perf_counter()
    xq = query["x_query"]
    if model.coefficients().ndim == 3:
        out["deriv_pred"] = np.asarray(model.predict_derivative(xq))
    else:
        out["deriv_pred"] = np.stack([model.predict_derivative(f) for f in xq])
    timings = {"fit_s_median": float(np.median(fit_times)), "fit_s_all": fit_times,
               "fit_repeats": reps, "fit_warmups": warm,
               "predict_s": time.perf_counter() - t0}
    st = model.status
    info = model.field_info
    extra = {"solver": [s.as_dict() for s in (st.solvers or (st.solver,))],
             "n_features": len(model.terms), "term_names": model.term_names,
             "form": info["form"], "n_rows": info["n_rows"],
             "forecast": "not supported: PDE forecasts (method of lines) are not implemented"}
    if info["weak"]:
        w0 = info["weak"][0]
        extra["weak"] = {k: w0[k] for k in ("n_windows", "window_points", "window_extent", "p",
                                            "seed", "test_function", "quadrature", "term_forms")}
    np.savez(spec["output_path"], **out)
    return {"metrics": {"peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                        "fit_alloc_peak_mb": alloc_peak / 2 ** 20},
            "timings": timings, "extra": extra, "artifacts": {"output": spec["output_path"]}}


SELECT_KEYS = ("budget", "horizons", "n_thresholds", "n_bootstrap", "seed", "rule", "tolerance",
               "alphas")


def select_kwargs(sel, m, task):
    """Registered search space of the validation-selected setting -> sindy.fit(tune=True)
    keyword arguments. objective: sel["objective"], else the case task ("forecasting" ->
    "forecasting", otherwise "discovery"). degrees: "case" (default) fixes the polynomial degree
    to the case library's, so the library specification (correct / missing-term) is a case
    attribute that tuning cannot change; a list gives an explicit degree axis; "package" uses
    the production default axis (1, 2, 3). Every other key is passed through (SELECT_KEYS);
    omitted keys take the production defaults (budget 200 candidate fits, horizons 10/25/50,
    10 data-scaled thresholds, 4 differentiations, 8 bootstrap refits, refit=True)."""
    unknown = set(sel) - set(SELECT_KEYS) - {"objective", "degrees", "refit"}
    if unknown:
        raise ValueError(f"unknown select keys {sorted(unknown)}")
    kw = {k: sel[k] for k in SELECT_KEYS if k in sel}
    kw["objective"] = sel.get("objective") or ("forecasting" if task == "forecasting"
                                               else "discovery")
    kw["refit"] = bool(sel.get("refit", True))
    deg = sel.get("degrees", "case")
    if deg == "case":
        if m["library"]["type"] == "polynomial":
            kw["degrees"] = [int(m["library"]["degree"])]
    elif deg != "package":
        kw["degrees"] = [int(g) for g in deg]
    return kw


def _tuned(sel, spec, fit, xs, us, one, kw, lib_terms, n_u):
    """sindy.fit(..., tune=True) on the training trajectories with the validation trajectories
    as explicit validation data (the same split information every setting receives)."""
    m = spec["method"]
    if spec["kind"] == "map":
        raise NotImplementedError("validation-selected setting: sindy.select.tune has no "
                                  "discrete-time (DiscreteSINDy) path")
    if "t_train" in fit.files:
        raise NotImplementedError("validation-selected setting is registered for regular "
                                  "sampling only")
    xv = [x.astype(np.float64) for x in fit["x_valid"]]
    xv = xv[0] if len(xv) == 1 else xv
    if us is not None:
        uv = [u.astype(np.float64) for u in fit["u_valid"]]
        val = {"x": xv, "u": uv[0] if len(uv) == 1 else uv}
    else:
        val = xv
    lib = _library(m["library"], xs[0].shape[1], n_u)
    opt = _optimizer(m["optimizer"], lib_terms, xs[0].shape[1])
    return sindy.select.tune(xs[0] if one else xs, validation=val, library=lib, optimizer=opt,
                     differentiation=_differentiation(m.get("differentiation", {})),
                     **select_kwargs(sel, m, spec["task"]), **kw)


def _selection_record(model, out):
    """Compact selection record for extra; the pool's training coefficients (fold 0) go to
    output.npz for the evaluator-only oracle when every candidate has the model's terms."""
    r = model.selection
    d = r.as_dict()
    rec = {k: d[k] for k in ("objective", "criterion", "rule", "chosen", "chosen_config",
                             "n_fits", "wall_time", "fallback", "settings")}
    rec.update({"n_pool": len(r.pool), "n_failures": len(r.failures),
                "warnings": [str(w)[:200] for w in r.warnings][:20]})
    P, D = np.asarray(model.coefficients()).shape[-2:]
    pool = []
    for c in r.coefficients:
        a = np.asarray(c[0], dtype=np.float64) if c and c[0] is not None else None
        pool.append(a if a is not None and a.shape == (P, D) else None)

    def lib(c):
        return json.dumps(c.get("library"), sort_keys=True, default=str)
    same = bool(pool) and r.chosen is not None and all(lib(c) == lib(r.pool[0]) for c in r.pool)
    if same:
        out["pool_coef"] = np.stack([np.full((P, D), np.nan) if a is None else a for a in pool])
        out["pool_chosen"] = np.array(int(r.chosen))
    rec["pool_saved"] = same
    return rec


def run_case(inp):
    spec = inp["spec"]
    if spec["kind"] == "pde":                             # M5b
        return run_pde(inp)
    if spec["kind"] not in ("ode", "map"):
        raise NotImplementedError("PDE cases are M5 (FEATURE_MATRIX PDE-*)")
    m = spec["method"]
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    t = fit["t"]
    xs = [x.astype(np.float64) for x in fit["x_train"]]
    us = [u.astype(np.float64) for u in fit["u_train"]] if "u_train" in fit.files else None
    sel = m.get("select")
    if m.get("fit_data", "train") != "train":        # M7 option (module docstring)
        if m["fit_data"] != "train+valid" or sel is not None or "t_train" in fit.files:
            raise ValueError(f"fit_data {m['fit_data']!r} is only defined as 'train+valid' for "
                             "the default (untuned) setting on regular grids")
        xs = xs + [x.astype(np.float64) for x in fit["x_valid"]]
        if us is not None:
            us = us + [u.astype(np.float64) for u in fit["u_valid"]]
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
    n_in = xs[0].shape[1] + (us[0].shape[1] if us is not None else 0)
    n_u = n_in - xs[0].shape[1]
    lib_terms = [_canon_term(tm, n_in)
                 for tm in _library(m["library"], xs[0].shape[1], n_u).terms(n_in)]

    def make():
        lib = _library(m["library"], xs[0].shape[1], n_u)
        o = _optimizer(m["optimizer"], lib_terms, xs[0].shape[1])
        if spec["kind"] == "map":
            return sindy.model.DiscreteSINDy(lib, o)
        return sindy.SINDy(lib, o, _differentiation(m.get("differentiation", {})))
    fit_times = []
    for i in range(warm + reps):
        if sel is None:
            model = make()
            t0 = time.perf_counter()
            model.fit(xs[0] if one else xs, **kw)
        else:                                             # M7: validation-selected setting
            t0 = time.perf_counter()
            model = _tuned(sel, spec, fit, xs, us, one, kw, lib_terms, n_u)
        if i >= warm:
            fit_times.append(time.perf_counter() - t0)
    metrics = {}
    if timing.get("memory") and sel is None:              # M5c opt-in: one extra untimed fit
        import resource
        import tracemalloc
        tracemalloc.start()
        make().fit(xs[0] if one else xs, **kw)
        metrics["fit_alloc_peak_mb"] = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
        metrics["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    coef = np.asarray(model.coefficients())
    if coef.ndim == 3:                                    # (B, P, D) -> (P, B*D), block-major
        coef = np.concatenate(list(coef), axis=1)
    out = {"coef": coef, "terms_json": np.array(json.dumps(
        [_canon_term(tm, n_in) for tm in model.terms])),
        "feature_names_json": np.array(json.dumps(model.term_names))}
    if model.ensemble is not None:                        # M5c: every model (n_models, P, D)
        out["coef_list"] = model.ensemble["coef_list"]
        out["inclusion"] = model.ensemble["inclusion"]
    timings = {"fit_s_median": float(np.median(fit_times)), "fit_s_all": fit_times,
               "fit_repeats": reps, "fit_warmups": warm}
    sel_extra = None
    if sel is not None:
        sel_extra = _selection_record(model, out)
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
    if sel_extra is not None:
        extra["selection"] = sel_extra
    if spec["task"] in ("forecasting", "discovery", "timing"):
        sim = dict(m.get("simulate", {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12}))
        tf = query["t_forecast"]
        fc, fails = [], 0
        t0 = time.perf_counter()
        for j, x0 in enumerate(query["x0"]):
            mm = model[tr["trajectory"]] if tr else model
            if spec["kind"] == "map":
                f = mm.simulate(x0, steps=len(tf) - 1)
            else:
                uk = {"u": _spline(tf, query["u_forecast"][j])} if us is not None else {}
                f = mm.simulate(x0, tf, **uk, **sim)
            fails += int(not f.status.ok)
            fc.append(f.states)
        timings["simulate_s"] = time.perf_counter() - t0
        out["forecast"] = np.stack(fc)
        extra["simulate_failed"] = fails
    np.savez(spec["output_path"], **out)
    return {"metrics": metrics, "timings": timings, "extra": extra,
            "artifacts": {"output": spec["output_path"]}}


if __name__ == "__main__":
    main(run_case, modules=["sindy", "numpy", "scipy"])
