"""Reference adapter: pinned upstream PySINDy, used ONLY as an external comparison point.

Contract (sindy-bench adapter v1): read spec.json paths -> fit on fit.npz -> write output.npz with
  coef       (P, D) canonical convention (features x outputs), original physical units
  terms_json JSON list of canonical term descriptors (exponent lists, or ["pde", a, k])
  deriv_pred (B, T, [X,] D) predicted time derivative on query states (if task needs it)
  forecast   (B, T, [X,] D) state forecast from x0 on t_forecast, including t0 (if supported)
and report timings and diagnostics. Runs in the `sindy-ref` environment only.
"""
from __future__ import annotations

import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.worker_io import main  # noqa: E402
from sindy_bench import variants  # noqa: E402

import pysindy as ps  # noqa: E402

_PDE_NAME = re.compile(r"^(?:x0(?:\^(\d+))?)?(?:x0_(1+))?$")


def _library(spec_lib, x_grid=None, n_state=None, n_u=0):
    t = spec_lib["type"]
    if t == "parameterized":                     # M5c: SINDy-CP (LIB-17)
        f, q = spec_lib["feature"], spec_lib["parameter"]
        return ps.ParameterizedLibrary(
            feature_library=ps.PolynomialLibrary(degree=f["degree"],
                                                 include_bias=f.get("include_bias", True)),
            parameter_library=ps.PolynomialLibrary(degree=q["degree"],
                                                   include_bias=q.get("include_bias", True)),
            num_features=n_state, num_parameters=n_u)
    if t == "polynomial":
        return ps.PolynomialLibrary(degree=spec_lib["degree"],
                                    include_bias=spec_lib.get("include_bias", True))
    if t == "fourier":
        return ps.FourierLibrary(n_frequencies=spec_lib.get("n_frequencies", 1))
    if t == "polynomial+fourier":
        return (ps.PolynomialLibrary(degree=spec_lib["degree"],
                                     include_bias=spec_lib.get("include_bias", True))
                + ps.FourierLibrary(n_frequencies=spec_lib.get("n_frequencies", 1)))
    if t == "polynomial+tensor":                 # M4: matches the candidate's Polynomial + Tensor
        facs = spec_lib["factors"]
        ten = ps.TensoredLibrary([ps.PolynomialLibrary(degree=f["degree"], include_bias=False)
                                  for f in facs],
                                 inputs_per_library=[list(f["inputs"]) for f in facs])
        return ps.PolynomialLibrary(degree=spec_lib["degree"],
                                    include_bias=spec_lib.get("include_bias", True)) + ten
    if t == "pde":
        return ps.PDELibrary(
            function_library=ps.PolynomialLibrary(degree=spec_lib["degree"], include_bias=False),
            derivative_order=spec_lib["derivative_order"], spatial_grid=x_grid,
            include_bias=spec_lib.get("include_bias", True), is_uniform=True)
    raise NotImplementedError(f"library {t}")


def _optimizer(o, terms=None, n_out=None):
    """`terms` (canonical, the library's column order) and `n_out` serve the M5c specs only."""
    if o["type"] == "ensemble":                  # M5c (ENS-01..03); global RNG seeded per fit
        agg = {"median": None, "mean": lambda c: np.mean(c, axis=0)}[o.get("aggregator",
                                                                           "median")]
        return ps.EnsembleOptimizer(_optimizer(o["base"], terms, n_out),
                                    bagging=o.get("bagging", True),
                                    library_ensemble=o.get("library_ensemble", False),
                                    n_models=o["n_models"], n_subset=o.get("n_subset"),
                                    replace=o.get("replace", True),
                                    n_candidates_to_drop=o.get("n_candidates_to_drop", 1),
                                    ensemble_aggregator=agg)
    if o["type"] == "constrained_sr3":           # M5c (OPT-17), equality constraints only
        c, d = variants.constraint_matrix(o["constraints"], terms, n_out)
        order = o.get("order", "feature")
        return ps.ConstrainedSR3(
            reg_weight_lam=o["threshold"], regularizer=o.get("regularizer", "L0"),
            relax_coeff_nu=o.get("nu", 1.0), max_iter=o.get("max_iter", 30),
            tol=o.get("tol", 1e-5),
            constraint_lhs=c if order == "feature" else variants.to_target_order(c, len(terms)),
            constraint_rhs=d, constraint_order=order, equality_constraints=True)
    if o["type"] == "stlsq":
        kw = {}
        if "sparse_ind" in o:                    # M5c (OPT-10)
            kw = {"sparse_ind": variants.sparse_columns(o["sparse_ind"], terms),
                  "unbias": o.get("unbias", True)}
        return ps.STLSQ(threshold=o["threshold"], alpha=o.get("alpha", 0.05),
                        max_iter=o.get("max_iter", 20),
                        normalize_columns=o.get("normalize_columns", False), **kw)
    if o["type"] == "sr3":
        lam = o["threshold"]
        if "weights" in o:                       # M5c (OPT-13): array (n_targets, n_features)
            lam = (o["threshold"] * variants.term_weights(o["weights"], terms, n_out)).T
        return ps.SR3(reg_weight_lam=lam, regularizer=o.get("regularizer", "L0"),
                      relax_coeff_nu=o.get("nu", 1.0), max_iter=o.get("max_iter", 30),
                      tol=o.get("tol", 1e-5))
    if o["type"] == "lasso":
        from sklearn.linear_model import Lasso
        return ps.WrappedOptimizer(Lasso(alpha=o["alpha"], fit_intercept=False,
                                         max_iter=o.get("max_iter", 1000), tol=o.get("tol", 1e-4)),
                                   unbias=o.get("unbias", False),
                                   normalize_columns=o.get("normalize_columns", False))
    raise NotImplementedError(f"optimizer {o['type']}")


def _differentiation(d):
    if d.get("type", "finite_difference") == "finite_difference":
        # axis=-2 is PySINDy's time axis for both (T, D) and (X, T, D) layouts. The class default
        # axis=0 silently differentiates along SPACE for PDE data (finding REF-0001, F-0007).
        return ps.FiniteDifference(order=d.get("order", 2), axis=-2,
                                   drop_endpoints=d.get("boundary", "one_sided") == "drop")
    if d["type"] == "smoothed_finite_difference":
        return ps.SmoothedFiniteDifference(
            order=d.get("order", 2), axis=-2,
            smoother_kws={"window_length": d.get("window_length", 11),
                          "polyorder": d.get("polyorder", 3)})
    raise NotImplementedError(f"differentiation {d['type']}")


def _terms(model, kind):
    names = model.get_feature_names()
    if kind == "ode" and not hasattr(model.feature_library, "powers_"):
        return [_parse_ode_name(n, model.n_features_in_) for n in names], names
    if kind == "ode":
        powers = model.feature_library.powers_
        terms = [list(map(int, row)) for row in powers]
        if len(terms) != len(names):
            raise RuntimeError("powers_/feature names length mismatch")
        return terms, names
    out = []
    for n in names:
        if n == "1":
            out.append(["pde", 0, 0])
            continue
        m = _PDE_NAME.match(n)
        if not m or not n:
            raise RuntimeError(f"cannot parse PDE feature name {n!r}")
        has_poly = n.startswith("x0") and not n.startswith("x0_")
        a = (int(m.group(1)) if m.group(1) else 1) if has_poly else 0
        k = len(m.group(2)) if m.group(2) else 0
        out.append(["pde", a, k])
    return out, names


_TRIG = re.compile(r"^(sin|cos)\((\d+) x(\d+)\)$")
_MONO = re.compile(r"^x(\d+)(?:\^(\d+))?$")


def _parse_ode_name(name, d):
    """PySINDy default names -> canonical term: "x0^2 x1" -> [2, 1]; "sin(1 x0)" -> ["sin", 1, 0]."""
    m = _TRIG.match(name)
    if m:
        return [m.group(1), int(m.group(2)), int(m.group(3))]
    e = [0] * d
    if name != "1":
        for tok in name.split(" "):
            if tok == "1":                       # tensored names, e.g. "1 x0" (M5c, LIB-17)
                continue
            mm = _MONO.match(tok)
            if not mm:
                raise RuntimeError(f"cannot parse ODE feature name {name!r}")
            e[int(mm.group(1))] += int(mm.group(2) or 1)
    return e


def _to_ref(x, kind):
    """canonical (T, D) / (T, X, D) -> PySINDy layout ((T, D) / (X, T, D))."""
    return x if kind in ("ode", "map") else np.ascontiguousarray(np.swapaxes(x, 0, 1))


def _from_ref(x, kind):
    return x if kind in ("ode", "map") else np.swapaxes(x, 0, 1)


def _spline(t, u):
    """the same cubic control interpolant as the candidate adapter."""
    from scipy.interpolate import make_interp_spline
    s = make_interp_spline(t, u, k=3)
    return lambda tt: np.asarray(s(tt), dtype=np.float64)


def _fit_ref(m, kind, xs, fit, us, dtype, x_grid, t):
    """One PySINDy fit; returns a list of fitted models (one per trajectory for the M4
    independent mode, which PySINDy lacks: matched by separate single-trajectory fits)."""
    mode = m.get("mode", "shared")
    names = [f"x{i}" for i in range(xs[0].shape[-1] + (us[0].shape[1] if us is not None else 0))]
    groups = [[i] for i in range(len(xs))] if mode == "independent" else [list(range(len(xs)))]
    if mode not in ("shared", "independent"):
        raise NotImplementedError(f"mode {mode} has no PySINDy counterpart")
    models = []
    for g in groups:
        xg = [xs[i] for i in g]
        if kind == "map":
            mdl = ps.DiscreteSINDy(feature_library=_library(m["library"]),
                                   optimizer=_optimizer(m["optimizer"]))
            mdl.fit(xg if len(xg) > 1 else xg[0], t=1)   # 2.1.0 requires t (unused for maps)
        else:
            mdl = ps.SINDy(feature_library=_library(m["library"], x_grid),
                           optimizer=_optimizer(m["optimizer"]),
                           differentiation_method=_differentiation(m.get("differentiation", {})))
            if "t_train" in fit.files:
                tt = [fit["t_train"][i] for i in g]
                tt = tt if len(tt) > 1 else tt[0]
            else:
                tt = float(t[1] - t[0])
            kw = {}
            if us is not None:
                ug = [us[i] for i in g]
                kw = {"u": ug if len(ug) > 1 else ug[0], "feature_names": names}
            mdl.fit(xg if len(xg) > 1 else xg[0], t=tt, **kw)
        models.append(mdl)
    return models


_PDE_DERIV = re.compile(r"x(\d+)_(\d+)$")


def _pde_canon(name, n_ch, n_ax):
    """PySINDy PDE feature name -> ["pde", exponents, alpha, c] (M5b canonical form): "1",
    "x0^2", "x0_11" (d^2/dx^2 of x0), "x0x0_1" (x0 times x0_1), "x0 x1x1_2"."""
    if name == "1":
        return ["pde", [0] * n_ch, [], -1]
    m = _PDE_DERIV.search(name)
    func = name[:m.start()] if m else name
    fe = _parse_ode_name(func.strip(), n_ch) if func.strip() else [0] * n_ch
    if not m:
        return ["pde", fe, [], -1]
    alpha = [m.group(2).count(str(k + 1)) for k in range(n_ax)]
    if sum(alpha) != len(m.group(2)):
        raise RuntimeError(f"cannot parse PDE feature name {name!r}")
    return ["pde", fe, alpha, int(m.group(1))]


def run_pde_ref(inp):
    """M5b PDE cases (1-D grids; shared and independent modes; strong and weak forms) on
    PySINDy 2.1.0. Layout (X, T, D). Strong: PDELibrary with periodic FiniteDifference spatial
    derivatives (diff_kwargs periodic=True, order 2) and FiniteDifference(order=2, axis=-2) in
    time. Weak: WeakPDELibrary on the (X, T) spatiotemporal grid with K windows of half-widths
    H_xt matched to the candidate's window size (H = w/2 grid steps), cells drawn from the
    global RNG seeded with the window seed (np.random.seed). Derivative-level predictions of a
    weak model use a strong PDELibrary with the same terms (PySINDy's weak predict returns
    weak-form features)."""
    import resource
    spec = inp["spec"]
    m = spec["method"]
    if spec["space_dims"] != 1:
        raise NotImplementedError("reference PDE comparison is preregistered for 1-D grids only")
    mode = m.get("mode", "shared")
    if mode not in ("shared", "independent"):
        raise NotImplementedError(f"mode {mode} has no PySINDy counterpart")
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    x, t = fit["grid_0"], fit["t"]
    if not bool(fit["periodic"][0]):
        raise NotImplementedError("only periodic 1-D grids are matched")
    dt = float(t[1] - t[0])
    L = m["library"]
    if L.get("space_method", "finite_difference") != "finite_difference":
        raise NotImplementedError("spectral spatial derivatives are not matched")
    xs = [np.ascontiguousarray(np.swapaxes(f, 0, 1)) for f in fit["x_train"]]    # (X, T, D)

    def strong_lib(grid=x):
        return ps.PDELibrary(
            function_library=ps.PolynomialLibrary(degree=L["degree"], include_bias=False),
            derivative_order=L["derivative_order"], spatial_grid=grid,
            include_bias=L.get("include_bias", True),
            include_interaction=L.get("include_interaction", True),
            differentiation_method=ps.FiniteDifference,
            diff_kwargs={"order": L.get("space_order", 2), "periodic": True})

    def weak_lib():
        w = m["weak"]
        X, T = np.meshgrid(x, t, indexing="ij")
        np.random.seed(int(w.get("seed", 0)))
        hx, ht = (w["window"][1] / 2) * (x[1] - x[0]), (w["window"][0] / 2) * dt
        return ps.WeakPDELibrary(
            function_library=ps.PolynomialLibrary(degree=L["degree"], include_bias=False),
            derivative_order=L["derivative_order"], spatiotemporal_grid=np.stack([X, T], -1),
            include_bias=L.get("include_bias", True),
            include_interaction=L.get("include_interaction", True),
            K=int(w["n_windows"]), H_xt=[hx, ht], p=int(w["p"]),
            differentiation_method=ps.FiniteDifference,
            diff_kwargs={"order": L.get("space_order", 2), "periodic": True})

    def fit_all():
        groups = [[i] for i in range(len(xs))] if mode == "independent" else [list(range(len(xs)))]
        models = []
        for g in groups:
            lib = strong_lib() if m["form"] == "strong" else weak_lib()
            mdl = ps.SINDy(feature_library=lib, optimizer=_optimizer(m["optimizer"]),
                           differentiation_method=_differentiation(m.get("differentiation", {})))
            xg = [xs[i] for i in g]
            mdl.fit(xg if len(xg) > 1 else xg[0], t=dt)
            models.append(mdl)
        return models
    timing = spec.get("timing") or {}
    warm, reps = int(timing.get("warmups", 0)), int(timing.get("repeats", 1))
    fit_times = []
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        for i in range(warm + reps):
            t0 = time.perf_counter()
            models = fit_all()
            if i >= warm:
                fit_times.append(time.perf_counter() - t0)
    n_ch = xs[0].shape[-1]
    names = models[0].get_feature_names()
    terms = [_pde_canon(n, n_ch, 1) for n in names]
    coef = np.concatenate([np.asarray(md.coefficients(), dtype=np.float64).T for md in models],
                          axis=1)
    out = {"coef": coef, "terms_json": np.array(json.dumps(terms)),
           "feature_names_json": np.array(json.dumps(names))}
    preds = []
    t0 = time.perf_counter()
    for b, xq in enumerate(query["x_query"]):
        md = models[b if mode == "independent" else 0]
        xr = np.ascontiguousarray(np.swapaxes(xq, 0, 1))
        if m["form"] == "strong":
            p = np.asarray(md.predict(xr))
        else:
            lib = strong_lib()
            th = np.asarray(lib.fit_transform(xr))
            if lib.get_feature_names() != names:
                raise RuntimeError("weak and strong PySINDy feature orders differ")
            p = th @ np.asarray(md.coefficients()).T
        preds.append(np.swapaxes(p, 0, 1))
    timings = {"fit_s_median": float(np.median(fit_times)), "fit_s_all": fit_times,
               "fit_repeats": reps, "fit_warmups": warm, "predict_s": time.perf_counter() - t0}
    out["deriv_pred"] = np.stack(preds).astype(np.float64)
    np.savez(spec["output_path"], **out)
    extra = {"warnings": sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in wlist}),
             "n_features": int(coef.shape[0]), "feature_names": names,
             "forecast": "unsupported: PySINDy 2.1.0 SINDy.simulate has no PDE path"}
    return {"metrics": {"peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0},
            "timings": timings, "extra": extra, "artifacts": {"output": spec["output_path"]}}


def run_variant_ref(inp):
    """M5c variant cases (method.variant: true; ODE, shared mode). Canonical terms are read
    from the fitted library before the optimizer is built (constraints, weights and sparse_ind
    are specified by term). PySINDy's STLSQ(sparse_ind) stores only the sparse columns in
    coef_; the full matrix is rebuilt from coef_ and optvar_non_sparse_, predictions are
    Θ(x)·Ξ, and forecasts are not attempted (SINDy.simulate uses the truncated coef_)."""
    import resource
    import tracemalloc
    spec = inp["spec"]
    m = spec["method"]
    if m.get("mode", "shared") != "shared":
        raise NotImplementedError("M5c reference cases are shared-mode only")
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    t = fit["t"]
    xs = [x.astype(np.float64) for x in fit["x_train"]]
    us = [u.astype(np.float64) for u in fit["u_train"]] if "u_train" in fit.files else None
    if m.get("fit_data", "train") != "train":                   # M7 option, absent by default
        if m["fit_data"] != "train+valid":
            raise ValueError(f"fit_data {m['fit_data']!r} is only defined as 'train+valid'")
        xs = xs + [x.astype(np.float64) for x in fit["x_valid"]]
        if us is not None:
            us = us + [u.astype(np.float64) for u in fit["u_valid"]]
    d, n_u = xs[0].shape[1], (us[0].shape[1] if us is not None else 0)
    names = [f"x{i}" for i in range(d + n_u)]
    z = np.hstack([xs[0], us[0]]) if us is not None else xs[0]
    lib0 = _library(m["library"], n_state=d, n_u=n_u).fit(z)
    terms = [_parse_ode_name(n, d + n_u) for n in lib0.get_feature_names(names)]
    o = m["optimizer"]
    seed = o.get("seed")

    def fit_once():
        mdl = ps.SINDy(feature_library=_library(m["library"], n_state=d, n_u=n_u),
                       optimizer=_optimizer(o, terms, d),
                       differentiation_method=_differentiation(m.get("differentiation", {})))
        kw = {"feature_names": names}
        if us is not None:
            kw["u"] = us if len(us) > 1 else us[0]
        if seed is not None:
            np.random.seed(seed)                  # upstream ensembles use the global RNG
        mdl.fit(xs if len(xs) > 1 else xs[0], t=float(t[1] - t[0]), **kw)
        return mdl
    timing = spec.get("timing") or {}
    warm, reps = int(timing.get("warmups", 0)), int(timing.get("repeats", 1))
    fit_times = []
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        for i in range(warm + reps):
            t0 = time.perf_counter()
            model = fit_once()
            if i >= warm:
                fit_times.append(time.perf_counter() - t0)
        metrics = {}
        if timing.get("memory"):
            tracemalloc.start()
            fit_once()
            metrics["fit_alloc_peak_mb"] = tracemalloc.get_traced_memory()[1] / 2 ** 20
            tracemalloc.stop()
    metrics["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    opt = model.optimizer
    sparse = getattr(opt, "sparse_ind", None) is not None
    if sparse:
        coef = np.zeros((len(terms), d))
        keep = np.setxor1d(opt.sparse_ind, range(len(terms)))
        coef[opt.sparse_ind] = np.asarray(opt.coef_).T
        coef[keep] = np.asarray(opt.optvar_non_sparse_).T
    else:
        coef = np.asarray(model.coefficients(), dtype=np.float64).T
    got = [_parse_ode_name(n, d + n_u) for n in model.get_feature_names()]
    if got != terms:
        raise RuntimeError("fitted feature names differ from the pre-fit library terms")
    out = {"coef": coef, "terms_json": np.array(json.dumps(terms)),
           "feature_names_json": np.array(json.dumps(model.get_feature_names()))}
    if hasattr(opt, "coef_list"):
        out["coef_list"] = np.stack([np.asarray(c).T for c in opt.coef_list])
        out["inclusion"] = np.mean(out["coef_list"] != 0, axis=0)
    timings = {"fit_s_median": float(np.median(fit_times)), "fit_s_all": fit_times,
               "fit_repeats": reps, "fit_warmups": warm}
    lib = model.feature_library
    t0 = time.perf_counter()
    uq = query["u_query"] if "u_query" in query.files else [None] * len(query["x_query"])
    out["deriv_pred"] = np.stack([np.asarray(lib.transform(
        xq if u is None else np.hstack([xq, u]))) @ coef for xq, u in zip(query["x_query"], uq)])
    timings["predict_s"] = time.perf_counter() - t0
    extra = {"warnings": sorted({f"{w.category.__name__}: {str(w.message)[:160]}"
                                 for w in wlist}), "n_features": len(terms)}
    if sparse:
        extra["forecast"] = ("unsupported: PySINDy STLSQ(sparse_ind) keeps only the sparse "
                             "columns in coef_, so SINDy.simulate cannot use the full model")
    elif spec["task"] in ("forecasting", "discovery"):
        sim = m.get("simulate", {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12})
        tf = query["t_forecast"]
        fc, fails = [], 0
        t0 = time.perf_counter()
        for j, x0 in enumerate(query["x0"]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    uk = ({"u": _spline(tf, query["u_forecast"][j])} if us is not None else {})
                    y = np.asarray(model.simulate(x0, tf, integrator="solve_ivp",
                                                  integrator_kws=dict(sim), **uk))
                except Exception as exc:  # noqa: BLE001 - recorded as a forecast failure
                    extra.setdefault("simulate_errors", []).append(repr(exc)[:200])
                    y = np.empty((0, d))
            if y.shape[0] != len(tf):
                fails += 1
                pad = np.full((len(tf), d), np.nan)
                pad[: y.shape[0]] = y
                y = pad
            fc.append(y)
        timings["simulate_s"] = time.perf_counter() - t0
        out["forecast"] = np.stack(fc)
        extra["simulate_truncated"] = fails
    np.savez(spec["output_path"], **out)
    return {"metrics": metrics, "timings": timings, "extra": extra,
            "artifacts": {"output": spec["output_path"]}}


def run_case(inp):
    spec = inp["spec"]
    if spec["kind"] == "pde":                                   # M5b
        return run_pde_ref(inp)
    if spec["method"].get("variant"):                           # M5c
        return run_variant_ref(inp)
    kind, m = spec["kind"], spec["method"]
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    t = fit["t"]
    dtype = np.float32 if spec["dtype"] == "float32" else np.float64
    xs = [_to_ref(x.astype(dtype), kind) for x in fit["x_train"]]
    us = [u.astype(dtype) for u in fit["u_train"]] if "u_train" in fit.files else None
    x_grid = fit["x_grid"] if "x_grid" in fit else None
    if m.get("select") is not None:                             # M7 (SINDY_BENCH_PROTOCOL §4)
        raise NotImplementedError("no validation-selected PySINDy setting is registered at M7 "
                                  "(needs an external tuner over the same search space)")
    if m.get("fit_data", "train") != "train":                   # M7 option, absent by default
        if m["fit_data"] != "train+valid" or "t_train" in fit.files:
            raise ValueError(f"fit_data {m['fit_data']!r} is only defined as 'train+valid' on "
                             "regular grids")
        xs = xs + [_to_ref(x.astype(dtype), kind) for x in fit["x_valid"]]
        if us is not None:
            us = us + [u.astype(dtype) for u in fit["u_valid"]]

    timing = spec.get("timing") or {}
    warm, reps = int(timing.get("warmups", 0)), int(timing.get("repeats", 1))
    fit_times = []
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        for i in range(warm + reps):
            t0 = time.perf_counter()
            models = _fit_ref(m, kind, xs, fit, us, dtype, x_grid, t)
            dt_fit = time.perf_counter() - t0
            if i >= warm:
                fit_times.append(dt_fit)
    model = models[0]
    coef = np.concatenate([np.asarray(md.coefficients(), dtype=np.float64).T for md in models],
                          axis=1)                                          # (P, B*D)
    terms, names = _terms(model, "ode" if kind == "map" else kind)
    out = {"coef": coef, "terms_json": np.array(json.dumps(terms)),
           "feature_names_json": np.array(json.dumps(names))}
    timings = {"fit_s_median": float(np.median(fit_times)), "fit_s_all": fit_times,
               "fit_repeats": reps, "fit_warmups": warm}
    t0 = time.perf_counter()
    if us is not None:
        preds = [np.asarray(model.predict(xq.astype(dtype), u=uq.astype(dtype)))
                 for xq, uq in zip(query["x_query"], query["u_query"])]
    else:
        preds = [_from_ref(np.asarray(model.predict(_to_ref(xq.astype(dtype), kind))), kind)
                 for xq in query["x_query"]]
    timings["predict_s"] = time.perf_counter() - t0
    out["deriv_pred"] = np.stack(preds).astype(np.float64)
    extra = {"warnings": sorted({f"{w.category.__name__}: {str(w.message)[:160]}"
                                 for w in wlist}),
             "n_features": int(coef.shape[0])}
    if kind in ("ode", "map") and spec["task"] in ("forecasting", "discovery", "timing"):
        sim = m.get("simulate", {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12})
        tf = query["t_forecast"]
        fc, fails = [], 0
        t0 = time.perf_counter()
        for j, x0 in enumerate(query["x0"]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if kind == "map":
                        y = np.asarray(model.simulate(x0.astype(dtype), t=len(tf)))
                    else:
                        uk = ({"u": _spline(tf, query["u_forecast"][j])} if us is not None
                              else {})
                        y = np.asarray(model.simulate(x0.astype(dtype), tf, integrator="solve_ivp",
                                                      integrator_kws=dict(sim), **uk))
                except Exception as exc:  # noqa: BLE001 - recorded as a forecast failure
                    extra.setdefault("simulate_errors", []).append(repr(exc)[:200])
                    y = np.empty((0, xs[0].shape[-1]))
            if y.shape[0] != len(tf):  # upstream may silently return a truncated trajectory
                fails += 1
                pad = np.full((len(tf), xs[0].shape[-1]), np.nan)
                pad[: y.shape[0]] = y
                y = pad
            fc.append(y)
        timings["simulate_s"] = time.perf_counter() - t0
        out["forecast"] = np.stack(fc).astype(np.float64)
        extra["simulate_truncated"] = fails
    elif kind != "ode":
        extra["forecast"] = "unsupported: PySINDy 2.1.0 SINDy.simulate has no PDE path"
    np.savez(spec["output_path"], **out)
    return {"metrics": {}, "timings": timings, "extra": extra,
            "artifacts": {"output": spec["output_path"]}}


def _timeit(fn, warm=2, reps=7):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    q = np.percentile(ts, [25, 50, 75])
    return out, float(q[1]), float(q[2] - q[0])


def run_pilot(inp):
    """Same pilot cells/data as prototypes/backend_pilot (data.py), timed on PySINDy 2.1.0.
    Independent batches are a Python loop of separate fits (PySINDy has no batched-independent
    mode); rollout uses SINDy.simulate with RK45-free fixed grid via solve_ivp(LSODA)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "prototypes" / "backend_pilot"))
    import data  # noqa: PLC0415
    c = inp["case"]
    p = c["params"]["cells"][c["grid"]["cell"]]
    wl = p["workload"]
    m, t = {}, {}
    warnings.simplefilter("ignore")
    if wl == "fit":
        tt, X = data.make(p["system"], p["B"], p["T"], p["D"], p["dt"], c["seed"])
        dt = float(tt[1] - tt[0])

        def fit_all():
            out = []
            for b in range(X.shape[0]):
                mdl = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=p["degree"]),
                               optimizer=ps.STLSQ(threshold=p["threshold"], alpha=0.05),
                               differentiation_method=ps.FiniteDifference(order=2, axis=-2))
                mdl.fit(X[b], t=dt)
                out.append(mdl.coefficients().T)
            return np.stack(out)
        Xi, med, iqr = _timeit(fit_all, *((2, 7) if p["B"] <= 32 else (1, 3)))
        t.update(fit_s=med, fit_iqr_s=iqr)
        Path(inp["artifact_dir"]).mkdir(parents=True, exist_ok=True)
        np.savez(Path(inp["artifact_dir"]) / "xi.npz", Xi=Xi)
        m.update(B=p["B"], P=int(Xi.shape[1]))
    elif wl == "pde":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from sindy_bench import systems  # noqa: PLC0415
        d = systems.generate("burgers_small", c["seed"],
                             {"nx": p["nx"], "nx_fine": max(512, p["nx"]), "n_steps": p["nt"],
                              "dt": 10.0 / (p["nt"] - 1), "n_train": 1, "n_valid": 1,
                              "n_test": 2})
        U = np.ascontiguousarray(np.swapaxes(d["clean_train"][0], 0, 1))
        x, tt = d["x_grid"], d["t"]

        def fit_pde():
            lib = ps.PDELibrary(function_library=ps.PolynomialLibrary(degree=2,
                                                                      include_bias=False),
                                derivative_order=2, spatial_grid=x, include_bias=True,
                                is_uniform=True)
            mdl = ps.SINDy(feature_library=lib, optimizer=ps.STLSQ(threshold=p["threshold"],
                                                                   alpha=1e-5),
                           differentiation_method=ps.FiniteDifference(order=2, axis=-2))
            mdl.fit(U, t=float(tt[1] - tt[0]))
            return np.asarray(mdl.coefficients())[0]
        xi, med, iqr = _timeit(fit_pde)
        t.update(fit_s=med, fit_iqr_s=iqr)
        m.update(nx=p["nx"], nt=p["nt"], coef_u_ux=float(xi[5]), coef_uxx=float(xi[4]),
                 exact_recovery=float(set(np.nonzero(xi)[0]) == {4, 5}))
    elif wl == "rollout":
        if p["B"] > 1:
            raise NotImplementedError("PySINDy simulate has no batched rollout")
        tt, X = data.make("lorenz", 1, 2048, 3, 0.002, c["seed"])
        mdl = ps.SINDy(optimizer=ps.STLSQ(threshold=0.1),
                       differentiation_method=ps.FiniteDifference(order=2, axis=-2))
        mdl.fit(X[0], t=0.002)
        tf = np.arange(p["steps"] + 1) * p["dt"]
        _, med, iqr = _timeit(lambda: mdl.simulate(X[0, 0], tf, integrator="solve_ivp",
                                                   integrator_kws={"method": "LSODA",
                                                                   "rtol": 1e-10,
                                                                   "atol": 1e-10}))
        t.update(rollout_s=med, rollout_iqr_s=iqr)
    else:
        raise NotImplementedError(wl)
    import resource  # noqa: PLC0415
    m["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {"metrics": m, "timings": t}


def _dispatch(inp):
    return run_pilot(inp) if inp["case"]["system"] == "pilot" else run_case(inp)


if __name__ == "__main__":
    main(_dispatch, modules=["pysindy", "numpy", "scipy", "sklearn"])
