"""API v2 copy of m6c_pilot.py (M8b, D-0039): the same pilot calls written with the v2 public
API, for the bitwise identity gate against the frozen M7 history baseline.

M6c pilot adapter: discovery-selected vs forecasting-selected models on equal pools
(preregistration research/m6/M6C_PROTOCOL.md, protocol experiments/m6c-pilot-*).

One case = one dataset (system, observed channels, noise, seed). The adapter receives only
observed data: the training and validation trajectories (fit.npz), and the observed (noisy)
test forecast-set trajectories (query.npz `obs_forecast`), from which forecast origins and
contexts are taken. Clean futures and true coefficients stay in the evaluator
(evaluate.score_m6c), which scores every arm and every pool candidate.

State family (all channels observed):
  D0  default configuration, fitted on train + validation trajectories
  SD  sindy.fit(train, objective="discovery", tune=True, validation=valid)
  SF  sindy.fit(train, objective="forecasting", tune=True, validation=valid)
  pool: every candidate of SD's pool refitted on train + validation (as the refit=True
        selection refit), for the post hoc oracle and the equal-pool criterion comparison
  DF  DirectForecaster (experimental, frozen defaults, lags 1), horizons 1..H
History family (a subset observed):
  H0  HistoryModel(lags=4) defaults on train + validation
  HT  sindy.select.tune_context(train, kind="history", lags=None): L, degree, threshold
      selected on a chronological split of the training trajectory, then the chosen
      configuration refitted on train + validation
  DF  DirectForecaster with HT's lags, frozen defaults otherwise
Both families:
  B0  Persistence;  B1 LinearAR(order L), L in {1, 2, 4, 8} chosen on the validation
      trajectory by the package rollout criterion (horizons 10/25/50, <= 20 origins), refitted
      on train + validation
Context forecasting (each forecast-set trajectory): context = first 60 %, forecast the rest
  CX0 sindy.forecast(context, tune=False), CXT tune=True, CB0 persistence, CB1 LinearAR
      (the B1 order) fitted on the context.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sindy-bench"))
from harness.worker_io import main  # noqa: E402

import sindy  # noqa: E402
from sindy import select as sel  # noqa: E402

AR_ORDERS = (1, 2, 4, 8)


def _origins(T, H):
    ks = sorted({8, T // 8, T // 4})
    if max(ks) + H > T - 1:
        raise ValueError(f"forecast horizon {H} does not fit after origin {max(ks)} (T={T})")
    return ks


def V1_NAMES(x):
    """v1 HistoryModel named observed variables y0, y1, ... (v2: x0, x1, ...)."""
    return [f"y{i}" for i in range(x.shape[1])]


def _canon(term):
    return [int(v) for v in term]


def _eval_idx(H, horizons, n_grid):
    """1-based step indices saved for pool candidates: the scoring horizons plus a grid."""
    g = np.unique(np.r_[np.asarray(horizons, int),
                        np.round(np.linspace(1, H, n_grid)).astype(int)])
    return g[(g >= 1) & (g <= H)]


def _state_forecast(model, x0s, H, integ):
    f = model.simulate(np.asarray(x0s), steps=H, **integ)
    return f.x[:, 1:], [s.ok for s in f.status]


def _window_forecast(model, windows, H):
    f = model.forecast(np.asarray(windows), steps=H)
    st = np.asarray(f.states)
    return st, [s.ok for s in f.status]


def _rollout_score(model, y_valid, L, horizons=sel.DEFAULT_HORIZONS, n_origins=20,
                   scale=None):
    """The package rollout criterion (select._unit_scores) for window models: origins spread
    over the validation trajectory, e_h = sqrt(mean_{k<=h} mean_j ((ŷ - y)/s)^2) capped at
    MAX_ERROR, failed rollouts charged MAX_ERROR; score = mean over horizons."""
    T = y_valid.shape[0]
    hmax = max(horizons)
    starts = np.unique(np.linspace(L - 1, T - 1 - hmax, n_origins).astype(int))
    starts = starts[starts >= L - 1]
    if starts.size == 0:
        return float("inf")
    wins = np.stack([y_valid[k - L + 1:k + 1] for k in starts])
    st, ok = _window_forecast(model, wins, hmax)
    errs = []
    for h in horizons:
        e = []
        for i, k in enumerate(starts):
            if not ok[i] or not np.all(np.isfinite(st[i, :h])):
                e.append(sel.MAX_ERROR)
                continue
            z = (st[i, :h] - y_valid[k + 1:k + 1 + h]) / scale
            e.append(min(float(np.sqrt(np.mean(z ** 2))), sel.MAX_ERROR))
        errs.append(np.mean(e))
    return float(np.mean(errs))


def run_case(inp):
    spec = inp["spec"]
    m = spec["method"]
    c6 = m["m6c"]
    fit = np.load(spec["fit_path"])
    q = np.load(spec["query_path"])
    t = fit["t"]
    dt = float(t[1] - t[0])
    D_all = fit["x_train"].shape[-1]
    obs_ch = list(range(D_all)) if c6["observed"] == "all" else [int(v) for v in c6["observed"]]
    family = c6["family"]
    H = int(c6["horizon_steps"])
    horizons = [int(h) for h in c6["horizons"]]
    integ = dict(method=c6["integrator"]["method"], rtol=float(c6["integrator"]["rtol"]),
                 atol=float(c6["integrator"]["atol"]))
    xtr = fit["x_train"][0][:, obs_ch].astype(np.float64)
    xva = fit["x_valid"][0][:, obs_ch].astype(np.float64)
    of = q["obs_forecast"][:, :, obs_ch].astype(np.float64)      # (2, T, Dobs) observed
    T = of.shape[1]
    ks = _origins(T, H)
    pairs = [(b, k) for b in range(of.shape[0]) for k in ks]
    scale = np.maximum(xtr.std(axis=0), 1e-8)                    # training scale (observed)
    out, arms, timings = {}, {}, {}
    warns = []

    def record(name, fn):
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                res = fn()
            warns.extend(f"{name}: {x.category.__name__}: {x.message}" for x in w)
        except Exception as exc:                         # recorded, never hidden
            res = {"error": f"{type(exc).__name__}: {exc}"}
        timings[name] = time.perf_counter() - t0
        arms[name] = {k: v for k, v in res.items() if k not in ("pred", "coef")}
        if "pred" in res:
            out[f"pred_{name}"] = np.asarray(res["pred"], dtype=np.float64)
        if "coef" in res:
            out[f"coef_{name}"] = np.asarray(res["coef"], dtype=np.float64)
        return res

    x0s = np.stack([of[b, k] for b, k in pairs])
    lmax = max(AR_ORDERS + (8,))
    win = lambda L: np.stack([of[b, k - L + 1:k + 1] for b, k in pairs])   # noqa: E731

    if family == "state":
        def d0():
            mod = sindy.fit([xtr, xva], dt)
            pred, ok = _state_forecast(mod, x0s, H, integ)
            return {"pred": pred, "ok": ok, "coef": mod.coefficients(),
                    "terms": [_canon(tm) for tm in mod.terms]}
        record("D0", d0)
        tuned = {}

        def tuned_arm(obj):
            def f():
                mod = sindy.select.tune(xtr, dt, objective=obj, validation=xva)
                tuned[obj] = mod
                pred, ok = _state_forecast(mod, x0s, H, integ)
                r = mod.selection
                return {"pred": pred, "ok": ok, "coef": mod.coefficients(),
                        "terms": [_canon(tm) for tm in mod.terms], "chosen": r.chosen,
                        "rule": r.rule, "n_fits": r.n_fits, "tune_wall_s": r.wall_time,
                        "fallback": r.fallback, "warnings": r.warnings,
                        "refit_support_changed": (r.refit or {}).get("support_changed")}
            return f
        record("SD", tuned_arm("discovery"))
        record("SF", tuned_arm("forecasting"))
        if "discovery" in tuned and "forecasting" in tuned:
            rd, rf = tuned["discovery"].selection, tuned["forecasting"].selection
            dd, df = rd.as_dict(), rf.as_dict()
            same_pool = dd["pool"] == df["pool"]
            same_table = json.dumps(dd["table"], sort_keys=True) == \
                json.dumps(df["table"], sort_keys=True)
            pool, table = rd.pool, rd.table
            # equal-pool criterion comparison: every criterion's pick from the same table
            picks = {}
            for crit in sel.CRITERIA:
                try:
                    picks[crit] = sel.select(table, crit)[0]
                except Exception as exc:
                    picks[crit] = f"error: {type(exc).__name__}: {exc}"
            gi = _eval_idx(H, horizons, int(c6["pool_grid"]))
            coefs, terms, preds, oks, nact, errs = [], [], [], [], [], []
            t0 = time.perf_counter()
            for i, c in enumerate(pool):
                try:
                    mod = sindy.SINDy(sel._build(c, "library"), sel._build(c, "optimizer"),
                                      sel._build(c, "differentiation")).fit([xtr, xva], dt=dt)
                    p_, ok = _state_forecast(mod, x0s, H, integ)
                    coefs.append(np.asarray(mod.coefficients()).tolist())
                    terms.append([_canon(tm) for tm in mod.terms])
                    preds.append(np.asarray(p_)[:, gi - 1])
                    oks.append(ok)
                    errs.append(None)
                except Exception as exc:
                    coefs.append(None)
                    terms.append(None)
                    preds.append(np.full((len(pairs), gi.size, len(obs_ch)), np.nan))
                    oks.append([False] * len(pairs))
                    errs.append(f"{type(exc).__name__}: {exc}")
            timings["pool_refit_forecast"] = time.perf_counter() - t0
            out["pool_pred"] = np.stack(preds).astype(np.float32)
            out["pool_idx"] = gi
            # identity: the chosen candidates' refits equal the tuned models (refit=True)
            ident = {}
            for name, r in (("SD", rd), ("SF", rf)):
                ci = r.chosen
                a = np.asarray(coefs[ci]) if coefs[ci] is not None else None
                b = np.asarray(tuned[{"SD": "discovery", "SF": "forecasting"}[name]]
                               .coefficients())
                ident[name] = bool(a is not None and a.shape == b.shape and
                                   np.array_equal(a, b))
            arms["pool"] = {"n": len(pool), "same_pool": same_pool, "same_table": same_table,
                            "config": dd["pool"], "table": dd["table"], "picks": picks,
                            "coef": coefs, "terms": terms, "ok": oks, "errors": errs,
                            "identity_refit_equals_tuned": ident,
                            "split": dd["split"], "settings": dd["settings"],
                            "chosen": {"SD": rd.chosen, "SF": rf.chosen}}

        def df_arm():
            mod = sindy.forecasting.DirectForecaster(horizons=range(1, H + 1), lags=1).fit([xtr, xva], dt=dt)
            pred, ok = _window_forecast(mod, win(1), H)
            return {"pred": pred, "ok": ok}
        record("DF", df_arm)
    else:
        def h0():
            mod = sindy.forecasting.HistoryModel(lags=4).fit([xtr, xva], dt=dt, feature_names=V1_NAMES(xtr))
            pred, ok = _window_forecast(mod, win(4), H)
            return {"pred": pred, "ok": ok, "coef": mod.coefficients(),
                    "term_names": mod.term_names, "lags": 4}
        record("H0", h0)
        ht_cfg = {}

        def ht():
            tmod, rep, msg = sel.tune_context(
                xtr, kind="history", dt=dt, u=None, lags=None, library=None, optimizer=None,
                differentiation=None, fit_kw={})
            L = int(tmod.lags)
            mod = sindy.forecasting.HistoryModel(lags=L, library=tmod.library,
                                     optimizer=tmod.optimizer).fit([xtr, xva], dt=dt,
                                                                   feature_names=V1_NAMES(xtr))
            ht_cfg.update(lags=L, library=tmod.library, optimizer=tmod.optimizer)
            pred, ok = _window_forecast(mod, win(L), H)
            return {"pred": pred, "ok": ok, "coef": mod.coefficients(),
                    "term_names": mod.term_names, "lags": L, "fallback_message": msg,
                    "report": rep.as_dict() if rep is not None else None,
                    "n_fits": getattr(rep, "n_fits", None),
                    "tune_wall_s": getattr(rep, "wall_time", None)}
        record("HT", ht)

        def df_arm():
            L = ht_cfg.get("lags", 4)
            mod = sindy.forecasting.DirectForecaster(horizons=range(1, H + 1), lags=L).fit([xtr, xva], dt=dt)
            pred, ok = _window_forecast(mod, win(L), H)
            return {"pred": pred, "ok": ok, "lags": L}
        record("DF", df_arm)

    record("B0", lambda: dict(zip(("pred", "ok"), _window_forecast(
        sindy.baselines.Persistence().fit([xtr, xva], dt=dt), win(1), H))))
    b1_order = {}

    def b1():
        scores = {}
        for L in AR_ORDERS:
            try:
                mod = sindy.baselines.LinearAR(order=L).fit(xtr, dt=dt)
                scores[L] = _rollout_score(mod, xva, L, scale=scale)
            except Exception as exc:
                scores[L] = float("inf")
                warns.append(f"B1 order {L}: {type(exc).__name__}: {exc}")
        best = min(scores.values())
        elig = [L for L in AR_ORDERS
                if scores[L] <= best + max(sel.TOLERANCE * abs(best), sel.ABS_TOL)]
        L = min(elig)                                   # fewest parameters among the tied
        b1_order["L"] = L
        mod = sindy.baselines.LinearAR(order=L).fit([xtr, xva], dt=dt)
        pred, ok = _window_forecast(mod, win(L), H)
        return {"pred": pred, "ok": ok, "order": L, "valid_scores": scores}
    record("B1", b1)

    # ---------------------------------------------------------------- context forecasting
    Tc = int(round(float(c6["context_fraction"]) * T))
    Hc = min(H, T - Tc)
    kind = "state" if family == "state" else "history"
    ctx = of[:, :Tc]

    def cx(tune):
        def f():
            lat, preds, oks, fb = [], [], [], []
            for b in range(ctx.shape[0]):
                r = sindy.forecasting.forecast(ctx[b], horizon=Hc, dt=dt, kind=kind, tune=tune)
                preds.append(r.states)
                oks.append(bool(r.ok))
                lat.append({"fit": r.latency.fit, "tune": r.latency.tune,
                            "rollout": r.latency.rollout, "total": r.latency.total})
                fb.append(r.message if r.fallback else "")
            return {"pred": np.stack(preds), "ok": oks, "latency": lat, "fallback": fb}
        return f
    record("CX0", cx(False))
    record("CXT", cx(True))

    def cb(which):
        def f():
            preds, oks, lat = [], [], []
            L = b1_order.get("L", 4) if which == "CB1" else 1
            for b in range(ctx.shape[0]):
                t0 = time.perf_counter()
                mod = (sindy.baselines.LinearAR(order=L) if which == "CB1"
                       else sindy.baselines.Persistence()).fit(ctx[b], dt=dt)
                p_, ok = _window_forecast(mod, ctx[b][None, Tc - L:], Hc)
                preds.append(p_[0])
                oks.append(ok[0])
                lat.append({"total": time.perf_counter() - t0})
            return {"pred": np.stack(preds), "ok": oks, "latency": lat, "order": L}
        return f
    record("CB0", cb("CB0"))
    record("CB1", cb("CB1"))

    meta = {"family": family, "observed": obs_ch, "H": H, "horizons": horizons,
            "pairs": pairs, "Tc": Tc, "Hc": Hc, "dt": dt, "arms": arms, "timings": timings,
            "warnings": warns[:200], "n_warnings": len(warns)}
    out["m6c_json"] = np.array(json.dumps(meta, default=_jsonable))
    np.savez_compressed(spec["output_path"], **out)
    return {"metrics": {}, "timings": timings,
            "extra": {"errors": {k: v["error"] for k, v in arms.items()
                                 if isinstance(v, dict) and "error" in v}},
            "artifacts": {"output": spec["output_path"]}}


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


if __name__ == "__main__":
    main(run_case, modules=["sindy", "numpy", "scipy"])
