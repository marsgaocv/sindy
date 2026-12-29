"""M6.5b forecast-stability adapter (plan docs/plans/M6.5.md §M6.5b; protocols
experiments/m65b-stability-*). Conventions as the M6c pilot (adapters/m6c_pilot.py): the adapter
reads only observed data — x_train, x_valid, t (fit.npz) and the observed forecast-set test
trajectories `obs_forecast` (query.npz, `observed_test: true`); it never reads `x_query` or `x0`.
Clean futures, scales and truth stay in the evaluator (evaluate.score_m65b). Every selection
uses the training and validation observations only.

b1 validation horizons (short = production (10, 25, 50) vs long = (100, 250, 500) steps)
  state family (all channels):  S_short / S_long = sindy.fit(train, objective="forecasting",
      tune=True, validation=valid, horizons=..., n_bootstrap=0). The same pool, the same
      candidate fits (coefficients asserted identical between the two evaluations), rollout
      criterion, production tolerance rule, refit on train + validation.
  history family (x only):      HT_short / HT_long = select.tune_context(train, kind="history",
      lags=None, horizons=...) (L in {1, 2, 4, 8}, degree, threshold on a chronological split of
      the training trajectory), the chosen configuration refitted on train + validation.
b2 history length: chosen L recorded per case for HT_* and R3 (b3).
b3 direct vs recursive at matched budgets (views: history family + the systems listed in
  `b3_full_systems` for the state family):
  one configuration grid G = lags × degrees × thresholds, identical for both arms:
    thresholds of (L, degree) = select._grid on the one-step delay regression of the training
    trajectory (unregularized least-squares |ξ| of Θ(z_k) → y_{k+1}; n log-spaced values between
    max(5th percentile, 1e-4·max) and max, as production tune_context with n = 6). The same
    values are used for HistoryModel and DirectForecaster.
  R3: HistoryModel(L, Polynomial(degree), STLSQ(threshold)) (recursive rollout);
  D3: DirectForecaster(horizons=V, lags=L, ...) (one sparse map per validation horizon).
  Both are fitted on the training trajectory and scored by the same validation multi-horizon
  error: crit = mean over h in V of the mean over common validation origins of min(e_h, 10),
  e_h = sqrt(mean_j ((ŷ_h - y_h)/s_j)^2) pointwise at step h, s = training std; a non-finite or
  out-of-bound (> 1e3·max|x_train|) prediction is charged 10 from that step on. V = the test
  scoring horizons. Rule: production tolerance (5 %), then fewest active coefficients, then the
  largest threshold, then grid order. Equal candidate counts; regressions counted (R3: 1 per
  candidate; D3: |V| per candidate). The chosen configuration is refitted on train +
  validation (D3 with horizons = the saved test grid).
  Controls: P0 persistence; AR LinearAR(order) with the order chosen from b3.ar_orders by the
  same criterion and rule (fewest parameters among ties).
Test forecasts: from origins {32, T/8, T/4} of each observed forecast-set trajectory (32 instead
of M6c's 8 so that a 32-sample window exists for every arm); b1 arms on every step 1..H, b3 arms
on the saved grid (the scoring horizons plus `grid` evenly spaced steps; VPT resolution H/grid).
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
from sindy import libraries as _lib  # noqa: E402
from sindy import optimizers as _opt  # noqa: E402
from sindy import select as sel  # noqa: E402
from sindy.forecasting import delay_windows  # noqa: E402

FIRST_ORIGIN = 32
CAP = sel.MAX_ERROR
B3_DEFAULTS = {"lags": [1, 2, 4, 8], "degrees": [1, 2], "n_thresholds": 6,
               "ar_orders": [1, 2, 4, 8, 16, 32], "n_origins": 20}


def origins(T, H):
    ks = sorted({FIRST_ORIGIN, T // 8, T // 4})
    if max(ks) + H > T - 1:
        raise ValueError(f"forecast horizon {H} does not fit after origin {max(ks)} (T={T})")
    return ks


def grid_idx(H, horizons, n_grid):
    """1-based steps saved for the b3 arms: the scoring horizons plus n_grid evenly spaced."""
    g = np.unique(np.r_[np.asarray(horizons, int),
                        np.round(np.linspace(1, H, n_grid)).astype(int)])
    return g[(g >= 1) & (g <= H)]


def _canon(term):
    return [int(v) for v in term]


def _quiet(fn, *a, **kw):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return fn(*a, **kw)


# ----------------------------------------------------------------------------- b3 criterion
def valid_origins(Tv, lmax, hmax, n):
    """Common validation origins (window end k) for every b3 candidate: k in [lmax-1, Tv-1-hmax]."""
    lo, hi = lmax - 1, Tv - 1 - hmax
    if hi < lo:
        raise ValueError(f"validation trajectory of {Tv} samples is too short for windows of "
                         f"{lmax} and horizon {hmax}")
    return np.unique(np.round(np.linspace(lo, hi, n)).astype(int))


def criterion(pred, truth, scale, bound):
    """pred, truth (M, |V|, D) at the validation horizons. Returns (mean, by_h, n_failed):
    per horizon the mean over origins of min(e_h, CAP), e_h pointwise normalized RMSE; a member
    is charged CAP from its first non-finite or out-of-bound horizon on."""
    with np.errstate(all="ignore"):
        e = np.sqrt(np.mean(((pred - truth) / scale) ** 2, axis=2))
        badp = ~np.all(np.isfinite(pred), axis=2) | (np.max(np.abs(pred), axis=2) > bound)
    bad = np.logical_or.accumulate(badp | ~np.isfinite(e), axis=1)
    ec = np.where(bad, CAP, np.minimum(e, CAP))
    by_h = ec.mean(axis=0)
    return float(by_h.mean()), by_h.tolist(), int(bad[:, -1].sum())


def config_grid(xtr, lags, degrees, n_thr, hmax):
    """The shared (L, degree, threshold) grid. A (L, degree) pair is kept for both arms only if
    the direct map at the largest validation horizon has >= 2 P training windows (the
    DirectForecaster requirement; HistoryModel would accept it, so the rule is applied to both)."""
    d = xtr.shape[1]
    out, skipped = [], []
    for L in lags:
        for g in degrees:
            lib = _lib.Polynomial(int(g))
            p = lib.n_terms(L * d)
            if 2 * p > xtr.shape[0] - L - hmax + 1:
                skipped.append([L, g])
                continue
            z, y, _ = delay_windows(xtr, L)
            thr = sel._grid(lib.transform(z), y, _opt.STLSQ(), n_thr)
            out += [{"lags": int(L), "degree": int(g), "threshold": float(t)} for t in thr]
    return out, skipped


def _build(kind, c, horizons=None):
    lib, opt = _lib.Polynomial(c["degree"]), _opt.STLSQ(threshold=c["threshold"])
    if kind == "R3":
        return sindy.forecasting.HistoryModel(c["lags"], lib, opt)
    return _quiet(sindy.forecasting.DirectForecaster, horizons=horizons, lags=c["lags"], library=lib,
                  optimizer=opt)


def _n_active(kind, m):
    if kind == "R3":
        return int(m.complexity)
    return int(sum(np.count_nonzero(c) for c in m.coefficients.values()))


def _paths(kind, m, wins, V):
    """Predictions at the steps V (1-based) from windows (M, L, D)."""
    if kind in ("D3",):
        return np.asarray(_quiet(m.forecast, wins).states)          # fitted at exactly V
    st = np.asarray(_quiet(m._rollout, wins, steps=max(V)).states)
    return st[:, np.asarray(V) - 1]


def b3_select(kind, xtr, xva, dt, grid, V, org, scale, bound):
    """Fit every grid configuration of arm kind ('R3' | 'D3') on the training trajectory and
    score it on the validation trajectory; production tolerance rule. Returns
    (chosen index or None, table, info)."""
    table, n_fit, n_reg = [], 0, 0
    t0 = time.perf_counter()
    truth = np.stack([xva[k + np.asarray(V)] for k in org])
    for i, c in enumerate(grid):
        row = {"index": i, "sparsity": c["threshold"], "lags": c["lags"], "degree": c["degree"]}
        try:
            m = _build(kind, c, V)
            _quiet(m.fit, xtr, dt=dt)
            n_fit += 1
            n_reg += 1 if kind == "R3" else len(V)
            wins = np.stack([xva[k - c["lags"] + 1:k + 1] for k in org])
            mean, by_h, nf = criterion(_paths(kind, m, wins, V), truth, scale, bound)
            row.update({"n_terms": _n_active(kind, m), "rollout": mean, "rollout_units": [mean],
                        "rollout_by_horizon": by_h, "rollout_failures": nf})
        except Exception as exc:                                  # charged, never hidden
            row.update({"failed": f"{type(exc).__name__}: {exc}", "n_terms": None,
                        "rollout": CAP, "rollout_units": [CAP]})
        table.append(row)
    chosen, info = sel.select(table, "rollout", rule="tolerance")
    info = {**info, "n_candidates": len(grid), "n_model_fits": n_fit, "n_regressions": n_reg,
            "select_wall_s": time.perf_counter() - t0}
    return chosen, table, info


def ar_select(xtr, xva, dt, orders, V, org, scale, bound):
    table = []
    truth = np.stack([xva[k + np.asarray(V)] for k in org])
    d = xtr.shape[1]
    for i, L in enumerate(orders):
        row = {"index": i, "order": int(L), "sparsity": None}
        try:
            m = sindy.baselines.LinearAR(order=int(L)).fit(xtr, dt=dt)
            wins = np.stack([xva[k - L + 1:k + 1] for k in org])
            st = np.asarray(_quiet(m.forecast, wins, steps=max(V)).states)[:, np.asarray(V) - 1]
            mean, by_h, nf = criterion(st, truth, scale, bound)
            row.update({"n_terms": int((L * d + 1) * d), "rollout": mean,
                        "rollout_units": [mean], "rollout_by_horizon": by_h,
                        "rollout_failures": nf})
        except Exception as exc:
            row.update({"failed": f"{type(exc).__name__}: {exc}", "n_terms": None,
                        "rollout": CAP, "rollout_units": [CAP]})
        table.append(row)
    chosen, info = sel.select(table, "rollout", rule="tolerance")
    return chosen, table, info


# ----------------------------------------------------------------------------- case
def run_case(inp):
    spec = inp["spec"]
    c = spec["method"]["m65b"]
    fit = np.load(spec["fit_path"])
    q = np.load(spec["query_path"])
    t = fit["t"]
    dt = float(t[1] - t[0])
    D_all = fit["x_train"].shape[-1]
    obs_ch = list(range(D_all)) if c["observed"] == "all" else [int(v) for v in c["observed"]]
    family = c["family"]
    H = int(c["horizon_steps"])
    horizons = [int(h) for h in c["horizons"]]
    integ = dict(method=c["integrator"]["method"], rtol=float(c["integrator"]["rtol"]),
                 atol=float(c["integrator"]["atol"]))
    xtr = fit["x_train"][0][:, obs_ch].astype(np.float64)
    xva = fit["x_valid"][0][:, obs_ch].astype(np.float64)
    of = q["obs_forecast"][:, :, obs_ch].astype(np.float64)     # (2, T, Dobs) observed only
    T = of.shape[1]
    ks = origins(T, H)
    pairs = [(b, k) for b in range(of.shape[0]) for k in ks]
    gi = grid_idx(H, horizons, int(c.get("grid", 50)))
    short = [int(h) for h in c.get("short_horizons", sel.DEFAULT_HORIZONS)]
    long_ = [int(h) for h in c["long_horizons"]]
    out, arms, timings, warns = {}, {}, {}, []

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
        res["wall_s"] = timings[name]
        arms[name] = {k: v for k, v in res.items() if k not in ("pred", "coef")}
        if "pred" in res:
            out[f"pred_{name}"] = np.asarray(res["pred"], dtype=np.float64)
        if "coef" in res:
            out[f"coef_{name}"] = np.asarray(res["coef"], dtype=np.float64)
        return res

    x0s = np.stack([of[b, k] for b, k in pairs])

    def win(L):
        return np.stack([of[b, k - L + 1:k + 1] for b, k in pairs])

    # ------------------------------------------------------------------ b1
    if family == "state":
        replay = {}

        def s_arm(tag, hz):
            def f():
                mod = _quiet(sindy.fit, xtr, dt=dt, objective="forecasting", tune=True,
                             validation=xva, horizons=hz, n_bootstrap=0)
                r = mod.selection
                cf = [[np.asarray(a) for a in fold] for fold in r.coefficients]
                if tag == "long":                   # replay: the same candidate fits (b1)
                    if "short" not in replay:
                        raise RuntimeError("short-horizon selection missing: no replay check")
                    p0, c0 = replay["short"]
                    same_pool = json.dumps(sel._jsonable(r.pool), sort_keys=True) == \
                        json.dumps(sel._jsonable(p0), sort_keys=True)
                    same_coef = len(cf) == len(c0) and all(
                        len(a) == len(b) and all(np.array_equal(u, v) for u, v in zip(a, b))
                        for a, b in zip(cf, c0))
                    if not (same_pool and same_coef):
                        raise AssertionError(f"b1 replay broken: same_pool={same_pool}, "
                                             f"same_coefficients={same_coef}")
                replay[tag] = (r.pool, cf)
                f_ = _quiet(mod._rollout, x0s, steps=H, **integ)
                return {"pred": f_.states, "ok": [s.ok for s in f_.status],
                        "coef": mod.coefficients(), "terms": [_canon(tm) for tm in mod.terms],
                        "chosen": r.chosen, "n_terms_chosen": r.table[r.chosen].get("n_terms"),
                        "rule": r.rule, "n_fits": r.n_fits, "tune_wall_s": r.wall_time,
                        "fallback": r.fallback, "pool_n": len(r.pool),
                        "horizons_used": r.settings.get("horizons_used", r.settings["horizons"]),
                        "refit_support_changed": (r.refit or {}).get("support_changed"),
                        "valid_rollout": [row.get("rollout") for row in r.table],
                        "replay_checked": tag == "long"}
            return f
        record("S_short", s_arm("short", short))
        record("S_long", s_arm("long", long_))
    else:
        ht_pools = {}

        def ht_arm(tag, hz):
            def f():
                tmod, rep, msg = _quiet(sel.tune_context, xtr, kind="history", dt=dt, u=None,
                                        lags=None, library=None, optimizer=None,
                                        differentiation=None, fit_kw={}, horizons=hz)
                L = int(tmod.lags)
                ht_pools[tag] = json.dumps(sel._jsonable(rep.pool), sort_keys=True)
                mod = sindy.forecasting.HistoryModel(lags=L, library=tmod.library,
                                         optimizer=tmod.optimizer).fit([xtr, xva], dt=dt)
                f_ = _quiet(mod._rollout, win(L), steps=H)
                res = {"pred": f_.states, "ok": [s.ok for s in f_.status],
                       "coef": mod.coefficients(), "term_names": mod.term_names, "lags": L,
                       "lags_chosen": rep.settings.get("lags_chosen"),
                       "lags_searched": rep.settings.get("lags"),
                       "degree": getattr(tmod.library, "degree", None),
                       "threshold": getattr(tmod.optimizer, "threshold", None),
                       "chosen": rep.chosen, "n_fits": rep.n_fits, "tune_wall_s": rep.wall_time,
                       "fallback": rep.fallback, "fallback_message": msg,
                       "horizons_used": rep.settings.get("horizons_used"),
                       "pool_n": len(rep.pool), "n_terms": int(mod.complexity)}
                if tag == "long":
                    res["same_pool_as_short"] = ht_pools.get("short") == ht_pools["long"]
                return res
            return f
        record("HT_short", ht_arm("short", short))
        record("HT_long", ht_arm("long", long_))

    # ------------------------------------------------------------------ b3
    run_b3 = family == "history" or spec["system"] in c.get("b3_full_systems", [])
    if run_b3:
        b3 = {**B3_DEFAULTS, **(c.get("b3") or {})}
        V = [int(h) for h in (b3.get("valid_horizons") or horizons)]
        lmax = max(max(b3["lags"]), max(b3["ar_orders"]))
        scale = np.maximum(xtr.std(axis=0), 1e-8)
        bound = 1e3 * max(float(np.max(np.abs(xtr))), 1e-12)
        org = valid_origins(xva.shape[0], lmax, max(V), int(b3["n_origins"]))
        grid, skipped = config_grid(xtr, b3["lags"], b3["degrees"], int(b3["n_thresholds"]),
                                    max(V))
        b3_meta = {"V": V, "n_origins": int(org.size), "grid": grid, "skipped": skipped,
                   "threshold_rule": "select._grid on the one-step delay regression of the "
                                     "training trajectory, n = n_thresholds, shared by R3 and D3"}

        def b3_arm(kind):
            def f():
                ch, table, info = b3_select(kind, xtr, xva, dt, grid, V, org, scale, bound)
                if ch is None:
                    raise RuntimeError("no b3 candidate could be scored")
                cfg = grid[ch]
                t0 = time.perf_counter()
                m = _build(kind, cfg, [int(h) for h in gi])
                _quiet(m.fit, [xtr, xva], dt=dt)
                p_ = _paths(kind, m, win(cfg["lags"]), [int(h) for h in gi])
                return {"pred": p_, "chosen": ch, "lags": cfg["lags"], "degree": cfg["degree"],
                        "threshold": cfg["threshold"], "n_terms": _n_active(kind, m),
                        "valid_table": [{k: r.get(k) for k in ("rollout", "n_terms", "failed",
                                                              "rollout_by_horizon")}
                                        for r in table],
                        "selection": info, "refit_regressions": 1 if kind == "R3" else len(gi),
                        "refit_forecast_wall_s": time.perf_counter() - t0,
                        "n_candidates": info["n_candidates"], "n_fits": info["n_model_fits"],
                        "n_regressions": info["n_regressions"],
                        "tune_wall_s": info["select_wall_s"]}
            return f
        record("R3", b3_arm("R3"))
        record("D3", b3_arm("D3"))

        def p0():
            m = sindy.baselines.Persistence().fit([xtr, xva], dt=dt)
            st = np.asarray(m.forecast(win(1), steps=H).states)
            return {"pred": st[:, gi - 1]}
        record("P0", p0)

        def ar():
            orders = [int(v) for v in b3["ar_orders"]]
            ch, table, info = ar_select(xtr, xva, dt, orders, V, org, scale, bound)
            if ch is None:
                raise RuntimeError("no LinearAR order could be scored")
            L = orders[ch]
            m = sindy.baselines.LinearAR(order=L).fit([xtr, xva], dt=dt)
            st = np.asarray(_quiet(m.forecast, win(L), steps=H).states)
            return {"pred": st[:, gi - 1], "order": L, "lags": L,
                    "valid_scores": [r.get("rollout") for r in table], "selection": info,
                    "n_candidates": len(orders), "n_fits": len(orders)}
        record("AR", ar)
        arms["_b3"] = b3_meta

    meta = {"family": family, "observed": obs_ch, "H": H, "horizons": horizons,
            "pairs": pairs, "dt": dt, "grid_idx": gi.tolist(), "short": short, "long": long_,
            "b3": run_b3, "arms": arms, "timings": timings, "warnings": warns[:200],
            "n_warnings": len(warns)}
    out["m65b_json"] = np.array(json.dumps(meta, default=_jsonable))
    np.savez_compressed(spec["output_path"], **out)
    return {"metrics": {}, "timings": timings,
            "extra": {"errors": {k: v["error"] for k, v in arms.items()
                                 if isinstance(v, dict) and "error" in v}},
            "artifacts": {"output": spec["output_path"]}}


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


if __name__ == "__main__":
    main(run_case, modules=["sindy", "numpy", "scipy"])
