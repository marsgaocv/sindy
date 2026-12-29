"""M6.5a model-selection adapter (docs/plans/M6.5.md §M6.5a; protocol experiments/m65a-*).

One case = one dataset (system, noise, seed), all channels observed. The adapter receives only
observed data: the training and validation trajectories (fit.npz) and the observed (noisy) test
forecast-set trajectories (query.npz `obs_forecast`), from which forecast origins are taken.
It reads nothing else from query.npz (the clean `x_query` / `x0` are never loaded). Truth,
clean futures and the scoring scale stay in the evaluator (evaluate.score_m65a).

Per case:
  T1   production selection table: sindy.fit(train, tune=True, objective="discovery",
       validation=valid).selection (validation trajectory = one unit; stability bootstrap 8)
  T3   the same pool and training segment, the validation trajectory cut into 3 contiguous
       equal blocks (bench-built select.Split / Fold), select.evaluate without the bootstrap;
       the candidate coefficients must equal T1's bitwise (asserted)
  SF   sindy.fit(..., objective="forecasting") for the S2 identity check
  pool every candidate refitted on train + validation (= the production refit=True) and
       forecast from the test origins (LSODA, rtol = atol = 1e-8); forecasts saved float64 on
       the scoring grid
  S7   per-sample derivative / per-origin rollout validation losses of the T1 training fits
       (each candidate refitted on the training trajectory; coefficients must equal T1's
       bitwise, and the means must reproduce T1's derivative and rollout losses to 1e-12
       relative, else the case raises)
  picks S1, S2, S3d/S3r, S4d/S4r, S5d/S5r, S7d/S7r (sindy_bench.m65a.run_selectors: tables,
       per-unit validation losses and the validation observations only), computed before the
       test data are read
  S6   untuned defaults sindy.fit([train, valid], dt), forecast on the same grid
Identity checks: S1 / S2 equal the production picks; refits of those picks equal the tuned
models; S6 equals the refit of pool entry 0 (the base configuration).
Cost: n_fits and wall time for T1, T3, the S2 production run, the refits, and every selector.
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
from sindy_bench import m65a  # noqa: E402

N_BLOCKS = 3


def _origins(T, H):
    ks = sorted({8, T // 8, T // 4})
    if max(ks) + H > T - 1:
        raise ValueError(f"forecast horizon {H} does not fit after origin {max(ks)} (T={T})")
    return ks


def _eval_idx(H, horizons, n_grid):
    """1-based step indices saved for every forecast: the scoring horizons plus a grid."""
    g = np.unique(np.r_[np.asarray(horizons, int),
                        np.round(np.linspace(1, H, n_grid)).astype(int)])
    return g[(g >= 1) & (g <= H)]


def _canon(term):
    return [int(v) for v in term]


def bench_data(xtr, xva, dt):
    """select._Data exactly as sindy.select.tune builds it with validation= (trajectory 0 =
    training, trajectory 1 = validation)."""
    d, _ = sel._data(xtr, dt, None, None)
    v = sel._validation_data(xva, dt, None, False)
    return sel._Data(d.xs + v.xs, d.times + v.times, None)


def block_split(n_train, n_valid, n_blocks=N_BLOCKS):
    """Explicit split with the validation trajectory cut into n_blocks contiguous equal blocks
    (the remainder n_valid mod n_blocks is dropped from the end). No purge: the blocks are
    validation data only, and each block's reference derivative and rollouts use it alone."""
    v = n_valid // n_blocks
    fold = sel.Fold((sel.Segment(0, 0, n_train),),
                    tuple((sel.Segment(1, j * v, (j + 1) * v),) for j in range(n_blocks)))
    return sel.Split("explicit", (fold,), 0, (n_train, n_valid), (), 1)


def coef_identity(c1, c3) -> dict:
    """Bitwise identity of the per-candidate training coefficients of two evaluations."""
    bad = []
    for i, (a, b) in enumerate(zip(c1, c3)):
        if len(a) != len(b) or any(not (np.shape(x) == np.shape(y) and
                                         np.array_equal(x, y)) for x, y in zip(a, b)):
            bad.append(i)
    return {"equal": not bad and len(c1) == len(c3), "mismatch": bad[:20],
            "n": [len(c1), len(c3)]}


S7_REL_TOL = 1e-12


def s7_losses(pool, T1, C1, xtr, xva, dt, sx, sd, xmax, hz, n_origins):
    """Per-sample derivative and per-origin rollout validation losses of every candidate's
    training fit (refitted exactly as select.evaluate fits it). Checks that the refit equals
    the T1 coefficients bitwise and that the means reproduce T1's derivative and rollout
    columns to S7_REL_TOL relative; raises AssertionError otherwise."""
    bound = 1e3 * max(float(xmax), 1e-12)
    der, rol, dev_d, dev_r, n_fits, coef_bad = [], [], 0.0, 0.0, 0, []
    for i, cfg in enumerate(pool):
        if T1[i].get("failed") is not None or not C1[i]:
            der.append(None)
            rol.append(None)
            continue
        m = sindy.SINDy(sel._build(cfg, "library"), sel._build(cfg, "optimizer"),
                        sel._build(cfg, "differentiation"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(xtr, dt=dt)
        n_fits += 1
        if not (m.coefficients().shape == np.shape(C1[i][0]) and
                np.array_equal(m.coefficients(), C1[i][0])):
            coef_bad.append(i)
        lk, em = m65a.per_unit_losses(m, xva, dt, sx, sd, hz, n_origins, bound)
        der.append(lk)
        rol.append(em)

        def rel(a, b):
            return abs(a - b) / max(abs(b), 1e-300) if a != b else 0.0
        dev_d = max(dev_d, rel(float(np.mean(lk)), float(T1[i]["derivative"])))
        dev_r = max(dev_r, rel(float(np.mean(em)), float(T1[i]["rollout"])))
    ident = {"coef_equal": not coef_bad, "coef_mismatch": coef_bad[:20],
             "max_rel_dev_derivative": dev_d, "max_rel_dev_rollout": dev_r,
             "ok": not coef_bad and dev_d <= S7_REL_TOL and dev_r <= S7_REL_TOL,
             "n_fits": n_fits}
    if not ident["ok"]:
        raise AssertionError(f"S7 per-unit losses do not reproduce T1: {ident}")
    return {"derivative": der, "rollout": rol}, ident


def run_case(inp):
    spec = inp["spec"]
    c = spec["method"]["m65a"]
    fit = np.load(spec["fit_path"])
    t = fit["t"]
    dt = float(t[1] - t[0])
    H = int(c["horizon_steps"])
    horizons = [int(h) for h in c["horizons"]]
    integ = dict(method=c["integrator"]["method"], rtol=float(c["integrator"]["rtol"]),
                 atol=float(c["integrator"]["atol"]))
    xtr = fit["x_train"][0].astype(np.float64)
    xva = fit["x_valid"][0].astype(np.float64)
    timings, costs, warns, errors = {}, {}, [], {}

    # ------------------------------------------------------------ selection (no test data)
    def tuned(obj):
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mod = sindy.fit(xtr, dt=dt, objective=obj, tune=True, validation=xva)
        warns.extend(f"{obj}: {x.category.__name__}: {x.message}" for x in w)
        timings[f"tune_{obj}"] = time.perf_counter() - t0
        return mod
    m_d = tuned("discovery")
    rd = m_d.selection
    if rd.fallback:
        raise RuntimeError("production selection fell back to the frozen defaults")
    pool, T1, C1 = rd.pool, rd.table, rd.coefficients
    costs["T1"] = {"n_fits": rd.n_fits, "wall_s": rd.wall_time,
                   "note": "production discovery run: pool, 121 fits + 8 bootstrap refits "
                           "each, validation scoring, and the production refit"}
    hz = tuple(rd.settings.get("horizons_used") or rd.settings["horizons"])

    data = bench_data(xtr, xva, dt)
    sp3 = block_split(xtr.shape[0], xva.shape[0])
    vblk = xva.shape[0] // N_BLOCKS
    if max(hz) > vblk - 1:
        raise ValueError(f"validation block of {vblk} samples is shorter than horizon {max(hz)}")
    t0 = time.perf_counter()
    T3, C3, fail3, nf3 = sel.evaluate(pool, data, sp3, reference=sel.DEFAULT_REFERENCE,
                                      horizons=hz, n_origins=rd.settings["n_origins"],
                                      n_bootstrap=0, seed=rd.settings["seed"])
    costs["T3"] = {"n_fits": nf3, "wall_s": time.perf_counter() - t0,
                   "note": "same pool and training fits, 3 validation blocks, no bootstrap"}
    ident_t13 = coef_identity(C1, C3)
    if not ident_t13["equal"]:
        raise AssertionError(f"T1/T3 candidate coefficients differ: {ident_t13}")

    sx, sd, xmax = sel._scales(data, sp3.folds[0].train, sel.DEFAULT_REFERENCE)
    t0 = time.perf_counter()
    paired, ident_s7 = s7_losses(pool, T1, C1, xtr, xva, dt, sx, sd, xmax, hz,
                                 rd.settings["n_origins"])
    costs["S7_per_unit"] = {"n_fits": ident_s7["n_fits"], "wall_s": time.perf_counter() - t0,
                            "note": "training refits of every candidate (= T1 fits) and "
                                    "per-sample / per-origin validation losses"}
    picks = m65a.run_selectors(T1, T3, xva, dt, sx, sd, paired=paired)
    for k, v in picks.items():
        if v.get("error"):
            errors[k] = v["error"]

    m_f = tuned("forecasting")
    rf = m_f.selection
    costs["S2_production"] = {"n_fits": rf.n_fits, "wall_s": rf.wall_time}
    same_table = json.dumps(sel._jsonable(rd.table), sort_keys=True) == \
        json.dumps(sel._jsonable(rf.table), sort_keys=True)
    identity = {"T1_T3_coefficients": ident_t13, "S7_per_unit": ident_s7,
                "S1_equals_production": picks["S1"]["index"] == rd.chosen,
                "S2_equals_production": picks["S2"]["index"] == rf.chosen,
                "production_tables_equal": same_table,
                "production_pools_equal": rd.as_dict()["pool"] == rf.as_dict()["pool"],
                "production_chosen": {"discovery": rd.chosen, "forecasting": rf.chosen}}

    # ------------------------------------------------------------ test origins (observed)
    q = np.load(spec["query_path"])
    of = np.asarray(q["obs_forecast"], dtype=np.float64)          # (n_fc_traj, T, D) observed
    T = of.shape[1]
    ks = _origins(T, H)
    pairs = [(b, k) for b in range(of.shape[0]) for k in ks]
    x0s = np.stack([of[b, k] for b, k in pairs])
    gi = _eval_idx(H, horizons, int(c["pool_grid"]))

    def forecast(mod):
        f = mod._rollout(x0s, steps=H, **integ)
        return np.asarray(f.states, dtype=np.float64)[:, gi - 1], [bool(s.ok) for s in f.status]

    # ------------------------------------------------------------ refit + forecast every candidate
    coefs, terms, preds, oks, errs = [], [], [], [], []
    t0 = time.perf_counter()
    for i, cfg in enumerate(pool):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = sindy.SINDy(sel._build(cfg, "library"), sel._build(cfg, "optimizer"),
                                  sel._build(cfg, "differentiation")).fit([xtr, xva], dt=dt)
                p_, ok = forecast(mod)
            coefs.append(np.asarray(mod.coefficients()).tolist())
            terms.append([_canon(tm) for tm in mod.terms])
            preds.append(p_)
            oks.append(ok)
            errs.append(None)
        except Exception as exc:                                      # noqa: BLE001
            coefs.append(None)
            terms.append(None)
            preds.append(np.full((len(pairs), gi.size, xtr.shape[1]), np.nan))
            oks.append([False] * len(pairs))
            errs.append(f"{type(exc).__name__}: {exc}")
    costs["refit_forecast"] = {"n_fits": len(pool), "wall_s": time.perf_counter() - t0}
    for name, r, m in (("S1", rd, m_d), ("S2", rf, m_f)):
        ci = r.chosen
        a = None if coefs[ci] is None else np.asarray(coefs[ci])
        b = np.asarray(m.coefficients())
        identity[f"{name}_refit_equals_tuned"] = bool(a is not None and a.shape == b.shape and
                                                      np.array_equal(a, b))

    # ------------------------------------------------------------ S6 untuned defaults
    out = {}
    t0 = time.perf_counter()
    try:
        m0 = sindy.fit([xtr, xva], dt=dt)
        p0, ok0 = forecast(m0)
        out["pred_S6"] = p0
        s6 = {"coef": np.asarray(m0.coefficients()).tolist(),
              "terms": [_canon(tm) for tm in m0.terms], "ok": ok0}
        identity["S6_equals_base_refit"] = bool(
            coefs[0] is not None and np.array_equal(np.asarray(coefs[0]), m0.coefficients()))
    except Exception as exc:                                          # noqa: BLE001
        s6 = {"error": f"{type(exc).__name__}: {exc}"}
        errors["S6"] = s6["error"]
    costs["S6"] = {"n_fits": 1, "wall_s": time.perf_counter() - t0}

    out["pool_pred"] = np.stack(preds).astype(np.float64)
    out["pool_idx"] = gi
    meta = {"H": H, "horizons": horizons, "dt": dt, "pairs": pairs, "observed": "all",
            "n_pool": len(pool), "config": sel._jsonable(rd.as_dict()["pool"]),
            "T1": sel._jsonable(T1), "T3": sel._jsonable(T3), "T3_failures": fail3,
            "split_T3": sp3.as_dict(), "horizons_used": list(hz),
            "picks": sel._jsonable(picks), "S6": s6, "coef": coefs, "terms": terms,
            "ok": oks, "errors": errs, "identity": identity, "costs": costs,
            "scales": {"s_x": sx.tolist(), "s_d": sd.tolist()},
            "timings": timings, "warnings": warns[:200], "n_warnings": len(warns)}
    out["m65a_json"] = np.array(json.dumps(meta, default=_jsonable))
    np.savez_compressed(spec["output_path"], **out)
    timings.update({f"cost_{k}": v["wall_s"] for k, v in costs.items()})
    return {"metrics": {}, "timings": timings,
            "extra": {"errors": errors, "identity": {k: v for k, v in identity.items()
                                                     if isinstance(v, bool)}},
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
