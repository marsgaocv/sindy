"""Evaluator: builds adapter inputs (no test targets) and scores adapter outputs.

Split isolation: the adapter receives
  * fit.npz    – observed train and validation trajectories, time grid, spatial grid;
  * query.npz  – test *inputs* only: clean test states (for derivative prediction) and the
                 test initial states + target times (for forecasting).
Test targets (true derivatives, future states) and the scoring scale stay in evaluator.npz,
which the adapter never receives. Forecasts are scored on future samples only.

With `observed_test` (M6c protocols) query.npz holds no clean state at all (M6.5c, review
M6-R9): only the observed forecast-set trajectories `obs_forecast`, the target times and the
known future controls. The clean derivative queries `x_query` and the clean initial states
`x0` are not written; the clean futures stay in the evaluator's memory.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import bench, metrics, panel as bench_panel, systems


def _canon(term) -> tuple:
    if isinstance(term, (list, tuple)) and term and term[0] == "pde":
        if len(term) == 4:          # M5b: ["pde", exponents, derivative multi-index, channel]
            return ("pde", tuple(int(v) for v in term[1]), tuple(int(v) for v in term[2]),
                    int(term[3]))
        return ("pde", int(term[1]), int(term[2]))          # M1 burgers_small encoding
    if isinstance(term, (list, tuple)) and term and term[0] in ("sin", "cos"):
        return (str(term[0]), int(term[1]), int(term[2]))   # sin(k x_i): ("sin", k, i)
    return tuple(int(v) for v in term)


def prepare(case: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    if systems.REGISTRY[case["system"]].kind == "pde":       # M5b (additive; other kinds unchanged)
        return prepare_pde(case, artifact_dir)
    p = dict(case["params"])
    sys_overrides = p.pop("system", {})
    method = p.pop("method", {})
    control = p.pop("control", {})
    # Named negative controls (m1-negative-controls-v1): each must be detected as a failure.
    cc = p.pop("control_case", None)
    if cc == "missing_terms":
        method = {**method, "library": {**method["library"], "degree": 1}}
    elif cc == "dt_scaled":
        control = {**control, "dt_factor": 10.0}
    elif cc == "threshold_kills_all":
        method = {**method, "optimizer": {**method["optimizer"], "threshold": 1.0e3}}
    elif cc is not None:
        raise ValueError(f"unknown control_case {cc!r}")
    # M4 Q-08 (experiments/m4-q08-*): opt-in clean-data cache and data transforms. Both keys
    # are absent from every earlier protocol, whose cases and data are therefore unchanged.
    cache = bool(p.pop("generator_cache", False))
    transform = p.pop("transform", {})
    # M6c (experiments/m6c-pilot-*): opt-in observed (noisy) forecast-set test trajectories in
    # query.npz, for forecast origins and contexts. Absent from every earlier protocol.
    observed_test = bool(p.pop("observed_test", False))
    # M7 (frozen SINDy-Bench panel, sindy_bench/panel.py): opt-in library role and training-data
    # transforms; absent from every earlier protocol, whose cases are therefore unchanged.
    pan = p.pop("panel", None)
    if pan is not None:
        method = bench_panel.resolve_method(case["system"], method, pan)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    sysm = systems.REGISTRY[case["system"]]
    if "n_steps_factor" in transform:            # sample size at fixed dt
        sys_overrides = {**sys_overrides, "n_steps": int(round(
            sysm.defaults["n_steps"] * float(transform["n_steps_factor"])))}
    data = systems.generate(case["system"], case["seed"], sys_overrides, cache=cache)
    # M7: truth for the parameters the data were generated with (recomputed, or refused with
    # systems.TruthUnavailable); never the default-parameter truth for overridden data.
    truth = systems.truth_for(case["system"], data["params"])
    if "state_scale_base" in transform:          # feature scaling x_j -> s_j x_j
        s = float(transform["state_scale_base"]) ** np.arange(sysm.dim)
        data = scale_states(data, s)
        truth = scale_truth(truth, s)
    dt_true = float(data["params"]["dt"])
    dt_given = dt_true * float(control.get("dt_factor", 1.0))   # negative control hook
    fit = {"x_train": data["obs_train"], "x_valid": data["obs_valid"],
           "t": data["t"] * (dt_given / dt_true)}
    if "x_grid" in data:
        fit["x_grid"] = data["x_grid"]
    if "u_train" in data:                        # M4: controls sampled with the states
        fit["u_train"], fit["u_valid"] = data["u_train"], data["u_valid"]
    samp = method.get("sampling")
    if samp:                                     # M4: irregular per-trajectory time grids
        if samp.get("type") != "irregular_subsample":
            raise ValueError(f"unknown sampling {samp!r}")
        keep = float(samp["keep"])
        rows, ts = [], []
        n = fit["x_train"].shape[1]
        m_keep = max(int(round(keep * n)), 8)
        for b in range(fit["x_train"].shape[0]):
            rng = np.random.default_rng([case["seed"], 7, b])
            idx = np.sort(np.r_[0, n - 1, 1 + rng.choice(n - 2, m_keep - 2, replace=False)])
            rows.append(fit["x_train"][b, idx])
            ts.append(fit["t"][idx])
            if "u_train" in fit:
                fit.setdefault("_u", []).append(fit["u_train"][b, idx])
        fit["x_train"], fit["t_train"] = np.stack(rows), np.stack(ts)
        if "_u" in fit:
            fit["u_train"] = np.stack(fit.pop("_u"))
    if pan is not None:
        fit = _panel_fit_transform(fit, pan, sysm.kind)
    np.savez(artifact_dir / "fit.npz", **fit)
    # Disjoint test trajectories: derivative queries reveal full states, so they must never be
    # the trajectories whose futures are scored (FAILURES.md F-0004).
    n_test = data["clean_test"].shape[0]
    if n_test < 2:
        raise ValueError("need >= 2 test trajectories (derivative and forecast sets are disjoint)")
    d_idx, f_idx = np.arange(0, n_test, 2), np.arange(1, n_test, 2)
    if observed_test:
        # M6.5c (M6-R9 follow-up): no clean state reaches a file the adapter can read; origins
        # and contexts come from the observed forecast-set trajectories only
        query = {"obs_forecast": data["obs_test"][f_idx],
                 "t_forecast": data["t"] * (dt_given / dt_true)}
        if "u_test" in data:
            query["u_forecast"] = data["u_test"][f_idx]
    else:
        query = {"x_query": data["clean_test"][d_idx], "x0": data["clean_test"][f_idx, 0],
                 "t_forecast": data["t"] * (dt_given / dt_true)}
        if "u_test" in data:
            query["u_query"], query["u_forecast"] = data["u_test"][d_idx], data["u_test"][f_idx]
    np.savez(artifact_dir / "query.npz", **query)
    ev = {"dx_test": data["dx_test"][d_idx], "clean_test": data["clean_test"][f_idx],
          "params": data["params"],
          "scale": data["scale"], "t": data["t"]}
    # `ev` stays in the evaluator process memory only; the worker can read the run directory,
    # so test targets are never written there. They are regenerated deterministically on resume.
    spec = {"system": case["system"], "kind": sysm.kind, "dim": sysm.dim,
            "state_names": sysm.state_names, "method": method, "task": case["task"],
            "dtype": case.get("dtype", "float64"), "timing": p.get("timing", {}),
            "fit_path": str(artifact_dir / "fit.npz"),
            "query_path": str(artifact_dir / "query.npz"),
            "output_path": str(artifact_dir / "output.npz"),
            "data_hash": systems.data_hash(data), "generator": systems.GENERATOR_VERSION}
    if pan is not None:
        spec["bench"] = {**pan, "panel_version": bench_panel.PANEL_VERSION}
    (artifact_dir / "spec.json").write_text(json.dumps(spec, indent=1))
    return {"spec": spec, "evaluator": ev, "truth": truth}


def _panel_fit_transform(fit: dict, pan: dict, kind: str) -> dict:
    """Panel resolution axes on the adapter's training and validation data only; the test
    trajectories, forecast origins, horizons and scoring grid are unchanged (so a resolution
    case changes the information available for fitting, not what is scored).
    train_stride k: every k-th sample (coarser sampling at fixed duration);
    train_fraction f: the first max(round(f T), 16) samples (shorter duration at fixed spacing)."""
    k, f = int(pan.get("train_stride", 1)), float(pan.get("train_fraction", 1.0))
    if k == 1 and f == 1.0:
        return fit
    if kind == "map":
        raise ValueError("panel resolution transforms change a discrete map; not defined")
    if "t_train" in fit:
        raise ValueError("panel resolution transforms are not defined for irregular sampling")
    if k != 1 and f != 1.0:
        raise ValueError("one panel resolution axis per case")
    out = dict(fit)
    T = fit["t"].size
    sl = slice(None, None, k) if k != 1 else slice(0, max(int(round(f * T)), 16))
    out["t"] = fit["t"][sl]
    for key in ("x_train", "x_valid", "u_train", "u_valid"):
        if key in fit:
            out[key] = fit[key][:, sl]
    return out


def scale_states(data: dict[str, Any], s: np.ndarray) -> dict[str, Any]:
    """Rescale every state channel j by s_j (z = S x): states, derivatives and the per-channel
    noise/score scale. Noise is std-proportional per channel, so scaling after observation is
    identical to observing the scaled system."""
    out = dict(data)
    for k, v in data.items():
        if k == "scale" or (k.split("_")[0] in ("x", "dx", "clean", "obs") and
                            isinstance(v, np.ndarray) and k != "x_grid"):
            out[k] = v * s
    return out


def scale_truth(truth: dict, s: np.ndarray) -> dict:
    """Coefficients of z = S x for a polynomial system: z_i' = s_i f_i(S^-1 z), so the term
    z^e in output i has coefficient c * s_i / prod_j s_j^e_j."""
    out = {}
    for (i, term), c in truth.items():
        if not (isinstance(term, tuple) and all(isinstance(e, int) for e in term)):
            raise NotImplementedError(f"state scaling of non-polynomial term {term!r}")
        out[(i, term)] = c * s[i] / float(np.prod(s ** np.array(term)))
    return out


def score(prep: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    if prep["spec"]["kind"] == "pde":
        return score_pde(prep, result)
    spec, ev, truth = prep["spec"], prep["evaluator"], prep["truth"]
    out: dict[str, Any] = {"scoring_version": metrics.SCORING_VERSION}
    out_path = Path(spec["output_path"])
    if result.get("status") != "completed" or not out_path.exists():
        return out
    o = np.load(out_path, allow_pickle=False)
    if "m6c_json" in o:                          # M6c pilot adapter (adapters/m6c_pilot.py)
        out.update(score_m6c(o, ev, truth, spec))
        return out
    if "m65b_json" in o:                         # M6.5b stability adapter (adapters/m65b_stability.py)
        out.update(score_m65b(o, ev, truth, spec))
        return out
    if "m65a_json" in o:                         # M6.5a selection adapter (m65a_selection.py)
        out.update(score_m65a(o, ev, truth, spec))
        return out
    terms = [_canon(tm) for tm in json.loads(str(o["terms_json"]))]
    coef = o["coef"]                                    # (P, D) canonical convention
    D = spec["dim"]
    if coef.shape[0] != len(terms) or coef.shape[1] % D or \
            (coef.shape[1] != D and spec["method"].get("mode") != "independent"):
        out["adapter_contract_error"] = f"coef shape {coef.shape} vs {len(terms)} terms"
        return out
    # M4 mode="independent": columns are B blocks of D outputs; support metrics are the mean
    # over blocks (each block is scored against the same truth).
    blocks = []
    for blk in range(coef.shape[1] // D):
        est = {}
        for i, tm in enumerate(terms):
            for d in range(D):
                est[(d, tm)] = est.get((d, tm), 0.0) + float(coef[i, blk * D + d])
        blocks.append(metrics.support_metrics(est, truth))
    if len(blocks) == 1:
        out.update(blocks[0])
    else:
        out.update({k: float(np.mean([bl[k] for bl in blocks])) for k in blocks[0]
                    if all(isinstance(bl[k], (int, float, bool)) for bl in blocks)})
        out["n_blocks"] = len(blocks)
    if "q08_coefs" in o:                         # M4 Q-08 study adapter (adapters/q08_study.py)
        out["q08"] = score_q08(o, terms, truth, ev, D)
    if "deriv_pred" in o:
        out.update(metrics.derivative_error(o["deriv_pred"], ev["dx_test"]))
    if "forecast" in o:
        true_future = ev["clean_test"]
        weights = None
        out.update(metrics.forecast_metrics(o["forecast"], true_future, ev["t"], ev["scale"],
                                            weights=weights))
    if spec.get("bench") is not None:
        out["bench"] = bench_ode(o, ev, truth, spec, terms, coef)
    return out


def bench_ode(o, ev, truth, spec, terms, coef) -> dict[str, Any]:
    """Frozen SINDy-Bench metrics (bench-v1, sindy_bench/bench.py) of a panel ODE/map case."""
    D = spec["dim"]
    b: dict[str, Any] = {"bench_scoring_version": bench.BENCH_SCORING_VERSION}
    b.update(bench.discovery(coef, terms, truth, D))
    if "deriv_pred" in o:
        b.update(metrics.derivative_error(o["deriv_pred"], ev["dx_test"]))
    if "forecast" in o:
        b["forecast"] = bench.forecast(o["forecast"], ev["clean_test"], ev["t"], ev["scale"])
        if spec["system"] == "henon_heiles" and o["forecast"].shape == ev["clean_test"].shape:
            b["forecast"]["energy_drift_max_rel"] = bench.energy_drift(
                o["forecast"], systems.henon_heiles_energy)
    if "pool_coef" in o:
        b["oracle"] = bench.oracle(o["pool_coef"], terms, truth, D, int(o["pool_chosen"]))
    return b


# ----------------------------------------------------------------------------- M6c pilot
M6C_CAP = 10.0       # forecast error cap and the charge for a failed forecast (= select.MAX_ERROR)
M6C_SUPPORT_KEYS = ("exact_recovery", "support_f1", "support_precision", "support_recall",
                    "n_active", "false_pos", "false_neg", "coef_rel_error")


def m6c_delay_truth(system: str, observed, params) -> dict | None:
    """Known sparse delay recursion of the oscillator observed in one coordinate: a sampled
    linear system with eigenvalues exp((-a ± iw)dt) obeys the Cayley–Hamilton recursion
    y[k+1] = 2 e^{-a dt} cos(w dt) y[k] - e^{-2 a dt} y[k-1] (term names of HistoryModel)."""
    if system != "oscillator" or len(observed) != 1:
        return None
    a, w, dt = params["damping"], params["omega"], params["dt"]
    return {(0, "y0[k]"): 2 * np.exp(-a * dt) * np.cos(w * dt),
            (0, "y0[k-1]"): -np.exp(-2 * a * dt)}


def _m6c_errors(pred, target, scale):
    """Pointwise normalized error e = sqrt(mean_j ((pred - target)/s_j)^2): (n_fc, n_steps)."""
    with np.errstate(invalid="ignore", over="ignore"):
        z = (np.asarray(pred, dtype=np.float64) - target) / scale
        return np.sqrt(np.mean(z ** 2, axis=-1))


def _m6c_forecast(pred, target, scale, idx, horizons, dt, H):
    """Metrics of forecasts pred (n_fc, len(idx), D) at 1-based steps idx: per horizon h the
    mean over forecasts of min(e(h), cap) (non-finite charged cap), the score (mean over
    horizons; every step from the first non-finite one on is charged), VPT (first step with
    e > VPT_THRESHOLD, in model time; censored at H dt; a non-finite step counts as exceeding), and the failure rate (any non-finite step)."""
    e = _m6c_errors(pred, target[:, idx - 1], scale)
    bad = np.logical_or.accumulate(~np.isfinite(e), axis=1)   # failed from the first bad step on
    ec = np.where(bad, M6C_CAP, np.minimum(e, M6C_CAP))
    pos = {int(s): i for i, s in enumerate(idx)}
    nr = {f"nrmse_h{h}": float(ec[:, pos[h]].mean()) for h in horizons if h in pos}
    over = (ec > metrics.VPT_THRESHOLD)
    vpt, cens = [], []
    for r in over:
        hit = np.nonzero(r)[0]
        vpt.append(float(idx[hit[0]] * dt) if hit.size else float(H * dt))
        cens.append(not hit.size)
    return {**nr, "score": float(np.mean(list(nr.values()))) if nr else float("nan"),
            "vpt_mean": float(np.mean(vpt)), "vpt_censored_frac": float(np.mean(cens)),
            "failure_rate": float(bad.any(axis=1).mean())}


def _m6c_support(coef, terms, truth, D):
    est = {}
    for i, tm in enumerate(terms):
        for d in range(D):
            est[(d, tm)] = est.get((d, tm), 0.0) + float(coef[i][d])
    sm = metrics.support_metrics(est, truth)
    return {k: sm[k] for k in M6C_SUPPORT_KEYS}


def score_m6c(o, ev, truth, spec) -> dict[str, Any]:
    """Scores every arm and every pool candidate of the M6c adapter against the clean futures
    and the registry truth (evaluator only; preregistration research/m6/M6C_PROTOCOL.md §5)."""
    meta = json.loads(str(o["m6c_json"]))
    obs, pairs, H, hz, dt = meta["observed"], meta["pairs"], meta["H"], meta["horizons"], \
        meta["dt"]
    clean = ev["clean_test"]                                     # (n_fc_traj, T, D)
    scale = np.maximum(np.asarray(ev["scale"])[obs], metrics.SCALE_FLOOR)
    target = np.stack([clean[b, k + 1:k + 1 + H][:, obs] for b, k in pairs])
    full = np.arange(1, H + 1)
    D = len(obs)
    full_obs = D == spec["dim"]
    dtruth = None if full_obs else m6c_delay_truth(spec["system"], obs, ev["params"])
    res: dict[str, Any] = {"family": meta["family"], "arms": {}}
    for name, a in meta["arms"].items():
        if name == "pool":
            continue
        r: dict[str, Any] = {"error": a.get("error")}
        if f"pred_{name}" in o and not name.startswith("C"):
            r.update(_m6c_forecast(o[f"pred_{name}"], target, scale, full, hz, dt, H))
        if f"coef_{name}" in o:
            c = o[f"coef_{name}"]
            if full_obs and "terms" in a:
                r.update(_m6c_support(c, [tuple(t) for t in a["terms"]], truth, D))
            elif dtruth is not None and "term_names" in a:
                r.update(_m6c_support(c, a["term_names"], dtruth, D))
        for k in ("chosen", "n_fits", "tune_wall_s", "fallback", "lags", "order",
                  "refit_support_changed"):
            if k in a:
                r[k] = a[k]
        res["arms"][name] = r
    # context forecasts: future of each forecast-set trajectory after the first Tc samples
    Tc, Hc = meta["Tc"], meta["Hc"]
    ctgt = np.stack([clean[b, Tc:Tc + Hc][:, obs] for b in range(clean.shape[0])])
    hzc = [h for h in hz if h <= Hc]
    for name in ("CX0", "CXT", "CB0", "CB1"):
        a = meta["arms"].get(name, {})
        if f"pred_{name}" in o:
            r = {"error": a.get("error")}
            r.update(_m6c_forecast(o[f"pred_{name}"], ctgt, scale, np.arange(1, Hc + 1), hzc,
                                   dt, Hc))
            lat = a.get("latency") or []
            r["latency_total_s"] = float(np.mean([v["total"] for v in lat])) if lat else None
            r["fallback"] = a.get("fallback")
            res["arms"][name] = r
        elif name in meta["arms"]:
            res["arms"][name] = {"error": a.get("error")}
    pool = meta["arms"].get("pool")
    if pool and "pool_pred" in o:
        idx = np.asarray(o["pool_idx"], dtype=int)
        cand = []
        for i in range(pool["n"]):
            r = _m6c_forecast(o["pool_pred"][i], target, scale, idx, hz, dt, H)
            if pool["coef"][i] is not None:
                r.update(_m6c_support(pool["coef"][i], [tuple(t) for t in pool["terms"][i]],
                                      truth, D))
            cand.append(r)
        res["pool"] = {"n": pool["n"], "candidates": cand, "picks": pool["picks"],
                       "chosen": pool["chosen"], "same_pool": pool["same_pool"],
                       "same_table": pool["same_table"],
                       "identity_refit_equals_tuned": pool["identity_refit_equals_tuned"]}
    res["timings"] = meta["timings"]
    return {"m6c": res}


# ----------------------------------------------------------------------------- M6.5b stability
# Self-contained block (plan docs/plans/M6.5.md §M6.5b; adapter adapters/m65b_stability.py).
M65B_FULL_ARMS = ("S_short", "S_long", "HT_short", "HT_long")     # forecasts on every step 1..H
M65B_KEYS = ("chosen", "lags", "lags_chosen", "lags_searched", "degree", "threshold", "order",
             "n_terms", "n_terms_chosen", "n_fits", "n_regressions", "n_candidates",
             "refit_regressions", "tune_wall_s", "wall_s", "fallback", "horizons_used",
             "refit_support_changed", "same_pool_as_short", "replay_checked", "pool_n")


def _m65b_forecast(pred, target, scale, idx, horizons, dt, H):
    """_m6c_forecast over ALL eligible forecasts (failures charged the cap), plus the divergence
    rate (a forecast that fails — non-finite or out of the package bound — or whose error
    exceeds the cap at any saved step), and completed-case errors (forecasts without a failure;
    None if every forecast failed), reported separately."""
    r = _m6c_forecast(pred, target, scale, idx, horizons, dt, H)
    e = _m6c_errors(pred, target[:, idx - 1], scale)
    bad = np.logical_or.accumulate(~np.isfinite(e), axis=1)
    failed = bad.any(axis=1)
    with np.errstate(invalid="ignore"):
        div = failed | np.any(np.where(bad, False, e > M6C_CAP), axis=1)
    pos = {int(s): i for i, s in enumerate(idx)}
    r.update({"n_forecasts": int(e.shape[0]), "n_failed": int(failed.sum()),
              "divergence_rate": float(div.mean()), "diverged": div.tolist(),
              "failed": failed.tolist()})
    ok = ~failed
    if ok.any():
        nr = {f"completed_nrmse_h{h}": float(np.minimum(e[ok, pos[h]], M6C_CAP).mean())
              for h in horizons if h in pos}
        r.update(nr)
        r["completed_score"] = float(np.mean(list(nr.values())))
    else:
        r["completed_score"] = None
    return r


def score_m65b(o, ev, truth, spec) -> dict[str, Any]:
    """Scores every arm of the M6.5b adapter against the clean futures of the observed channels
    (evaluator only): per-horizon capped NRMSE, score, VPT, failure and divergence rates over all
    eligible forecasts, completed-case errors, support metrics where a truth exists (state arms;
    oscillator x-only delay truth), chosen configuration and cost."""
    meta = json.loads(str(o["m65b_json"]))
    obs, pairs, H, hz, dt = meta["observed"], meta["pairs"], meta["H"], meta["horizons"], \
        meta["dt"]
    clean = ev["clean_test"]
    scale = np.maximum(np.asarray(ev["scale"])[obs], metrics.SCALE_FLOOR)
    target = np.stack([clean[b, k + 1:k + 1 + H][:, obs] for b, k in pairs])
    full, gi = np.arange(1, H + 1), np.asarray(meta["grid_idx"], dtype=int)
    D = len(obs)
    full_obs = D == spec["dim"]
    dtruth = None if full_obs else m6c_delay_truth(spec["system"], obs, ev["params"])
    res: dict[str, Any] = {"family": meta["family"], "b3": meta["b3"], "arms": {}}
    for name, a in meta["arms"].items():
        if name.startswith("_"):
            continue
        r: dict[str, Any] = {"error": a.get("error")}
        if f"pred_{name}" in o:
            p = o[f"pred_{name}"]
            if name in M65B_FULL_ARMS:
                r.update(_m65b_forecast(p, target, scale, full, hz, dt, H))
                r["vpt_grid_mean"] = _m6c_forecast(p[:, gi - 1], target, scale, gi, hz, dt,
                                                   H)["vpt_mean"]
            else:
                r.update(_m65b_forecast(p, target, scale, gi, hz, dt, H))
                r["vpt_grid_mean"] = r["vpt_mean"]
        if f"coef_{name}" in o:
            c = o[f"coef_{name}"]
            if full_obs and "terms" in a:
                r.update(_m6c_support(c, [tuple(t) for t in a["terms"]], truth, D))
            elif dtruth is not None and "term_names" in a:
                r.update(_m6c_support(c, a["term_names"], dtruth, D))
        for k in M65B_KEYS:
            if k in a:
                r[k] = a[k]
        res["arms"][name] = r
    if "_b3" in meta["arms"]:
        b = meta["arms"]["_b3"]
        res["b3_design"] = {"V": b["V"], "n_origins": b["n_origins"], "n_grid": len(b["grid"]),
                            "skipped": b["skipped"]}
    res["timings"] = meta["timings"]
    return {"m65b": res}
# ----------------------------------------------------------------------------- end M6.5b
# ----------------------------------------------------------------------------- M6.5a selection
M65A_SELECTORS = ("S1", "S2", "S3d", "S3r", "S4d", "S4r", "S5d", "S5r", "S7d", "S7r")


def _m65a_completed(pred, target, scale, idx, horizons):
    """Completed-case errors: per horizon the mean capped error over the forecasts that never
    failed (no non-finite step); NaN when every forecast failed."""
    e = _m6c_errors(pred, target[:, idx - 1], scale)
    good = np.all(np.isfinite(e), axis=1)
    pos = {int(s): i for i, s in enumerate(idx)}
    if not good.any():
        return {"score_completed": float("nan"), "n_completed": 0}
    ec = np.minimum(e[good], M6C_CAP)
    nr = [float(ec[:, pos[h]].mean()) for h in horizons if h in pos]
    return {"score_completed": float(np.mean(nr)), "n_completed": int(good.sum()),
            **{f"nrmse_completed_h{h}": v for h, v in zip([h for h in horizons if h in pos],
                                                          nr)}}


def _m65a_metrics(pred, ok, coef, terms, target, scale, idx, hz, dt, H, truth, D):
    # a failed rollout is NaN from its first invalid step on (the package convention); a
    # forecast whose status is not ok but whose saved states are all finite is charged whole
    pred = np.array(pred, dtype=np.float64)
    n_incons = 0
    if ok is not None:
        bad = ~np.asarray(ok, dtype=bool) & np.all(np.isfinite(pred), axis=(1, 2))
        pred[bad] = np.nan
        n_incons = int(bad.sum())
    r = _m6c_forecast(pred, target, scale, idx, hz, dt, H)
    # divergence: a forecast with any non-finite step (or a failed solver status)
    e = _m6c_errors(pred, target[:, idx - 1], scale)
    r["divergence_rate"] = float((~np.all(np.isfinite(e), axis=1)).mean())
    r["status_inconsistent"] = n_incons
    r.update(_m65a_completed(pred, target, scale, idx, hz))
    if coef is not None:
        r.update(_m6c_support(coef, [tuple(t) for t in terms], truth, D))
        r["n_terms"] = r["n_active"]
    else:
        r.update({"support_f1": 0.0, "support_precision": 0.0, "support_recall": 0.0,
                  "exact_recovery": 0.0, "coef_rel_error": float("nan"), "n_terms": None,
                  "refit_failed": True})
    return r


def m65a_oracles(cand) -> dict:
    """Evaluator-only oracles over the pool: O-F1 = max test support F1, ties -> min coefficient
    error, then pool order; O-fc = min test forecast score, ties -> pool order."""
    def ce(r):
        v = r.get("coef_rel_error")
        return v if isinstance(v, float) and np.isfinite(v) else float("inf")
    of1 = min(range(len(cand)), key=lambda i: (-cand[i]["support_f1"], ce(cand[i]), i))
    ofc = min(range(len(cand)), key=lambda i: (cand[i]["score"], i))
    return {"O-F1": of1, "O-fc": ofc}


def score_m65a(o, ev, truth, spec) -> dict[str, Any]:
    """Scores every pool candidate, every selector pick and the untuned defaults of the M6.5a
    adapter against the clean futures and the registry truth, and adds the evaluator-only
    oracles (docs/plans/M6.5.md §M6.5a 4, 5, 10). Failed forecasts are charged the cap from
    their first non-finite step and counted as divergent; completed-case errors are separate."""
    meta = json.loads(str(o["m65a_json"]))
    pairs, H, hz, dt = meta["pairs"], meta["H"], meta["horizons"], meta["dt"]
    clean = ev["clean_test"]
    D = clean.shape[-1]
    scale = np.maximum(np.asarray(ev["scale"]), metrics.SCALE_FLOOR)
    target = np.stack([clean[b, k + 1:k + 1 + H] for b, k in pairs])
    idx = np.asarray(o["pool_idx"], dtype=int)
    cand = []
    for i in range(meta["n_pool"]):
        cand.append(_m65a_metrics(o["pool_pred"][i], meta["ok"][i], meta["coef"][i],
                                  meta["terms"][i], target, scale, idx, hz, dt, H, truth, D))
        cand[-1]["refit_error"] = meta["errors"][i]
    sels: dict[str, Any] = {}
    for k in M65A_SELECTORS:
        p = meta["picks"].get(k, {})
        i = p.get("index")
        if not isinstance(i, int):
            sels[k] = {"error": p.get("error") or "no pick", "index": None}
            continue
        sels[k] = {"index": i, **cand[i], "wall_s": p.get("wall_s"),
                   "margin": (p.get("info") or {}).get("margin"),
                   "n_eligible": (p.get("info") or {}).get("n_eligible")}
    s6 = meta["S6"]
    if "pred_S6" in o and "coef" in s6:
        sels["S6"] = {"index": None, **_m65a_metrics(o["pred_S6"], s6["ok"], s6["coef"],
                                                     s6["terms"], target, scale, idx, hz, dt,
                                                     H, truth, D)}
    else:
        sels["S6"] = {"error": s6.get("error", "missing"), "index": None}
    orc = m65a_oracles(cand)
    for k, i in orc.items():
        sels[k] = {"index": i, **cand[i]}
    return {"m65a": {"n_pool": meta["n_pool"], "selectors": sels, "candidates": cand,
                     "identity": meta["identity"], "costs": meta["costs"],
                     "timings": meta["timings"],
                     "pool_exact_any": float(any(r["exact_recovery"] == 1.0 for r in cand))}}


Q08_SUPPORT_KEYS = ("exact_recovery", "support_f1", "support_precision", "support_recall",
                    "n_active", "false_pos", "false_neg", "coef_rel_error")


def score_q08(o, terms, truth, ev, D) -> dict[str, Any]:
    """Scores every fitted variant of the Q-08 adapter on the same truth (support metrics for
    the full candidate pool; test derivative and rollout metrics for the headline variants) and
    the threshold diagnostics (which terms a threshold keeps on the unthresholded ridge and LS
    coefficients, in each arm's threshold units)."""
    coefs = o["q08_coefs"]                       # (V, P, D)
    variants = json.loads(str(o["q08_variants_json"]))
    per = {k: [] for k in Q08_SUPPORT_KEYS}
    for v in range(coefs.shape[0]):
        if not np.all(np.isfinite(coefs[v])):
            for k in Q08_SUPPORT_KEYS:
                per[k].append(None)
            continue
        est = {}
        for i, tm in enumerate(terms):
            for d in range(D):
                est[(d, tm)] = est.get((d, tm), 0.0) + float(coefs[v, i, d])
        sm = metrics.support_metrics(est, truth)
        for k in Q08_SUPPORT_KEYS:
            per[k].append(sm[k])
    res: dict[str, Any] = {"n_variants": len(variants), "variants": per}
    head = [int(i) for i in o["q08_headline"]]
    hm = []
    stride = int(o["q08_stride"])
    for h, vi in enumerate(head):
        m: dict[str, Any] = {"variant": vi}
        m.update(metrics.derivative_error(o["q08_deriv_pred"][h], ev["dx_test"][:, ::stride]))
        if "q08_forecast" in o:
            tt = ev["t"][::stride]
            m.update(metrics.forecast_metrics(o["q08_forecast"][h],
                                              ev["clean_test"][:, ::stride], tt, ev["scale"]))
        hm.append(m)
    res["headline"] = hm
    # threshold diagnostics on the unthresholded coefficients (first STLSQ iterate)
    raw = o["q08_raw"]                           # (A, P, D), threshold units of each arm/alpha
    meta = json.loads(str(o["q08_raw_json"]))
    true_set = {k for k, v in truth.items() if abs(v) > metrics.ACTIVE_TOL}
    diag = []
    for a, mt in enumerate(meta):
        tau = float(mt["tau_default"])
        keep_true = keep_false = n_false = 0
        for i, tm in enumerate(terms):
            for d in range(D):
                on = abs(raw[a, i, d]) >= tau
                if (d, tm) in true_set:
                    keep_true += int(on)
                else:
                    n_false += 1
                    keep_false += int(on)
        diag.append({"true_kept": keep_true, "n_true": len(true_set), "false_kept": keep_false,
                     "n_false": n_false})
    res["first_iterate"] = diag
    # oracle threshold-unit diagnostic: true terms below the default threshold when measured
    # in physical units (|c|) and in normalized units (|c| * ||theta_j||_2)
    norms = o["q08_col_norms"]
    tau0 = float(o["q08_tau_default"])
    idx = {tm: i for i, tm in enumerate(terms)}
    phys = [abs(c) for (d, tm), c in truth.items() if tm in idx]
    normd = [abs(c) * float(norms[idx[tm]]) for (d, tm), c in truth.items() if tm in idx]
    res["truth_vs_threshold"] = {
        "tau_default": tau0,
        "true_below_tau_physical": int(sum(v < tau0 for v in phys)),
        "true_below_tau_normalized": int(sum(v < tau0 for v in normd)),
        "min_true_physical": float(min(phys)), "min_true_normalized": float(min(normd)),
        "col_norm_min": float(np.min(norms)), "col_norm_max": float(np.max(norms))}
    return res


# ----------------------------------------------------------------------------- M5b PDE cases
def prepare_pde(case: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    """Fields with explicit grid metadata. The adapter receives the observed training fields,
    the time grid, the spatial coordinates and periodic flags (fit.npz) and the clean test
    fields (query.npz, one per training member, for derivative-level scoring). True time
    derivatives of the test fields and the truth per member stay in the evaluator."""
    p = dict(case["params"])
    sys_overrides = p.pop("system", {})
    method = p.pop("method", {})
    cache = bool(p.pop("generator_cache", False))
    if p.pop("observed_test", False):
        # M6.5c: query.npz of a PDE case is the clean test field (derivative-level scoring);
        # an observed-only PDE protocol would need its own query design
        raise ValueError("observed_test is not supported for PDE cases: their query.npz holds "
                         "the clean test fields")
    pan = p.pop("panel", None)                   # M7 panel (see prepare); absent before M7
    if pan is not None:
        method = bench_panel.resolve_method(case["system"], method, pan)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    sysm = systems.REGISTRY[case["system"]]
    data = systems.generate(case["system"], case["seed"], sys_overrides, cache=cache)
    ndim = int(data["periodic"].size)
    dh = systems.data_hash(data)
    if pan is not None:
        data = _panel_pde_transform(data, pan, ndim)
    grid = {f"grid_{k}": data[f"grid_{k}"] for k in range(ndim)}
    np.savez(artifact_dir / "fit.npz", x_train=data["obs_train"], t=data["t"],
             periodic=data["periodic"], **grid)
    np.savez(artifact_dir / "query.npz", x_query=data["clean_test"])
    w = np.ones(())
    for k in range(ndim):                    # spatial cell weights (plan 8.4)
        c = data[f"grid_{k}"]
        if bool(data["periodic"][k]):
            wk = np.full(c.size, c[1] - c[0])
        else:
            dc = np.diff(c)
            wk = np.zeros(c.size)
            wk[:-1] += dc / 2
            wk[1:] += dc / 2
        w = np.multiply.outer(w, wk)
    ev = {"dx_test": data["dx_test"], "cell_weights": w}
    spec = {"system": case["system"], "kind": "pde", "dim": sysm.dim, "space_dims": ndim,
            "state_names": sysm.state_names, "method": method, "task": case["task"],
            "n_members": int(data["obs_train"].shape[0]),
            "dtype": case.get("dtype", "float64"), "timing": p.get("timing", {}),
            "fit_path": str(artifact_dir / "fit.npz"),
            "query_path": str(artifact_dir / "query.npz"),
            "output_path": str(artifact_dir / "output.npz"),
            "data_hash": dh, "generator": systems.GENERATOR_VERSION}
    if pan is not None:
        spec["bench"] = {**pan, "panel_version": bench_panel.PANEL_VERSION}
    (artifact_dir / "spec.json").write_text(json.dumps(spec, indent=1))
    return {"spec": spec, "evaluator": ev, "truth": systems.truth_for(case["system"],
                                                                     data["params"])}


def _panel_pde_transform(data: dict, pan: dict, ndim: int) -> dict:
    """Panel PDE resolution axes. train_stride k: every k-th time sample of the training fields
    (the clean test fields keep every sample: derivative-level scoring is per sample).
    space_stride k: every k-th grid point along every spatial axis of the training and test
    fields, the true test derivatives and the grid (a coarser observation grid of the same
    continuous solution; cell weights follow the strided grid). Library roles only otherwise."""
    k, ks = int(pan.get("train_stride", 1)), int(pan.get("space_stride", 1))
    if "train_fraction" in pan:
        raise ValueError("train_fraction is not defined for PDE panel cases")
    out = dict(data)
    if k != 1:
        out["obs_train"], out["t"] = data["obs_train"][:, ::k], data["t"][::k]
    if ks != 1:
        sp = (slice(None), slice(None)) + (slice(None, None, ks),) * ndim
        for key in ("obs_train", "clean_test", "dx_test"):
            out[key] = out[key][sp]
        for j in range(ndim):
            out[f"grid_{j}"] = data[f"grid_{j}"][::ks]
    return out


def _canon_pde(term) -> tuple:
    if not (isinstance(term, (list, tuple)) and term and term[0] == "pde" and len(term) == 4):
        raise ValueError(f"not a canonical PDE term: {term!r}")
    return ("pde", tuple(int(v) for v in term[1]), tuple(int(v) for v in term[2]), int(term[3]))


def weighted_derivative_error(pred, true, w) -> dict[str, float]:
    """Cell-weighted nRMSE of field time derivatives (plan 8.4): per channel
    sqrt(sum w (p - t)^2 / sum w) / weighted std(t), averaged over channels; pred/true
    (B, T, *space, D), w (*space) broadcast over members and times."""
    if pred.shape != true.shape:
        return {"deriv_nrmse": float("nan"), "deriv_finite": 0.0, "deriv_shape_mismatch": 1.0}
    if not np.all(np.isfinite(pred)):
        return {"deriv_nrmse": float("nan"), "deriv_finite": 0.0}
    ww = np.broadcast_to(w[None, None, ..., None], true.shape)
    sw = ww.sum(axis=tuple(range(true.ndim - 1)))
    mse = (ww * (pred - true) ** 2).sum(axis=tuple(range(true.ndim - 1))) / sw
    mean = (ww * true).sum(axis=tuple(range(true.ndim - 1))) / sw
    var = (ww * (true - mean) ** 2).sum(axis=tuple(range(true.ndim - 1))) / sw
    sd = np.maximum(np.sqrt(var), metrics.SCALE_FLOOR)
    return {"deriv_nrmse": float((np.sqrt(mse) / sd).mean()), "deriv_finite": 1.0}


PDE_SUPPORT_KEYS = ("exact_recovery", "support_f1", "support_precision", "support_recall",
                    "n_active", "false_pos", "false_neg", "coef_rel_error")


def score_pde(prep: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Support and coefficient metrics per member (a shared model is scored against every
    member's truth), averaged over members; per-member values are kept. Derivative error of
    the predicted field time derivative on the clean test fields (member i's model on member
    i's test field), cell-weighted."""
    spec, ev, truths = prep["spec"], prep["evaluator"], prep["truth"]
    out: dict[str, Any] = {"scoring_version": metrics.SCORING_VERSION}
    out_path = Path(spec["output_path"])
    if result.get("status") != "completed" or not out_path.exists():
        return out
    o = np.load(out_path, allow_pickle=False)
    terms = [_canon_pde(tm) for tm in json.loads(str(o["terms_json"]))]
    coef, D, B = o["coef"], spec["dim"], spec["n_members"]
    if coef.shape[0] != len(terms) or coef.shape[1] not in (D, B * D):
        out["adapter_contract_error"] = f"coef shape {coef.shape} vs {len(terms)} terms"
        return out
    per = []
    for b in range(B):
        blk = 0 if coef.shape[1] == D else b
        est = {}
        for i, tm in enumerate(terms):
            for d in range(D):
                est[(d, tm)] = est.get((d, tm), 0.0) + float(coef[i, blk * D + d])
        per.append(metrics.support_metrics(est, truths[b]))
    for k in PDE_SUPPORT_KEYS:
        out[k] = float(np.mean([m[k] for m in per]))
    out["representable"] = float(min(m["representable"] for m in per))
    out["n_true"] = per[0]["n_true"]
    if B > 1:
        out["members"] = {k: [m[k] for m in per] for k in PDE_SUPPORT_KEYS}
    out["shared_model"] = float(coef.shape[1] == D and B > 1)
    if "deriv_pred" in o:
        out.update(weighted_derivative_error(o["deriv_pred"], ev["dx_test"], ev["cell_weights"]))
    if spec.get("bench") is not None:          # M7 panel: bench-v1 per member, then the mean
        bm = [bench.discovery(coef[:, (0 if coef.shape[1] == D else b) * D:
                                  (0 if coef.shape[1] == D else b) * D + D], terms, truths[b], D)
              for b in range(B)]
        out["bench"] = {"bench_scoring_version": bench.BENCH_SCORING_VERSION,
                        **{k: float(np.mean([m[k] for m in bm]))
                           for k in sorted(set.intersection(*[set(m) for m in bm]))}}
        if "deriv_nrmse" in out:
            out["bench"]["deriv_nrmse"] = out["deriv_nrmse"]
            out["bench"]["deriv_finite"] = out["deriv_finite"]
    return out
