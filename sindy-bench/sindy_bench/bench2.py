"""SINDy-Bench per-case metrics, scoring version `bench-v2` (docs/bench/SINDY_BENCH_PROTOCOL_v2.md).

Delta to bench-v1 (sindy_bench/bench.py, unchanged and still computed beside this block):
* M7-R6: forecast errors, the VPT threshold and CAP are normalised by the evaluator-only
  reference scale (`refscale.py`, seed-independent) instead of the case's training scale. The
  training scale is recorded as `scale_v1` for traceability; `metrics.bench` keeps the complete
  bench-v1 values computed with it.
* M7-R15: the two trajectory events are reported separately and named for what they are:
  `forecast_nonfinite_rate` = trajectories that fail (a non-finite sample, or a shape mismatch;
  bench-v1 `failure_rate`) - the primary forecast failure rate; `forecast_cap_rate` =
  trajectories that stay finite but whose normalised error exceeds CAP at some sample (a
  threshold event that depends on the scale, not a blow-up). The two are disjoint; bench-v1
  `divergence_rate` = their sum and is not reported under bench-v2.
Every other definition (nRMSE horizons, aggregation order, VPT and censoring, CAP charging of
failed samples, completed-trajectory errors, discovery and PDE metrics) is bench-v1's, computed
by the same functions.
* M7-R16 (as it affects the bench scorer): every ranked VPT is computed on every sample (panel
  forecasts) or every step (history / context arms); the m6c pool candidates' VPT uses the saved
  pool grid and is labelled `vpt_resolution` so it is never compared with an arm's VPT.
"""
from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np

from . import bench, metrics

BENCH2_SCORING_VERSION = "bench-v2"
CAP = bench.CAP
RENAMED = {"failure_rate": "forecast_nonfinite_rate"}


def trajectory_events(pred, true, scale) -> tuple[np.ndarray, np.ndarray]:
    """Per trajectory: (nonfinite, cap) boolean arrays (B,). nonfinite = any non-finite sample
    after the origin or a shape mismatch; cap = finite throughout but e > CAP at some sample.
    Same e as bench.forecast (samples k = 1..T-1, RMS over channels of the scaled error)."""
    pred = np.asarray(pred, dtype=np.float64)
    B = true.shape[0]
    if pred.shape != true.shape:
        return np.ones(B, dtype=bool), np.zeros(B, dtype=bool)
    s = np.maximum(np.asarray(scale, dtype=np.float64), metrics.SCALE_FLOOR)
    with np.errstate(invalid="ignore", over="ignore"):
        e = np.sqrt(np.mean(((pred[:, 1:] - true[:, 1:]) / s) ** 2, axis=-1))
    nonfinite = ~np.all(np.isfinite(e), axis=1)
    with np.errstate(invalid="ignore"):
        cap = ~nonfinite & np.any(np.where(np.isfinite(e), e, 0.0) > CAP, axis=1)
    return nonfinite, cap


def forecast(pred, true, t, scale, scale_v1) -> dict[str, Any]:
    """bench.forecast at the reference scale with the R15 event names (module docstring)."""
    out = bench.forecast(pred, true, t, scale)
    out.pop("failure_rate")
    out.pop("divergence_rate")
    nonfinite, cap = trajectory_events(pred, true, scale)
    out["forecast_nonfinite_rate"] = float(nonfinite.mean())
    out["forecast_cap_rate"] = float(cap.mean())
    out["n_nonfinite"], out["n_cap"] = int(nonfinite.sum()), int(cap.sum())
    out["vpt_resolution"] = "every_sample"
    out["scale"] = np.asarray(scale, dtype=np.float64).tolist()
    out["scale_v1"] = np.asarray(scale_v1, dtype=np.float64).tolist()
    return out


def ode(o, ev, v1_bench: dict, spec: dict) -> dict[str, Any]:
    """bench-v2 block of a panel ODE/map case: the scale-free bench-v1 values (discovery,
    derivative error, oracle) unchanged, the forecast block re-scored at the reference scale."""
    b = {k: copy.deepcopy(v) for k, v in v1_bench.items() if k != "forecast"}
    b["bench_scoring_version"] = BENCH2_SCORING_VERSION
    if "forecast" in o:
        b["forecast"] = forecast(o["forecast"], ev["clean_test"], ev["t"], ev["scale_ref"],
                                 ev["scale"])
        e = v1_bench.get("forecast", {}).get("energy_drift_max_rel", "absent")
        if e != "absent":                                   # scale-free; same value as v1
            b["forecast"]["energy_drift_max_rel"] = e
    return b


def pde(v1_bench: dict) -> dict[str, Any]:
    """PDE cases are discovery-only and scale-free: the bench-v1 values under bench-v2."""
    return {**copy.deepcopy(v1_bench), "bench_scoring_version": BENCH2_SCORING_VERSION}


def m6c(o, ev, truth, spec) -> dict[str, Any]:
    """History / context cases (evaluate.score_m6c) at the reference scale of the observed
    channels, with the R15 names: per arm `forecast_nonfinite_rate` (score_m6c `failure_rate`)
    and `forecast_cap_rate`."""
    from . import evaluate                       # local: evaluate imports bench, not bench2
    meta = json.loads(str(o["m6c_json"]))
    obs, pairs, H = meta["observed"], meta["pairs"], meta["H"]
    res = evaluate.score_m6c(o, {**ev, "scale": ev["scale_ref"]}, truth, spec)["m6c"]
    clean = ev["clean_test"]
    scale = np.maximum(np.asarray(ev["scale_ref"])[obs], metrics.SCALE_FLOOR)
    target = np.stack([clean[b, k + 1:k + 1 + H][:, obs] for b, k in pairs])
    Tc, Hc = meta["Tc"], meta["Hc"]
    ctgt = np.stack([clean[b, Tc:Tc + Hc][:, obs] for b in range(clean.shape[0])])
    for name, r in res["arms"].items():
        if "failure_rate" in r:
            r["forecast_nonfinite_rate"] = r.pop("failure_rate")
        if f"pred_{name}" in o and "score" in r:
            tg = ctgt if name in ("CX0", "CXT", "CB0", "CB1") else target
            p = np.asarray(o[f"pred_{name}"], dtype=np.float64)
            # prepend the origin so trajectory_events sees samples 1..H as bench.forecast does
            pad = np.zeros((p.shape[0], 1, p.shape[2]))
            nonfinite, cap = trajectory_events(np.concatenate([pad, p], axis=1),
                                               np.concatenate([pad, tg], axis=1)
                                               if p.shape == tg.shape else tg, scale)
            r["forecast_cap_rate"] = float(cap.mean())
            r["vpt_resolution"] = "every_step"
    for c in (res.get("pool") or {}).get("candidates", []):
        if "failure_rate" in c:
            c["forecast_nonfinite_rate"] = c.pop("failure_rate")
    if res.get("pool"):                           # M7-R16: never compare with the arms' VPT
        res["pool"]["vpt_resolution"] = "pool_grid (diagnostic only; not comparable with arm VPT)"
    res["scale"] = scale.tolist()
    res["scale_v1"] = np.maximum(np.asarray(ev["scale"])[obs], metrics.SCALE_FLOOR).tolist()
    return {"bench_scoring_version": BENCH2_SCORING_VERSION, "m6c": res}
