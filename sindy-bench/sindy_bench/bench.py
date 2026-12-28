"""Frozen SINDy-Bench per-case metrics (scoring version `bench-v1`), docs/bench/SINDY_BENCH_PROTOCOL.md §6.

Computed by the evaluator for panel cases only (spec["bench"] set by evaluate.prepare from the
opt-in `panel` key), in addition to the unchanged score-v1 keys, under out["bench"]. Pure NumPy.

Discovery (canonical physical basis, ACTIVE_TOL = metrics.ACTIVE_TOL absolute):
  support precision / recall / F1 / exact recovery over (output, term) pairs; empty support is
  flagged separately (`empty_support`; precision is then 0 against a nonempty truth);
  `coef_err_true_rel` = ||C_hat - C||_F over the true support / ||C||_F (relative, nonzero
  truth); `coef_err_false_abs` = ||C_hat||_F over every term outside the true support
  (absolute, zero truth); `coef_rel_error` (score-v1 union definition) is kept.
Forecast (per forecast-set trajectory b, aligned samples k = 1..T-1 after the origin):
  e_bk = sqrt(mean_d ((xhat_bkd - x_bkd) / s_d)^2), s = frozen per-channel training scale of
  the clean training data (lower bound metrics.SCALE_FLOOR); a trajectory is *failed* from its
  first non-finite sample (or on a shape mismatch) and every later sample is charged CAP; finite
  errors are capped at CAP. nRMSE_b(h) = sqrt(mean_{k <= n_h} e_bk^2) with n_h =
  max(1, round(h (T - 1))) for the horizon fractions HORIZONS; the case value is the mean over
  trajectories (failures charged), `score` = mean over horizons. VPT_b = time of the first k with
  e_bk > VPT_THRESHOLD (a failed sample counts as a crossing), censored at the final horizon
  (`vpt_censored_frac`). `failure_rate` (non-finite), `divergence_rate` (failed or e > CAP at
  any sample). Completed-trajectory errors (`completed_*`, trajectories with no failure) are
  reported separately and never replace the charged values.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from . import metrics

BENCH_SCORING_VERSION = "bench-v1"
CAP = 10.0                       # error cap and charge for a failed sample (= select.MAX_ERROR)
HORIZONS = (0.1, 0.25, 0.5, 1.0)  # fractions of the forecast window
SUPPORT_KEYS = ("support_precision", "support_recall", "support_f1", "exact_recovery",
                "n_active", "n_true", "false_pos", "false_neg", "coef_rel_error",
                "coef_err_true_rel", "coef_err_false_abs", "empty_support", "representable")


def support(est: dict, truth: dict) -> dict[str, Any]:
    m = metrics.support_metrics(est, truth)
    true_active = {k for k, v in truth.items() if abs(v) > metrics.ACTIVE_TOL}
    tnorm = float(np.sqrt(sum(truth[k] ** 2 for k in true_active)))
    on = np.array([est.get(k, 0.0) - truth[k] for k in true_active])
    off = np.array([v for k, v in est.items() if k not in true_active])
    m["coef_err_true_rel"] = float(np.sqrt((on ** 2).sum()) / tnorm) if tnorm else float("nan")
    m["coef_err_false_abs"] = float(np.sqrt((off ** 2).sum())) if off.size else 0.0
    m["empty_support"] = float(m["n_active"] == 0)
    return {k: m[k] for k in SUPPORT_KEYS}


def _est(coef, terms, D, block=0):
    est: dict = {}
    for i, tm in enumerate(terms):
        for d in range(D):
            est[(d, tm)] = est.get((d, tm), 0.0) + float(coef[i, block * D + d])
    return est


def discovery(coef, terms, truth, D) -> dict[str, Any]:
    """Mean over the blocks of an independent-mode coefficient matrix (P, B*D)."""
    if not np.all(np.isfinite(coef)):
        return {"coef_finite": 0.0}
    per = [support(_est(coef, terms, D, b), truth) for b in range(coef.shape[1] // D)]
    out = {k: float(np.mean([p[k] for p in per])) for k in SUPPORT_KEYS}
    out["coef_finite"] = 1.0
    return out


def forecast(pred, true, t, scale) -> dict[str, Any]:
    """pred/true (B, T, D) including the origin at k = 0; t (T,)."""
    pred = np.asarray(pred, dtype=np.float64)
    B, T = true.shape[0], true.shape[1]
    if pred.shape != true.shape:
        e = np.full((B, T - 1), np.inf)
        bad = np.ones((B, T - 1), dtype=bool)
        mismatch = 1.0
    else:
        s = np.maximum(np.asarray(scale, dtype=np.float64), metrics.SCALE_FLOOR)
        with np.errstate(invalid="ignore", over="ignore"):
            z = (pred[:, 1:] - true[:, 1:]) / s
            e = np.sqrt(np.mean(z ** 2, axis=-1))
        bad = np.logical_or.accumulate(~np.isfinite(e), axis=1)
        mismatch = 0.0
    ec = np.where(bad, CAP, np.minimum(np.where(bad, 0.0, e), CAP))
    failed = bad.any(axis=1)
    with np.errstate(invalid="ignore"):
        div = failed | np.any(np.where(bad, False, e > CAP), axis=1)
    out: dict[str, Any] = {"n_forecasts": int(B), "shape_mismatch": mismatch,
                           "failure_rate": float(failed.mean()),
                           "divergence_rate": float(div.mean())}
    nr = []
    for h in HORIZONS:
        n = max(1, int(round(h * (T - 1))))
        v = np.sqrt(np.mean(ec[:, :n] ** 2, axis=1))
        out[f"nrmse_h{h:g}"] = float(v.mean())
        nr.append(out[f"nrmse_h{h:g}"])
        ok = ~failed
        out[f"completed_nrmse_h{h:g}"] = float(v[ok].mean()) if ok.any() else None
    out["score"] = float(np.mean(nr))
    done = [out[f"completed_nrmse_h{h:g}"] for h in HORIZONS]
    out["completed_score"] = float(np.mean(done)) if done[0] is not None else None
    out["n_completed"] = int((~failed).sum())
    vpt, cens = [], []
    for b in range(B):
        hit = np.nonzero(ec[b] > metrics.VPT_THRESHOLD)[0]
        vpt.append(float(t[hit[0] + 1] - t[0]) if hit.size else float(t[-1] - t[0]))
        cens.append(not hit.size)
    out["vpt_mean"], out["vpt_censored_frac"] = float(np.mean(vpt)), float(np.mean(cens))
    out["vpt"] = vpt
    if mismatch == 0.0:                         # per-channel nRMSE over the full window
        with np.errstate(invalid="ignore", over="ignore"):
            zc = np.where(bad[..., None], CAP, np.minimum(np.abs(np.where(
                bad[..., None], 0.0, z)), CAP))
        out["nrmse_channel_h1"] = np.sqrt(np.mean(zc ** 2, axis=(0, 1))).tolist()
    return out


def energy_drift(pred, energy) -> float | None:
    """max over completed trajectories and samples of |H(xhat_k) - H(xhat_0)| / |H(xhat_0)|."""
    ok = np.all(np.isfinite(pred), axis=(1, 2))
    if not ok.any():
        return None
    h = energy(pred[ok])                         # (B_ok, T)
    return float(np.max(np.abs(h - h[:, :1]) / np.maximum(np.abs(h[:, :1]), 1e-300)))


def oracle(pool_coef, terms, truth, D, chosen) -> dict[str, Any]:
    """Evaluator-only post hoc diagnostic over the saved selection pool (training-block fits of
    every candidate): the best support F1 (ties -> lower coef_err_true_rel, then pool order) and
    the gap to the candidate the selector chose. Never used for ranking or for settings."""
    rows = []
    for c in pool_coef:
        rows.append(support(_est(c, terms, D), truth) if np.all(np.isfinite(c)) else None)
    ok = [i for i, r in enumerate(rows) if r is not None]
    if not ok:
        return {"pool_n": len(rows), "pool_n_ok": 0}
    best = min(ok, key=lambda i: (-rows[i]["support_f1"], rows[i]["coef_err_true_rel"], i))
    out = {"pool_n": len(rows), "pool_n_ok": len(ok), "oracle_index": int(best),
           "oracle_support_f1": rows[best]["support_f1"],
           "oracle_exact_recovery": rows[best]["exact_recovery"],
           "pool_exact_any": float(any(rows[i]["exact_recovery"] == 1.0 for i in ok))}
    if isinstance(chosen, int) and 0 <= chosen < len(rows) and rows[chosen] is not None:
        out["chosen_index"] = int(chosen)
        out["chosen_pool_support_f1"] = rows[chosen]["support_f1"]
        out["oracle_gap_f1"] = rows[best]["support_f1"] - rows[chosen]["support_f1"]
    return out
