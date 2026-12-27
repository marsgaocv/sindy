"""Scoring (scoring version `score-v1`). Pure NumPy; evaluator-side only.

Declared rules (frozen with the protocol):
* activity: a coefficient is active if |c| > ACTIVE_TOL (absolute, after mapping to the
  canonical basis in original physical units);
* support metrics are computed over (output, term) pairs; truth terms the method's library
  cannot represent count as false negatives; method terms absent from the truth basis count as
  false positives when active;
* coefficient error: relative Frobenius ||C_hat - C||_F / ||C||_F over the union of terms
  (truth nonzero by construction for every registered system);
* derivative error: RMSE per channel / std of the true derivative, averaged over channels;
* forecast error e(t) = sqrt(mean_d ((xhat_d - x_d) / scale_d)^2) with scale the frozen
  training per-channel std (lower bound 1e-8); VPT = first t with e(t) > VPT_THRESHOLD,
  censored (= horizon, flagged) if never crossed; non-finite forecasts are failures.
"""
from __future__ import annotations

from typing import Any

import numpy as np

SCORING_VERSION = "score-v1"
ACTIVE_TOL = 1e-8
VPT_THRESHOLD = 0.5
SCALE_FLOOR = 1e-8


def support_metrics(est: dict, truth: dict) -> dict[str, Any]:
    est_active = {k for k, v in est.items() if abs(v) > ACTIVE_TOL}
    true_active = {k for k, v in truth.items() if abs(v) > ACTIVE_TOL}
    tp = len(est_active & true_active)
    fp = len(est_active - true_active)
    fn = len(true_active - est_active)
    prec = tp / (tp + fp) if tp + fp else (1.0 if not true_active else 0.0)
    rec = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    keys = set(est) | set(truth)
    diff = np.array([est.get(k, 0.0) - truth.get(k, 0.0) for k in keys])
    tnorm = np.sqrt(sum(v * v for v in truth.values()))
    return {"support_precision": prec, "support_recall": rec, "support_f1": f1,
            "exact_recovery": float(est_active == true_active), "n_active": len(est_active),
            "n_true": len(true_active), "false_pos": fp, "false_neg": fn,
            "coef_rel_error": float(np.sqrt((diff ** 2).sum()) / tnorm),
            "representable": float(all(k in est for k in true_active))}


def derivative_error(pred: np.ndarray, true: np.ndarray) -> dict[str, float]:
    d = true.shape[-1]
    p, t = pred.reshape(-1, d), true.reshape(-1, d)
    if not np.all(np.isfinite(p)):
        return {"deriv_nrmse": float("nan"), "deriv_finite": 0.0}
    rmse = np.sqrt(((p - t) ** 2).mean(axis=0))
    sd = np.maximum(t.std(axis=0), SCALE_FLOOR)
    return {"deriv_nrmse": float((rmse / sd).mean()), "deriv_finite": 1.0}


def forecast_metrics(pred: np.ndarray, true: np.ndarray, t: np.ndarray, scale: np.ndarray,
                     horizons=(0.1, 0.25, 0.5, 1.0), weights: np.ndarray | None = None
                     ) -> dict[str, Any]:
    """pred/true: (B, T, ..., D). Horizons are fractions of the forecast window."""
    scale = np.maximum(scale, SCALE_FLOOR)
    out: dict[str, Any] = {}
    finite = np.isfinite(pred).all(axis=tuple(range(1, pred.ndim)))
    out["forecast_failure_rate"] = float(1 - finite.mean())
    if pred.shape != true.shape:
        out["forecast_failure_rate"] = 1.0
        out["forecast_shape_mismatch"] = 1.0
        return out
    z = (pred - true) / scale
    # error per (trajectory, time): mean over space (cell weights) and channels
    axes = tuple(range(2, z.ndim))
    if weights is not None:
        err = np.sqrt((z ** 2 * weights[..., None]).sum(axis=axes) /
                      (weights.sum() * z.shape[-1]))
    else:
        err = np.sqrt((z ** 2).mean(axis=axes))            # (B, T)
    T = len(t)
    for hfrac in horizons:
        n = max(1, int(round(hfrac * (T - 1))))
        e = err[finite, 1:n + 1] if finite.any() else np.full((1, 1), np.nan)
        out[f"forecast_nrmse_h{hfrac:g}"] = float(np.sqrt((e ** 2).mean())) if e.size else \
            float("nan")
    vpts, censored = [], []
    for b in range(err.shape[0]):
        if not finite[b]:
            vpts.append(0.0)
            censored.append(False)
            continue
        above = np.nonzero(err[b, 1:] > VPT_THRESHOLD)[0]
        if above.size:
            vpts.append(float(t[above[0] + 1] - t[0]))
            censored.append(False)
        else:
            vpts.append(float(t[-1] - t[0]))
            censored.append(True)
    out["vpt_mean"] = float(np.mean(vpts))
    out["vpt_censored_frac"] = float(np.mean(censored))
    return out
