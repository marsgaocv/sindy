"""M6.5a model-selection study: the bench-side selectors (docs/plans/M6.5.md §M6.5a).

Every selector here is a function of candidate tables (sindy.select.evaluate output) and the
VALIDATION observations only. None receives truth, test data or evaluator arrays; the adapter
(adapters/m65a_selection.py) calls them before any test data are touched, and
tests/bench/test_m65a_selectors.py checks that poisoning the test data leaves every pick unchanged.

Selectors (table T1 = validation trajectory as one unit; T3 = the same trajectory cut into 3
contiguous equal blocks, same pool and training fits):
  S1  derivative, tolerance 5 %        (= production objective="discovery")       T1
  S2  rollout,    tolerance 5 %        (= production objective="forecasting")     T1
  S3d / S3r  derivative / rollout, min (exact ties only, then the production tie-break)  T1
  S4d / S4r  derivative / rollout, 1-SE over the 3 blocks                          T3
  S5d / S5r  derivative / rollout, noise-floor SE rule (below)                     T1
The noise-floor rule (plan §6): per channel sigma_j^2 = mean((Δ⁴x_j)²)/70 from the validation
observations (fourth differences: Var(Δ⁴e) = C(8,4) σ² = 70 σ² for white noise e).
  derivative: L_fl = mean_j sigma_j² W / (h² s_d,j²), W = Σw² of the interior stencil of the
              fixed reference (from a unit impulse), n_eff = N_valid·D/ℓ, ℓ = 2·reach(ref)+1,
              margin = max(L_fl·sqrt(2/n_eff), ABS_TOL)
  rollout:    L_fl = sqrt(mean_j sigma_j²/s_x,j²), n_eff = n_origins·D,
              margin = max(L_fl/sqrt(2·n_eff), ABS_TOL)
  eligible L_i <= L_best + margin; tie-break = production (fewest terms, largest sparsity
  parameter, pool order).
  S7d / S7r  paired-difference SE rule (added before the v1 freeze, lead request after the
       draft smoke): per validation sample k (derivative) or rollout origin m (rollout) the
       loss of candidate i minus that of the T1 best, from the T1 training fits;
       derivative: block means over consecutive blocks of ell = 2·reach(ref)+1 samples
       (remainder dropped), SE_i = std(block means, ddof=1)/sqrt(n_blocks); rollout:
       SE_i = std over origins (ddof=1)/sqrt(M). Eligible: mean difference <= max(SE_i,
       ABS_TOL) (z = 1; the best is always eligible); production tie-break.            T1
"""
from __future__ import annotations

import math
import time

import numpy as np

from sindy import select as sel

SELECTORS = ("S1", "S2", "S3d", "S3r", "S4d", "S4r", "S5d", "S5r", "S7d", "S7r")
FOURTH_DIFF_VAR = math.comb(8, 4)          # 70


def noise_variance(x) -> np.ndarray:
    """Per-channel white-noise variance estimate sigma_j^2 = mean((Δ⁴x_j)²)/70 of one
    trajectory x (N, D). Smooth signals contribute O(h^8) only."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 5:
        raise ValueError("need a (N >= 5, D) trajectory")
    d4 = np.diff(x, n=4, axis=0)
    return np.mean(d4 ** 2, axis=0) / FOURTH_DIFF_VAR


def reference_stencil(ref=None, n: int = 64) -> np.ndarray:
    """Interior stencil w of the reference differentiation at unit step (x'_i = Σ_k w_k
    x_{i+k} / h), read off its response to a unit impulse."""
    ref = sel.DEFAULT_REFERENCE if ref is None else ref
    r = sel.reach(ref, 1.0)
    if n < 4 * r + 3:
        n = 4 * r + 3
    m = n // 2
    e = np.zeros((n, 1))
    e[m] = 1.0
    xd = ref.apply(e, 1.0)[0][:, 0]
    # output row i reads x_{i-r..i+r}: the impulse at m is seen by rows m-r..m+r with weight
    # w_{m-i}; reversed, that is w_{-r..r}
    resp = xd[m - r:m + r + 1]
    w = resp[::-1]
    return w


def reference_W(ref=None) -> float:
    return float(np.sum(reference_stencil(ref) ** 2))


def _tiebreak_key(table, i):
    sp = sel._f(table[i].get("sparsity"))
    return (table[i]["n_terms"], -sp if np.isfinite(sp) else 0.0, i)


def _losses(table, col):
    loss = np.array([sel._f(r.get(col)) for r in table], dtype=np.float64)
    ok = np.isfinite(loss) & np.array([r.get("failed") is None for r in table])
    return loss, ok


def noise_floor_margin(criterion, x_valid, dt, s_x, s_d, n_origins, ref=None) -> dict:
    """Margin of the noise-floor SE rule from the validation observations x_valid (N, D),
    the step dt, the training scales s_x, s_d (sindy.select._scales) and, for the rollout
    criterion, the number of rollout origins of the table."""
    ref = sel.DEFAULT_REFERENCE if ref is None else ref
    x_valid = np.asarray(x_valid, dtype=np.float64)
    N, D = x_valid.shape
    s2 = noise_variance(x_valid)
    s_x, s_d = np.asarray(s_x, float), np.asarray(s_d, float)
    if criterion == "derivative":
        W = reference_W(ref)
        ell = 2 * sel.reach(ref, float(dt)) + 1
        floor = float(np.mean(s2 * W / (dt ** 2 * s_d ** 2)))
        n_eff = N * D / ell
        margin = max(floor * math.sqrt(2.0 / n_eff), sel.ABS_TOL)
        return {"floor": floor, "n_eff": n_eff, "margin": margin, "W": W, "ell": ell,
                "sigma2": s2.tolist()}
    if criterion == "rollout":
        floor = float(math.sqrt(np.mean(s2 / s_x ** 2)))
        n_eff = int(n_origins) * D
        margin = max(floor / math.sqrt(2.0 * n_eff), sel.ABS_TOL) if n_eff > 0 else sel.ABS_TOL
        return {"floor": floor, "n_eff": n_eff, "margin": margin, "sigma2": s2.tolist()}
    raise ValueError(f"criterion must be 'derivative' or 'rollout', got {criterion!r}")


def select_noise_floor(table, criterion, x_valid, dt, s_x, s_d, ref=None):
    """S5: eligible L_i <= L_best + noise-floor margin, production tie-break. (index, info)."""
    col = sel.CRITERIA[criterion][0]
    loss, ok = _losses(table, col)
    if not ok.any():
        return None, {"criterion": criterion, "rule": "noise_floor", "reason": "no finite score"}
    best = int(np.flatnonzero(ok)[np.argmin(loss[ok])])
    n_org = int(table[best].get("rollout_members") or 0)
    nf = noise_floor_margin(criterion, x_valid, dt, s_x, s_d, n_org, ref)
    bound = loss[best] + nf["margin"]
    elig = np.flatnonzero(ok & (loss <= bound))
    chosen = int(min(elig, key=lambda i: _tiebreak_key(table, i)))
    return chosen, {"criterion": criterion, "rule": "noise_floor", "best_index": best,
                    "best_score": float(loss[best]), "bound": float(bound),
                    "n_eligible": int(elig.size), "chosen_score": float(loss[chosen]), **nf}


def per_unit_losses(model, x_valid, dt, s_x, s_d, horizons, n_origins, bound, ref=None):
    """Per-sample derivative losses l_k = mean_j r_kj^2 and per-origin rollout errors e_m of
    one fitted candidate on one validation trajectory, computed exactly as
    sindy.select._unit_scores computes the derivative and rollout criteria (the criteria are
    their means). Validation observations, training scales and the model only."""
    ref = sel.DEFAULT_REFERENCE if ref is None else ref
    x = np.asarray(x_valid, dtype=np.float64)
    xd, xu = ref.apply(x, dt)
    keep = np.all(np.isfinite(xd), axis=1)
    with np.errstate(all="ignore"):
        pred = model.library.transform(xu) @ model.coefficients()
    r = (pred - xd)[keep] / s_d
    lk = np.mean(np.where(np.isfinite(r), r ** 2, sel.MAX_ERROR ** 2), axis=1)
    tg = sel._seg_times(dt, x.shape[0])
    hmax = max(horizons)
    org = sel._origins(x.shape[0], hmax, n_origins)
    if not org.size:
        return lk, np.zeros(0)
    f = sel._rhs(model)
    idx = org[:, None] + np.arange(hmax + 1)[None, :]
    paths = sel._rk4_paths(f, x[org], tg[idx], None)
    bad = sel._bad_rows(paths, bound)
    with np.errstate(all="ignore"):
        se = np.mean(((paths - x[idx]) / s_x) ** 2, axis=2)
    se = np.where(bad, sel.MAX_ERROR ** 2, se)
    csum = np.cumsum(se[:, 1:], axis=1)
    em = []
    for hz in horizons:
        e = np.sqrt(csum[:, hz - 1] / hz)
        em.append(np.where(bad[:, hz], sel.MAX_ERROR, np.minimum(e, sel.MAX_ERROR)))
    return lk, np.mean(np.stack(em), axis=0)


def select_paired_se(table, per, criterion, ell):
    """S7: paired-difference SE rule. per[i] = per-sample (derivative) or per-origin (rollout)
    losses of candidate i (None for a failed candidate); best = argmin of the T1 column.
    Derivative differences are averaged over consecutive blocks of `ell` samples first."""
    col = sel.CRITERIA[criterion][0]
    loss, ok = _losses(table, col)
    ok &= np.array([p is not None for p in per])
    if not ok.any():
        return None, {"criterion": criterion, "rule": "paired_se", "reason": "no finite score"}
    best = int(np.flatnonzero(ok)[np.argmin(loss[ok])])
    pb = np.asarray(per[best], dtype=np.float64)
    elig, se_all, md_all = [], {}, {}
    for i in np.flatnonzero(ok):
        d = np.asarray(per[i], dtype=np.float64) - pb
        if criterion == "derivative":
            nb = d.size // ell
            u = d[:nb * ell].reshape(nb, ell).mean(axis=1)
        else:
            u = d
        n = u.size
        se = float(np.std(u, ddof=1) / np.sqrt(n)) if n >= 2 else float("inf")
        md = float(np.mean(d))
        se_all[int(i)], md_all[int(i)] = se, md
        if i == best or md <= max(se, sel.ABS_TOL):
            elig.append(int(i))
    chosen = int(min(elig, key=lambda i: _tiebreak_key(table, i)))
    return chosen, {"criterion": criterion, "rule": "paired_se", "best_index": best,
                    "best_score": float(loss[best]), "n_eligible": len(elig),
                    "chosen_score": float(loss[chosen]), "chosen_mean_diff": md_all[chosen],
                    "chosen_se": se_all[chosen], "ell": int(ell) if criterion == "derivative"
                    else None, "n_units": int(pb.size // ell if criterion == "derivative"
                                              else pb.size)}


def run_selectors(T1, T3, x_valid, dt, s_x, s_d, ref=None, paired=None) -> dict:
    """All table selectors. Inputs: the two candidate tables, the validation observations,
    the training scales and (for S7) the per-sample / per-origin validation losses of the T1
    fits, paired = {"derivative": [...], "rollout": [...]}; nothing else.
    Returns {id: {"index", "info", "wall_s"}}."""
    ref_ = sel.DEFAULT_REFERENCE if ref is None else ref
    ell = 2 * sel.reach(ref_, float(dt)) + 1
    plan = {
        "S1": lambda: sel.select(T1, "derivative", "tolerance"),
        "S2": lambda: sel.select(T1, "rollout", "tolerance"),
        "S3d": lambda: sel.select(T1, "derivative", "min"),
        "S3r": lambda: sel.select(T1, "rollout", "min"),
        "S4d": lambda: sel.select(T3, "derivative", "1se"),
        "S4r": lambda: sel.select(T3, "rollout", "1se"),
        "S5d": lambda: select_noise_floor(T1, "derivative", x_valid, dt, s_x, s_d, ref),
        "S5r": lambda: select_noise_floor(T1, "rollout", x_valid, dt, s_x, s_d, ref),
    }
    if paired is not None:
        plan["S7d"] = lambda: select_paired_se(T1, paired["derivative"], "derivative", ell)
        plan["S7r"] = lambda: select_paired_se(T1, paired["rollout"], "rollout", ell)
    out = {}
    for k, f in plan.items():
        t0 = time.perf_counter()
        try:
            i, info = f()
            out[k] = {"index": i, "info": info}
        except Exception as exc:                                    # noqa: BLE001
            out[k] = {"index": None, "error": f"{type(exc).__name__}: {exc}"}
        out[k]["wall_s"] = time.perf_counter() - t0
    return out
