"""Q-08b (M5) helper: STLSQ on the normalized design with the ridge penalty in either
coordinate system (preregistration research/m5/Q08B_PROTOCOL.md, protocol m5-q08b-v1).

Notation (per fit): Θ (N, P) is the library on the training data, D = diag(‖θ_j‖₂) its column
norms (all nonzero: the package refuses zero columns under normalization), X = Θ D⁻¹ the
normalized design and z = D c the coefficients on it. Threshold units stay "normalized" (the
package default, D-0017): a term is kept while |z_j| ≥ τ.

  R1  penalty α‖z‖²          the current package behaviour, sindy.STLSQ(normalize_columns=True)
  R2  penalty α‖D⁻¹z‖²       = α‖c‖², i.e. ridge on the original coefficients

R2 is solved on the normalized design X (same conditioning as R1); only the penalty matrix
changes from αI to α·diag(w) with w_j = 1/‖θ_j‖₂². Everything else (support iteration,
convergence rule, certified Gram-Cholesky with corrected semi-normal step, SVD fallback,
unbiasing by least squares) mirrors `sindy.optimizers._stlsq` line by line, and for w ≡ 1
(R1) or α = 0 it performs the identical floating-point operations (tested bitwise).

Nothing here changes `src/sindy`; package internals are only called. `orig_coords_reference`
is an independent, deliberately simple STLSQ in original coordinates (ridge α‖c‖² via an
augmented least-squares problem, per-column thresholds τ/‖θ_j‖₂) used for the identity check.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sindy import optimizers as _o

PENALTIES = ("normalized", "original")       # R1, R2


def _solve_block_w(theta, y, gram, cols, idx, alpha, w):
    """`sindy.optimizers._solve_block` with αI replaced by α·diag(w_S). For w ≡ 1 the arithmetic
    is identical. The Cholesky certificate uses the eigenvalue bounds of G_S + α·diag(w_S):
    [λmin(G_S) + α·min w_S, λmax(G_S) + α·max w_S]."""
    n, k = theta.shape[0], int(cols.sum())
    aw = alpha * w[cols]
    uniform = alpha == 0 or bool(np.all(w[cols] == 1.0))
    if gram is not None and n >= k and n * _o._EPS < 0.5:
        g = gram[0][np.ix_(cols, cols)]
        lam = np.linalg.eigvalsh(g)
        e = _o._gram_radius(g, n, lam)
        lo, hi = lam[0] - e, lam[-1] + e
        a_lo, a_hi = (alpha, alpha) if uniform else (float(aw.min()), float(aw.max()))
        if lo > 0 and lo >= _o.RANK_CERT * hi and (hi + a_hi) <= _o.GRAM_COND_MAX * (lo + a_lo):
            from scipy.linalg import cho_factor, cho_solve
            pen = alpha * np.eye(k) if uniform else np.diag(aw)
            c = cho_factor(g + pen, lower=True, check_finite=False)
            x = cho_solve(c, gram[1][np.ix_(cols, idx)], check_finite=False)
            ts = theta[:, cols]
            corr = alpha * x if uniform else aw[:, None] * x
            x = x + cho_solve(c, ts.T @ (y[:, idx] - ts @ x) - corr, check_finite=False)
            return x, k, float(np.sqrt(lam[-1] / lam[0])), "gram-cholesky"
    if uniform:
        x, r, c = _o.lstsq_svd(theta[:, cols], y[:, idx], alpha)
        return x, r, c, "svd"
    # generalized ridge by the SVD of the augmented (full column rank) system
    #   [X_S; sqrt(α w_S)] z = [Y; 0]
    xs = theta[:, cols]
    a = np.vstack([xs, np.diag(np.sqrt(aw))])
    b = np.vstack([y[:, idx], np.zeros((k, len(idx)))])
    x, _, _ = _o.lstsq_svd(a, b, 0.0)
    s = np.linalg.svd(xs, compute_uv=False)                 # diagnostics of the unregularized block
    tol = np.finfo(np.float64).eps * max(xs.shape) * (s[0] if s.size else 0.0)
    r = int(np.sum(s > tol))
    cond = float(s[0] / s[-1]) if s.size and s[-1] > 0 and s.size == k else float("inf")
    return x, r, cond, "svd"


def _solve_grouped_w(theta, y, support, alpha, w, gram=None):
    """`sindy.optimizers._solve_grouped` with the weighted ridge."""
    p, d = support.shape
    coef = np.zeros((p, d))
    rank, ncol, cond, meth = [0] * d, [0] * d, [float("nan")] * d, [""] * d
    groups: dict[bytes, list[int]] = {}
    for i in range(d):
        if support[:, i].any():
            groups.setdefault(support[:, i].tobytes(), []).append(i)
    for idx in groups.values():
        cols = support[:, idx[0]]
        x, r, c, m = _solve_block_w(theta, y, gram, cols, idx, alpha, w)
        coef[np.ix_(cols, idx)] = x
        for i in idx:
            rank[i], ncol[i], cond[i], meth[i] = r, int(cols.sum()), c, m
    return coef, rank, ncol, cond, meth


@dataclass(frozen=True)
class RidgeUnitsSTLSQ:
    """STLSQ with normalize_columns=True and threshold_units="normalized" (fixed) and the
    ridge penalty in normalized (R1, = sindy.STLSQ) or original (R2) coordinates. Duck-typed
    optimizer for sindy.SINDy (fit, params)."""
    threshold: float = 0.1
    alpha: float = 0.05
    max_iter: int = 20
    penalty: str = "original"
    unbias: bool = True

    def __post_init__(self):
        _o._check_common(self.max_iter)
        if not self.threshold >= 0 or not self.alpha >= 0:
            raise ValueError("threshold and alpha must be non-negative")
        if self.penalty not in PENALTIES:
            raise ValueError(f"penalty must be one of {PENALTIES}")

    def params(self) -> dict:
        return {"type": "ridgeunitsstlsq", "threshold": self.threshold, "alpha": self.alpha,
                "max_iter": self.max_iter, "penalty": self.penalty, "unbias": self.unbias,
                "normalize_columns": True, "threshold_units": "normalized"}

    def fit(self, theta, y, sample_weight=None) -> _o.Result:
        theta, y, _ = _o._check_inputs(theta, y, sample_weight)
        return _stlsq_w(self, theta, y)


def _stlsq_w(cfg: RidgeUnitsSTLSQ, theta, y):
    """`sindy.optimizers._stlsq` for one problem (group=False, no initial_guess, threshold units
    normalized), with the weighted ridge in every iteration."""
    p, d = theta.shape[1], y.shape[1]
    x, nm = _o._normalize(theta, True)
    w = np.ones(p) if cfg.penalty == "normalized" else 1.0 / nm ** 2
    gram = _o._gram(x, y)
    support = np.ones((p, d), dtype=bool)
    prev = _o._solve_grouped(x, y, support, 0.0, gram)[0] != 0
    coef = np.zeros((p, d))
    raw = np.zeros((p, d))
    diag = ([0] * d, [0] * d, [float("nan")] * d, [""] * d)
    state, msg, iters = "max_iter", f"support still changing after max_iter={cfg.max_iter}", 0
    for it in range(1, cfg.max_iter + 1):
        if not support.any():
            coef = np.zeros((p, d))
            state, msg = "converged", f"threshold {cfg.threshold} eliminated every term"
            iters = it - 1
            break
        raw, *diag = _solve_grouped_w(x, y, support, cfg.alpha, w, gram)
        iters = it
        new = support & (np.abs(raw) >= cfg.threshold)
        coef = np.where(new, raw, 0.0)
        if np.array_equal(new, support) or np.array_equal(new, prev):
            support = new
            state, msg = "converged", "support unchanged"
            break
        prev, support = support, new
    rank, ncol, cond, meth = diag
    near = ()
    if cfg.threshold > 0 and support.size:
        r = np.abs(raw) / cfg.threshold
        hit = np.argwhere((r > 0.9) & (r < 1.1))
        near = tuple((int(a), int(c), float(raw[a, c])) for a, c in hit)
    if cfg.unbias and support.any():
        coef, rank, ncol, cond, meth = _o._unbias(x, y, support, gram)
    coef = coef / nm[:, None]
    status = _o.SolverStatus(state, iters, msg, tuple(rank), tuple(ncol), tuple(cond), near,
                             tuple(map(float, nm)), solve_method=tuple(meth))
    return _o.Result(coef, support, status)


# ----------------------------------------------------------------------------- identity check
def orig_coords_reference(theta, y, threshold, alpha, max_iter=20, unbias=True):
    """Independent STLSQ in original coordinates, per target: ridge min ‖y − Θ_S c‖² + α‖c‖²
    (augmented least squares [Θ_S; √α I] c = [y; 0], numpy.linalg.lstsq), keep term j while
    |c_j| ≥ τ/‖θ_j‖₂ (the normalized threshold τ transformed to original units), same
    convergence rule (support unchanged or back to the previous one), unbiased LS refit.
    Returns (coef (P, D) in original units, support (P, D), raw last-iterate ridge coef)."""
    theta = np.asarray(theta, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(theta.shape[0], -1)
    p, d = theta.shape[1], y.shape[1]
    tau_j = threshold / np.linalg.norm(theta, axis=0)

    def ridge(cols, yy, a):
        ts = theta[:, cols]
        if a > 0:
            ts = np.vstack([ts, np.sqrt(a) * np.eye(ts.shape[1])])
            yy = np.concatenate([yy, np.zeros(cols.sum())])
        return np.linalg.lstsq(ts, yy, rcond=None)[0]

    coef, sup, raws = np.zeros((p, d)), np.zeros((p, d), bool), np.zeros((p, d))
    for i in range(d):
        s = np.ones(p, bool)
        prev = ridge(s, y[:, i], 0.0) != 0
        c = np.zeros(p)
        raw = np.zeros(p)
        for _ in range(max_iter):
            if not s.any():
                c = np.zeros(p)
                break
            raw = np.zeros(p)
            raw[s] = ridge(s, y[:, i], alpha)
            new = s & (np.abs(raw) >= tau_j)
            c = np.where(new, raw, 0.0)
            if np.array_equal(new, s) or np.array_equal(new, prev):
                s = new
                break
            prev, s = s, new
        if unbias and s.any():
            c = np.zeros(p)
            c[s] = ridge(s, y[:, i], 0.0)
        coef[:, i], sup[:, i], raws[:, i] = c, s, raw
    return coef, sup, raws


def compare_to_reference(theta, y, threshold, alpha, max_iter=20):
    """Identity check of R2 against `orig_coords_reference` for one (τ, α). Returns a dict with
    support equality, the number of differing support entries, the relative coefficient
    difference max_i ‖c_R2 − c_ref‖_∞ / max(‖c_ref‖_∞, tiny) per target, the absolute
    difference in normalized units max |D(c_R2 − c_ref)|, and the smallest distance of a
    reference last-iterate |c_j|·‖θ_j‖₂ / τ from 1 (how near the threshold the fit is)."""
    r = RidgeUnitsSTLSQ(threshold, alpha, max_iter, "original").fit(theta, y)
    c_ref, s_ref, raw_ref = orig_coords_reference(theta, y, threshold, alpha, max_iter)
    nm = np.linalg.norm(theta, axis=0)
    den = np.maximum(np.max(np.abs(c_ref), axis=0), 1e-300)
    rel = float(np.max(np.max(np.abs(r.coef - c_ref), axis=0) / den))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.abs(raw_ref) * nm[:, None] / threshold if threshold > 0 else np.full_like(raw_ref, np.inf)
    on = s_ref | (raw_ref != 0)
    margin = float(np.min(np.abs(q[on] - 1.0))) if threshold > 0 and on.any() else float("inf")
    return {"support_equal": bool(np.array_equal(r.support, s_ref)),
            "support_diff": int(np.sum(r.support != s_ref)),
            "coef_rel": rel,
            "coef_abs_norm": float(np.max(np.abs((r.coef - c_ref) * nm[:, None]))),
            "margin": margin}
