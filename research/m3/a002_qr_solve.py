"""Attempt M3-a002: replace the full SVD of Θ_S by Householder QR of [Θ_S | Y] plus an SVD of
the small P×P factor R.  Θ = Q R and R = U S Vᵀ ⇒ Θ has singular values S and right vectors V,
and Qᵀ Y is the top-right block of the triangular factor, so rank/cond/solution are those of
the SVD solve while the O(N) work is one QR (≈ 2NP²) instead of an SVD.
Measures accuracy (60-digit reference) and cost against lstsq_svd and the normal equations.
Run in sindy-ref env:  python research/m3/a002_qr_solve.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from numerics_class2 import design, mp_ridge, rel, best  # noqa: E402
from sindy.optimizers import lstsq_svd  # noqa: E402


def lstsq_qr(a, b, alpha=0.0, rcond=None):
    n, k = a.shape
    r = np.linalg.qr(np.hstack([a, b]), mode="r")
    if n >= k:
        rr, qtb = r[:k, :k], r[:k, k:]
        x, rank, cond = lstsq_svd(rr, qtb, alpha, rcond if rcond is not None else np.finfo(float).eps * max(n, k))
        return x, rank, cond
    return lstsq_svd(a, b, alpha, rcond)


def main():
    rng = np.random.default_rng(20261227)
    acc = []
    for alpha in (0.05, 1e-6, 0.0):
        for c in [1e2, 1e6, 1e10, 1e12, 1e14]:
            a = design(300, 8, c, rng)
            xi = rng.standard_normal(8)
            b = a @ xi + 1e-6 * rng.standard_normal(300)
            ref = mp_ridge(a, b, alpha)
            s = lstsq_svd(a, b[:, None], alpha)
            q = lstsq_qr(a, b[:, None], alpha)
            acc.append({"alpha": alpha, "cond": c, "svd": rel(s[0][:, 0], ref), "qr_then_svd": rel(q[0][:, 0], ref),
                        "rank_svd": s[1], "rank_qr": q[1], "cond_svd": s[2], "cond_qr": q[2]})
    cost = []
    for n in (1_000, 10_000, 100_000):
        for p in (10, 35, 84):
            a = rng.standard_normal((n, p))
            b = rng.standard_normal((n, 3))
            ts, tq = best(lambda: lstsq_svd(a, b, 0.05)), best(lambda: lstsq_qr(a, b, 0.05))
            tn = best(lambda: np.linalg.solve(a.T @ a + 0.05 * np.eye(p), a.T @ b))
            cost.append({"N": n, "P": p, "svd_ms": 1e3 * ts, "qr_ms": 1e3 * tq, "normal_eq_ms": 1e3 * tn,
                         "qr_over_normal_eq": tq / tn, "svd_over_qr": ts / tq,
                         "max_abs_diff_qr_vs_svd": float(np.max(np.abs(lstsq_qr(a, b, 0.05)[0] - lstsq_svd(a, b, 0.05)[0])))})
    print(json.dumps({"accuracy": acc, "cost": cost}, indent=1))


if __name__ == "__main__":
    main()
