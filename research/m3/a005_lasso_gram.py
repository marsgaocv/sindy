"""Attempt M3-a005: Gram-form cyclic coordinate descent for Lasso (sklearn's precompute path).
Maintains q = Xᵀr (O(P) per coordinate instead of O(N)); at each duality-gap check the residual
is recomputed exactly and q re-synchronized, so the stopping rule is evaluated on exact quantities.
Compares against the residual-form replica in src (time, coefficients) and sklearn Lasso.
Run in sindy-ref env: python research/m3/a005_lasso_gram.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from sindy.optimizers import _lasso_cd  # noqa: E402


def lasso_cd_gram(x, y, l1, w, max_iter, tol):
    w = w.astype(np.float64).copy()
    g = x.T @ x
    col_sq = np.diag(g).copy()
    q = x.T @ (y - x @ w)
    d_w_tol, tol = tol, tol * float(y @ y)
    gap = float("inf")
    for k in range(max_iter):
        w_max = d_w_max = 0.0
        for j in range(x.shape[1]):
            if col_sq[j] == 0.0:
                continue
            wj = w[j]
            tmp = q[j] + col_sq[j] * wj
            nj = np.sign(tmp) * max(abs(tmp) - l1, 0.0) / col_sq[j]
            if nj != wj:
                q -= (nj - wj) * g[:, j]
                w[j] = nj
            d_w_max = max(d_w_max, abs(nj - wj))
            w_max = max(w_max, abs(nj))
        if w_max == 0.0 or d_w_max / w_max < d_w_tol or k == max_iter - 1:
            r = y - x @ w
            q = x.T @ r
            dual = float(np.max(np.abs(q))) if q.size else 0.0
            r2 = float(r @ r)
            if dual > l1:
                const = l1 / dual
                gap = 0.5 * (r2 + r2 * const * const)
            else:
                const, gap = 1.0, r2
            gap += l1 * float(np.sum(np.abs(w))) - const * float(r @ y)
            if gap < tol:
                return w, k + 1, True, gap
    return w, max_iter, False, gap


def main():
    from sklearn.linear_model import Lasso
    rng = np.random.default_rng(5)
    rows = []
    for n, p in ((2500, 10), (2500, 20), (20000, 35), (100000, 84)):
        x = rng.standard_normal((n, p))
        y = x @ np.where(rng.random(p) < 0.3, rng.standard_normal(p), 0) + 0.01 * rng.standard_normal(n)
        alpha = 0.01
        l1 = alpha * n
        t0 = time.perf_counter(); a = _lasso_cd(x, y, l1, np.zeros(p), 1000, 1e-4); t1 = time.perf_counter()
        b = lasso_cd_gram(x, y, l1, np.zeros(p), 1000, 1e-4); t2 = time.perf_counter()
        sk = Lasso(alpha=alpha, fit_intercept=False, max_iter=1000, tol=1e-4).fit(x, y); t3 = time.perf_counter()
        rows.append({"N": n, "P": p, "residual_form_ms": 1e3 * (t1 - t0), "gram_form_ms": 1e3 * (t2 - t1),
                     "sklearn_ms": 1e3 * (t3 - t2), "iters": [a[1], b[1], int(sk.n_iter_)],
                     "max_abs_diff_gram_vs_residual": float(np.max(np.abs(a[0] - b[0]))),
                     "max_abs_diff_gram_vs_sklearn": float(np.max(np.abs(b[0] - sk.coef_))),
                     "support_equal": bool(np.array_equal(a[0] != 0, b[0] != 0) and np.array_equal(b[0] != 0, sk.coef_ != 0))})
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
