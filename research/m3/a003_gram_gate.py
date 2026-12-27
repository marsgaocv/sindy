"""Attempt M3-a003: STLSQ with cached Gram + conditioning gate (GRAM_COND_MAX) vs the a001 design
(SVD of every design submatrix) vs PySINDy v2.1.0 STLSQ (sklearn ridge, Cholesky).
Polynomial libraries on random states; times one STLSQ fit (median of 5); coefficient agreement.
Run in sindy-ref env (imports pysindy for the reference):  python research/m3/a003_gram_gate.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import sindy  # noqa: E402
import sindy.optimizers as so  # noqa: E402
import pysindy as ps  # noqa: E402


def med(f, reps=5):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def main():
    rng = np.random.default_rng(1)
    rows = []
    gram = so._gram
    for n in (1_000, 10_000, 100_000):
        for d, deg in ((3, 2), (3, 4), (6, 3)):
            x = rng.standard_normal((n, d))
            lib = sindy.Polynomial(deg)
            theta = lib.transform(x)
            xi = np.where(rng.random((theta.shape[1], d)) < 0.2, rng.standard_normal((theta.shape[1], d)), 0)
            y = theta @ xi + 1e-3 * rng.standard_normal((n, d))
            opt = sindy.STLSQ(threshold=0.1, alpha=0.05)
            t_new, r_new = med(lambda: opt.fit(theta, y))
            so._gram = lambda t, yy: None
            try:
                t_old, r_old = med(lambda: opt.fit(theta, y))
            finally:
                so._gram = gram
            up = ps.STLSQ(threshold=0.1, alpha=0.05)
            t_up, _ = med(lambda: up.fit(theta, y))
            rows.append({"N": n, "D": d, "P": theta.shape[1], "gram_gate_ms": 1e3 * t_new,
                         "svd_only_ms": 1e3 * t_old, "pysindy_ms": 1e3 * t_up,
                         "speedup_vs_svd": t_old / t_new, "ratio_vs_pysindy": t_new / t_up,
                         "methods": sorted(set(r_new.status.solve_method)),
                         "support_equal_svd": bool(np.array_equal(r_new.support, r_old.support)),
                         "support_equal_pysindy": bool(np.array_equal(r_new.support, up.ind_.T)),
                         "max_rel_coef_diff_vs_pysindy": float(np.max(np.abs(r_new.coef - up.coef_.T)) / np.max(np.abs(up.coef_))),
                         "max_rel_coef_diff_vs_svd": float(np.max(np.abs(r_new.coef - r_old.coef)) / np.max(np.abs(r_old.coef)))})
            print(json.dumps(rows[-1]), file=sys.stderr)
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
