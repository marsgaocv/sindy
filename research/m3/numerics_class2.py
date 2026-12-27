"""Class-2 (numerical-method) comparison for M3: our methods vs PySINDy v2.1.0's.

A. Ridge / least-squares solves (STLSQ inner step): our SVD of the design submatrix vs the
   normal-equation Cholesky that sklearn `ridge_regression(solver='auto')` uses upstream for
   dense input, vs plain `np.linalg.solve(ΘᵀΘ+αI)`.  Truth: the same ridge problem solved in
   60-digit arithmetic (mpmath) from the exact float64 inputs.  cond(Θ) swept 1e2..1e14.
B. Cost of one solve, ours vs Cholesky, over representative N × P.
C. Finite-difference weights: Fornberg (ours) vs upstream Vandermonde solve, vs exact rationals.

Runs in the sindy-ref env (needs mpmath, sklearn, pysindy):
  ~/anaconda3/envs/sindy-ref/bin/python research/m3/numerics_class2.py > results/reports/m3_numerics_class2.json
"""
import json
import sys
import time
from fractions import Fraction
from math import factorial
from pathlib import Path

import mpmath as mp
import numpy as np
from sklearn.linear_model import ridge_regression

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from sindy.differentiation import fornberg_weights  # noqa: E402
from sindy.optimizers import lstsq_svd  # noqa: E402

mp.mp.dps = 60


def design(n, p, cond, rng):
    u, _ = np.linalg.qr(rng.standard_normal((n, p)))
    v, _ = np.linalg.qr(rng.standard_normal((p, p)))
    s = np.logspace(0, -np.log10(cond), p)
    return (u * s) @ v.T


def mp_ridge(a, b, alpha):
    A = mp.matrix(a.tolist())
    B = mp.matrix(b.tolist())
    At = A.T
    M = At * A
    if alpha:
        M += alpha * mp.eye(a.shape[1])
    if alpha == 0:                                        # min-norm LS via QR in high precision
        Q, R = mp.qr(A)
        x = mp.lu_solve(R[: a.shape[1], :], (Q.T * B)[: a.shape[1], 0])
    else:
        x = mp.lu_solve(M, At * B)
    return np.array([float(x[i]) for i in range(a.shape[1])])


def rel(x, ref):
    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))


def part_a(rng):
    rows = []
    for alpha in (0.05, 1e-6, 0.0):
        for c in [1e2, 1e4, 1e6, 1e8, 1e10, 1e12, 1e14]:
            a = design(300, 8, c, rng)
            xi = rng.standard_normal(8)
            b = a @ xi + 1e-6 * rng.standard_normal(300)
            ref = mp_ridge(a, b, alpha)
            ours = lstsq_svd(a, b[:, None], alpha)[0][:, 0]
            row = {"alpha": alpha, "cond": c, "svd_ours": rel(ours, ref)}
            try:
                row["normal_eq_solve"] = rel(np.linalg.solve(a.T @ a + alpha * np.eye(8), a.T @ b), ref)
            except np.linalg.LinAlgError as e:
                row["normal_eq_solve"] = f"LinAlgError: {e}"
            if alpha > 0:
                row["sklearn_ridge_auto"] = rel(ridge_regression(a, b, alpha), ref)
            else:
                row["scipy_lstsq_gelsd"] = rel(np.linalg.lstsq(a, b, rcond=None)[0], ref)
            rows.append(row)
    return rows


def best(f, reps=7):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def part_b(rng):
    rows = []
    for n in (1_000, 10_000, 100_000):
        for p in (10, 35, 84):
            a = rng.standard_normal((n, p))
            b = rng.standard_normal((n, 3))
            t_svd = best(lambda: lstsq_svd(a, b, 0.05))
            t_chol = best(lambda: ridge_regression(a, b, 0.05))
            t_ne = best(lambda: np.linalg.solve(a.T @ a + 0.05 * np.eye(p), a.T @ b))
            rows.append({"N": n, "P": p, "svd_ms": 1e3 * t_svd, "sklearn_ridge_ms": 1e3 * t_chol,
                         "normal_eq_ms": 1e3 * t_ne, "svd_over_normal_eq": t_svd / t_ne})
    return rows


def exact_weights(offsets, d):
    n = len(offsets)
    m = [[Fraction(o) ** k for o in offsets] for k in range(n)]
    rhs = [Fraction(0)] * n
    rhs[d] = Fraction(factorial(d))
    for i in range(n):                                    # Gauss–Jordan in exact rationals
        piv = next(r for r in range(i, n) if m[r][i] != 0)
        m[i], m[piv], rhs[i], rhs[piv] = m[piv], m[i], rhs[piv], rhs[i]
        for r in range(n):
            if r != i and m[r][i] != 0:
                f = m[r][i] / m[i][i]
                m[r] = [x - f * y for x, y in zip(m[r], m[i])]
                rhs[r] -= f * rhs[i]
    return [rhs[i] / m[i][i] for i in range(n)]


def part_c():
    import pysindy as ps
    rows = []
    for d in (1, 2):
        for order in range(2, 13, 2):
            fd = ps.FiniteDifference(order=order, d=d)
            n = fd.n_stencil
            offsets = list(range(-((n - 1) // 2), n - (n - 1) // 2))
            ex = np.array([float(w) for w in exact_weights(offsets, d)])
            up = fd._constant_coefficients(1.0)
            ours = fornberg_weights(offsets, d)
            eps = np.finfo(float).eps
            rows.append({"d": d, "order": order, "stencil": n,
                         "upstream_vandermonde_max_err_eps": float(np.max(np.abs(up - ex)) / eps),
                         "fornberg_max_err_eps": float(np.max(np.abs(ours - ex)) / eps)})
    return rows


def main():
    rng = np.random.default_rng(20261227)
    out = {"A_solve_accuracy": part_a(rng), "B_solve_cost": part_b(rng), "C_fd_weights": part_c(),
           "env": {"numpy": np.__version__}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
