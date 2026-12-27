"""FiniteDifference Vandermonde-solve weights carry ~1000 ulp error vs exact Fornberg weights (LD-C20)."""
from fractions import Fraction
import math
import numpy as np
from _common import header, result

ps = header("BUG-0030", "non-uniform-path FD weights inaccurate (unscaled Vandermonde solve)")
# Independent: exact weights by solving the Vandermonde system in rational arithmetic (offsets in units of h).
def exact_weights(offsets, d):
    n = len(offsets)
    A = [[Fraction(o) ** k for o in offsets] for k in range(n)]
    b = [Fraction(0)] * n
    b[d] = Fraction(math.factorial(d))
    for c in range(n):  # Gauss-Jordan in exact arithmetic
        piv = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[piv], b[c], b[piv] = A[piv], A[c], b[piv], b[c]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c] / A[c][c]
                A[r] = [a - f * q for a, q in zip(A[r], A[c])]; b[r] -= f * b[c]
    return np.array([float(b[i] / A[i][i]) for i in range(n)])
order, d, h = 8, 2, 1e-4
fd = ps.FiniteDifference(order=order, d=d)
n = fd.n_stencil
t = np.arange(40) * h
# FD is linear: differentiating the identity (one delta per column) on the t array gives the
# differentiation matrix; an interior row holds the stencil weights (array-t = Vandermonde path).
D = np.asarray(fd(np.eye(len(t)), t))
i0 = 20
w_ps = D[i0, i0 - n // 2 : i0 + n // 2 + 1] * h**d  # interior weights in units of h^-d
w_ex = exact_weights(list(range(-(n // 2), n // 2 + 1)), d)
err = np.max(np.abs(w_ps - w_ex))
ulp = err / np.finfo(float).eps
print(f"order={order}, d={d}, h={h}: max |w - w_exact| (units of h^-d) = {err:.2e} = {ulp:.0f} eps "
      f"(max|w_exact| = {np.max(np.abs(w_ex)):.2f})")
# What a correctly scaled solve achieves (offsets in units of h, then divide by h^d):
V = np.vander(np.arange(-(n // 2), n // 2 + 1).astype(float), n, increasing=True).T
b = np.zeros(n); b[d] = 2.0
err_scaled = np.max(np.abs(np.linalg.solve(V, b) - w_ex))
print(f"scaled float64 solve error: {err_scaled:.1e}")
result(ulp > 300 and err > 10 * err_scaled, "claim: ~1e-13 absolute (~1000 eps), far above a scaled solve")
