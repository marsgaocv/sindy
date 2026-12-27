"""V-BUG-0030: round-off of FiniteDifference non-uniform-path stencil weights.
Independent check: exact rational Vandermonde solve (fractions.Fraction) on the exact binary
values of the float64 offsets, versus PySINDy's weights and versus a float64 solve done in
offsets scaled by h. Non-uniform grid (jittered) so the non-uniform path is the natural one."""
from fractions import Fraction
from math import factorial
import numpy as np, pysindy as ps
print("pysindy", ps.__version__, ps.__file__, "numpy", np.__version__)

def exact_weights(offs, d):
    n = len(offs); A = [[Fraction(o) ** p for o in offs] for p in range(n)]
    b = [Fraction(0)] * n; b[d] = Fraction(factorial(d))
    M = [row + [bb] for row, bb in zip(A, b)]
    for c in range(n):  # Gaussian elimination, exact
        piv = next(r for r in range(c, n) if M[r][c] != 0); M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]; M[r] = [a - f * bq for a, bq in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]

rng = np.random.default_rng(1)
res = {}
for h in (1e-1, 1e-4):
    for order, d in ((2, 1), (4, 2), (8, 2)):
        n = 41
        t = h * (np.arange(n) + 0.2 * rng.uniform(-1, 1, n))
        fd = ps.FiniteDifference(order=order, d=d)
        ns = fd.n_stencil; i = 10; c = i + (ns - 1) // 2
        # public API: FD is linear, so differentiating the identity gives the operator rows
        D = np.asarray(fd(np.eye(n), t))
        Wi = D[c, i:i + ns]
        offs = t[i:i + ns] - t[c]                    # float64 offsets as PySINDy forms them
        ex = exact_weights([Fraction(float(o)) for o in offs], d)
        ex_h = np.array([float(e * Fraction(h) ** d) for e in ex])   # weights in units of h^-d
        err_ps = np.max(np.abs(Wi * h ** d - ex_h)) / np.max(np.abs(ex_h))
        s = offs / h
        V = np.vander(s, ns, increasing=True).T; bb = np.zeros(ns); bb[d] = factorial(d)
        w_s = np.linalg.solve(V, bb)                 # scaled solve, then rescale
        err_s = np.max(np.abs(w_s - ex_h)) / np.max(np.abs(ex_h))
        res[(h, order, d)] = (err_ps, err_s)
        print(f"h={h:g} order={order} d={d}: rel err PySINDy {err_ps/np.finfo(float).eps:8.1f} eps,"
              f" scaled solve {err_s/np.finfo(float).eps:6.1f} eps")
worst = res[(1e-4, 8, 2)]
print("VERDICT-CHECK:", "CONFIRMS" if worst[0] > 10 * worst[1] and worst[0] > 50 * np.finfo(float).eps else "REFUTES")
