"""S3 accuracy check: production vs naive batched kernel vs SVD least squares on the worst trajectory (run from repo root, sindy-dev)."""
import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "prototypes/backend_pilot")
import sindy, np_proto as NP
from np_proto import poly_terms
from data import make
DT = 0.002
t, X = make("lorenz", 128, 1000, 3, DT, seed=0)
m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.1, alpha=0.05), sindy.FiniteDifference(order=2)).fit(list(X), dt=DT, mode="independent")
C = np.asarray(m.coefficients)
terms, parent, var = poly_terms(3, 2)
pos = {tuple(int(v) for v in tt): i for i, tt in enumerate(m.terms)}; order = [pos[tuple(e)] for e in terms]
Th = NP.poly_features(X, parent, var); dX = NP.fd1(X, DT, axis=1)
K = NP.stlsq(Th, dX, 0.1, 0.05, 20)[0]
Kp = np.zeros_like(C); Kp[:, order] = K
b = int(np.argmax(np.max(np.abs(Kp - C), axis=(1, 2))))
S = C[b] != 0
print("worst traj", b, "diff", np.max(np.abs(Kp[b] - C[b])))
th = Th[b][:, np.argsort(order)]   # production column order
for d in range(3):
    cols = S[:, d]
    A = th[:, cols]; y = dX[b, :, d]
    from fractions import Fraction
    ls = np.linalg.lstsq(A, y, rcond=None)[0]       # SVD-based LS on the final support
    sv = np.linalg.svd(A, compute_uv=False)
    print(d, "cond(Θ_S)=%.3g" % (sv[0] / sv[-1]), "prod-LS %.2e" % np.max(np.abs(C[b][cols, d] - ls)), "kernel-LS %.2e" % np.max(np.abs(Kp[b][cols, d] - ls)), m.status.solvers[b].solve_method[d])
