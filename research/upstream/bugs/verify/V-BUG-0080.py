"""Independent check for BUG-0080, each sub-claim tested separately (the registry repro ORs them).
(a) trimming: fit with trimming_fraction>0 must either work or be rejected at construction.
(b) 'w negative definite' (docstring): data from A=[[-2,6],[0,-2]] (eigs -2, Hurwitz; sym part eigs
    -2+-3 -> indefinite). Fit w; test Hurwitz (Re eig<0) and ND (eig of sym part<0) with numpy.linalg.
    Second case A2=[[0.5,0],[0,-1]] (unstable): check the projection makes it Hurwitz (stability claim).
(c) eigs_history: compare with numpy eigenvalues vs singular values of the final coef_sparse."""
import numpy as np, pysindy as ps, warnings
from scipy.linalg import expm
warnings.simplefilter("ignore")
print("numpy", np.__version__, "pysindy", ps.__file__)
def data(A):
    t = np.linspace(0, 3, 301)
    X = np.array([expm(A * s) @ [1.0, -0.5] for s in t]); X = np.vstack([X, np.array([expm(A * s) @ [0.3, 1.0] for s in t])])
    return X, X @ A.T
A = np.array([[-2.0, 6.0], [0.0, -2.0]]); X, dX = data(A)
try:
    ps.StableLinearSR3(reg_weight_lam=0.0, trimming_fraction=0.2).fit(X, dX); a = "fit OK"
except Exception as e:
    a = f"{type(e).__name__} {e}"
print("(a) trimming_fraction=0.2:", a)
o = ps.StableLinearSR3(reg_weight_lam=0.0, max_iter=200).fit(X, dX)
W = o.coef_full_; Cs = o.coef_
ew = np.linalg.eigvals(W); es = np.linalg.eigvalsh((W + W.T) / 2)
print("(b) w =", np.round(W, 3).tolist(), "Re eig", np.round(ew.real, 3), "eig sym", np.round(es, 3),
      "| recovered A error", f"{np.max(np.abs(Cs - A)):.2e}")
b = bool(np.all(ew.real < 0) and np.max(es) > 0)
A2 = np.array([[0.5, 0.0], [0.0, -1.0]]); X2, dX2 = data(A2)
o2 = ps.StableLinearSR3(reg_weight_lam=0.0, max_iter=200).fit(X2, dX2)
print("    unstable truth A2: Re eig(coef_full_) =", np.round(np.linalg.eigvals(o2.coef_full_).real, 4),
      "Re eig(coef_) =", np.round(np.linalg.eigvals(o2.coef_).real, 4))
sv = np.sort(np.linalg.svd(o.coef_.T, compute_uv=False)); ev = np.sort(np.linalg.eigvals(o.coef_).real)
eh = np.asarray(o.eigs_history)[-1]
c = bool(np.allclose(eh, sv) and not np.allclose(eh, ev))
print("(c) eigs_history[-1]", np.round(eh, 4), "singular values", np.round(sv, 4), "eigenvalues", np.round(ev, 4))
print(f"sub-claims: trimming unusable={'Error' in a}, Hurwitz-not-ND={b}, eigs_history=SVs={c}")
n = sum(['Error' in a, b, c])
print("VERDICT-CHECK:", "CONFIRMS" if n == 3 else "PARTIAL" if n else "REFUTES")
