"""StableLinearSR3: trimming accepted but not implemented; enforces Hurwitz, not the documented negative
definiteness; eigs_history stores singular values (OP-B-23)."""
import numpy as np
from scipy.linalg import expm
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0080", "StableLinearSR3 trimming ignored / Hurwitz vs negative definite / eigs_history")
if not hasattr(ps, "StableLinearSR3"):
    not_applicable("StableLinearSR3 not importable")
A = np.array([[-1.0, 10.0], [0.0, -1.0]])  # Hurwitz (eigs -1,-1) but symmetric part indefinite
t = np.linspace(0, 5, 501)
X = np.array([expm(A * s) @ [1.0, 1.0] for s in t])
dX = X @ A.T  # exact derivatives
dX_out = dX.copy(); dX_out[::25] += 50.0  # gross outliers in 4% of the samples
def fit(y, trim):
    o = ps.StableLinearSR3(reg_weight_lam=0.0, trimming_fraction=trim, max_iter=50)
    return call(o.fit, X, y)
o0, e0, _ = fit(dX_out, 0.0)
o1, e1, _ = fit(dX_out, 0.2)
if e0:
    print("fit:", fmt_exc(e0)); result(False)
# Trimming: the constructor accepts trimming_fraction, but the solver loop never updates the
# trimming weights; either the result is identical to the untrimmed fit, or fit crashes.
trim_broken = e1 is not None or np.array_equal(o0.coef_, o1.coef_)
print(f"trimming_fraction=0.2 on outlier data: {fmt_exc(e1)}"
      + ("" if e1 else f"; identical to untrimmed coef_: {np.array_equal(o0.coef_, o1.coef_)}"))
o0, e0, _ = fit(dX, 0.0)  # clean data for the stability checks
W = o0.coef_full_  # the 'negative definite' matrix w
eig_w = np.linalg.eigvals(W)
eig_sym = np.linalg.eigvalsh(0.5 * (W + W.T))  # independent: negative definite <=> all < 0
print(f"w = {np.round(W, 3).tolist()}; Re eig(w) = {np.round(eig_w.real, 3)}; eig(sym(w)) = {np.round(eig_sym, 3)}")
hurwitz_not_nd = np.all(eig_w.real < 0) and np.max(eig_sym) > 0
sv = np.sort(np.linalg.svd(o0.coef_.T, compute_uv=False))
eh_is_sv = np.allclose(o0.eigs_history[-1], sv)
print(f"eigs_history[-1] = {np.round(o0.eigs_history[-1], 4)}; singular values of coef = {np.round(sv, 4)}; "
      f"eigenvalues = {np.round(np.sort(np.linalg.eigvals(o0.coef_).real), 4)}")
print("independent: docstring says 'w negative definite'; eigs/singular values computed with numpy.linalg")
result(trim_broken or hurwitz_not_nd or eh_is_sv,
       f"trimming unusable: {trim_broken}; Hurwitz but not negative definite: {hurwitz_not_nd}; "
       f"eigs_history holds singular values: {eh_is_sv}")
