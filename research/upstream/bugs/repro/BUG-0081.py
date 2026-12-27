"""Optimizer docstring/default mismatches: TrappingSR3 alpha_m default; ConstrainedSR3 'Cw <= d' (OP-B-29)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable
from _lorenz import data

ps = header("BUG-0081", "TrappingSR3 alpha_m and ConstrainedSR3 constraint docs disagree with code")
if not hasattr(ps, "TrappingSR3"):
    not_applicable("TrappingSR3 / ConstrainedSR3 not importable")
doc_t = [l.strip() for l in ps.TrappingSR3.__doc__.splitlines() if "default eta" in l]
eta = 2.0
am = ps.TrappingSR3(_n_tgts=3, _include_bias=True, eta=eta).alpha_m
print(f"TrappingSR3 docstring: {doc_t}; alpha_m with eta={eta}: {am} "
      f"(docstring implies {0.1 * eta}, i.e. 0.1*eta)")
alpha_bad = bool(doc_t) and "0.1" in doc_t[0] and np.isclose(am, 0.01 * eta)
doc_c = [l.strip() for l in ps.ConstrainedSR3.__doc__.splitlines() if "Cw <= d" in l]
Th, dX = data(noise=0.1)
C = np.zeros((1, 30)); C[0, 3] = 1.0  # xi_x[x] (feature-major); true value -10
d = np.array([0.0])  # read as an inequality, xi_x[x] <= 0 is inactive (unconstrained ~ -10)
o, exc, w = call(ps.ConstrainedSR3(constraint_lhs=C, constraint_rhs=d,
                                   constraint_order="feature").fit, Th, dX)
val = None if exc else float(o.coef_full_.T.ravel()[3])
print(f"ConstrainedSR3 docstring lines: {doc_c}")
print(f"default constraints with C xi <= 0: {fmt_exc(exc)}; xi_x[x] = {val} "
      f"(as an inequality the inactive constraint leaves ~-10; equality forces 0); warnings: {[m[:70] for m in w]}")
eq_by_default = val is not None and abs(val) < 1e-6
result(alpha_bad or (bool(doc_c) and eq_by_default),
       f"alpha_m mismatch: {alpha_bad}; 'Cw <= d' doc but equality default: {bool(doc_c) and eq_by_default}")
