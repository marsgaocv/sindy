"""ConstrainedSR3 enforces equality constraints on w (coef_full_) but returns u = prox(w) as coef_ (OP-B-12a)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable
from _lorenz import data

ps = header("BUG-0071", "ConstrainedSR3 coef_ does not satisfy the equality constraints")
if not hasattr(ps, "ConstrainedSR3"):
    not_applicable("ConstrainedSR3 not importable")
Th, dX = data(noise=0.1)
C = np.zeros((1, 30)); C[0, 9 * 3 + 0] = 1.0  # feature-major order: feature zz, x-equation
d = np.array([0.05])  # require xi_x[zz] = 0.05 (below the L0 threshold sqrt(2*nu*lam) = 0.1)
opt = ps.ConstrainedSR3(constraint_lhs=C, constraint_rhs=d, equality_constraints=True,
                        constraint_order="feature")
o, exc, _ = call(opt.fit, Th, dX)
if exc is not None:
    print("fit:", fmt_exc(exc)); result(False)
# Independent check: evaluate C xi - d by hand on both returned arrays (feature-major flattening).
r_coef = (C @ o.coef_.T.ravel() - d).item()
r_full = (C @ o.coef_full_.T.ravel() - d).item()
print(f"constraint residual C xi - d: coef_ (used by predict) {r_coef:+.4f}; coef_full_ {r_full:+.2e}")
result(abs(r_coef) > 1e-3 and abs(r_full) < 1e-6)
