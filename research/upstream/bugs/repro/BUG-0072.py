"""ConstrainedSR3 with normalize_columns=True enforces constraints in normalized units (OP-B-12b)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable
from _lorenz import data

ps = header("BUG-0072", "constraints violated in physical units under normalize_columns")
if not hasattr(ps, "ConstrainedSR3"):
    not_applicable("ConstrainedSR3 not importable")
Th, dX = data(noise=0.1)
C = np.zeros((1, 30)); C[0, 2 * 3 + 0] = 1.0  # feature-major: feature y, x-equation
d = np.array([10.0])  # require xi_x[y] = 10 (the true value)
res = {}
for norm in (False, True):
    opt = ps.ConstrainedSR3(constraint_lhs=C, constraint_rhs=d, equality_constraints=True,
                            constraint_order="feature", reg_weight_lam=1e-8,
                            normalize_columns=norm)
    o, exc, _ = call(opt.fit, Th, dX)
    res[norm] = np.nan if exc else (C @ o.coef_full_.T.ravel() - d).item()  # independent: residual by hand
    print(f"normalize_columns={norm}: {fmt_exc(exc)}; |C xi - d| on coef_full_ = {abs(res[norm]):.3e}")
print("column norm of feature y:", f"{np.linalg.norm(Th[:, 2]):.2f}",
      "| predicted coefficient if enforced in normalized units: 10/norm =", f"{10/np.linalg.norm(Th[:, 2]):.4f}")
result(abs(res[False]) < 1e-6 and abs(res[True]) > 1e-3)
