"""ConstrainedSR3 inequality path returns constraint-violating / infeasible solutions without error (OP-B-12c)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable
from _lorenz import data

ps = header("BUG-0073", "ConstrainedSR3 inequality constraints violated silently")
if not hasattr(ps, "ConstrainedSR3"):
    not_applicable("ConstrainedSR3 not importable")
Th, dX = data(noise=0.1)
tol = 1e-6
def run(C, d, label):
    opt = ps.ConstrainedSR3(constraint_lhs=C, constraint_rhs=d, inequality_constraints=True,
                            constraint_order="feature", regularizer="l1", reg_weight_lam=0.1)
    o, exc, w = call(opt.fit, Th, dX)
    viol = np.nan if exc or o.coef_ is None else float(np.max(C @ o.coef_.T.ravel() - d))
    print(f"{label}: {fmt_exc(exc)}; max(C xi - d) = {viol:+.4f}; warnings: {[x[:60] for x in w] or 'none'}")
    return exc, viol, w
# (1) feasible: xi_x[x] <= -10.5 (true value -10), default max_iter=30
C1 = np.zeros((1, 30)); C1[0, 1 * 3 + 0] = 1.0
e1, v1, w1 = run(C1, np.array([-10.5]), "feasible xi_x[x] <= -10.5")
# (2) infeasible: xi_x[x] <= -1 and -xi_x[x] <= -1 (i.e. >= 1)
C2 = np.zeros((2, 30)); C2[0, 3] = 1.0; C2[1, 3] = -1.0
e2, v2, w2 = run(C2, np.array([-1.0, -1.0]), "infeasible pair")
print("independent: violation computed by hand as max(C @ coef_.T.ravel() - d) (feature-major); feasible needs <= 1e-6; "
      "the second system has no solution (x <= -1 and x >= 1)")
silent_infeasible = e2 is None and not any("nfeasib" in m for m in w2)  # no exception, no infeasibility report
result((e1 is None and v1 > tol) or silent_infeasible,
       f"feasible case violated: {e1 is None and v1 > tol}; infeasible accepted without exception or infeasibility report: {silent_infeasible}")
