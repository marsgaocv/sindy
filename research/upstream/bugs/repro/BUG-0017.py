"""cvxpy-based L1 solutions are never exactly sparse: no post-solve support extraction (OP-B-21)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0017", "ConstrainedSR3 (cvxpy path) L1 solutions are dense at solver tolerance")
if not hasattr(ps, "ConstrainedSR3"):
    not_applicable("ConstrainedSR3 not importable (cvxpy missing)")
rng = np.random.default_rng(0)
n, p = 200, 10
X = rng.standard_normal((n, p))
xi_true = np.zeros(p); xi_true[[0, 3]] = [2.0, -1.5]
y = X @ xi_true + 0.1 * rng.standard_normal(n)
lam = 20.0
# Non-binding inequality constraint xi_0 <= 100, so the problem is the plain Lasso
#   min ||X xi - y||^2 + lam ||xi||_1   (the cost built in _create_var_and_part_cost).
C = np.zeros((1, p)); C[0, 0] = 1.0
opt = ps.ConstrainedSR3(regularizer="l1", reg_weight_lam=lam, inequality_constraints=True,
                        constraint_lhs=C, constraint_rhs=np.array([100.0]),
                        constraint_order="feature", max_iter=10000, tol=1e-10)
out, exc, _ = call(opt.fit, X, y[:, None])
if exc is not None:
    print("fit:", fmt_exc(exc)); result(False, "could not run the cvxpy path")
c_ps = out.coef_.ravel()
# Independent: ISTA (proximal gradient with exact soft-thresholding) on the same objective.
L = 2 * np.linalg.norm(X, 2) ** 2
xi = np.zeros(p)
for _ in range(20000):
    z = xi - 2 * X.T @ (X @ xi - y) / L
    xi = np.sign(z) * np.maximum(np.abs(z) - lam / L, 0)
F = lambda c: np.sum((X @ c - y) ** 2) + lam * np.sum(np.abs(c))  # noqa: E731
print(f"objective: ISTA {F(xi):.6f}, pysindy {F(c_ps):.6f}")
print(f"nonzeros: ISTA {np.count_nonzero(xi)}/{p}; pysindy {np.count_nonzero(c_ps)}/{p}; "
      f"smallest |pysindy coef| {np.min(np.abs(c_ps)):.1e}; complexity {out.complexity}")
result(np.count_nonzero(c_ps) > np.count_nonzero(xi) and abs(F(xi) - F(c_ps)) < 1e-4 * F(xi))
