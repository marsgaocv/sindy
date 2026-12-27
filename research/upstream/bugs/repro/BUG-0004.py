"""SR3 crashes with ZeroDivisionError for max_iter < 10 (OP-B-1)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0004", "SR3(max_iter<10) raises ZeroDivisionError")
rng = np.random.default_rng(0)
# Correlated, noisy features so that SR3 needs more than one iteration (no early exit at k=0).
Th = rng.standard_normal((200, 5)) @ (np.eye(5) + 0.9 * np.ones((5, 5)))
xi = np.array([1.5, 0, -2.0, 0, 0.05])
y = (Th @ xi + 0.5 * rng.standard_normal(200))[:, None]
nu, lam, n_iter = 1.0, 0.005, 5
# Independent: hand-written SR3 (L0) iterations, w-update by linear solve, u = hard threshold.
thr = np.sqrt(2 * nu * lam)
w = np.linalg.lstsq(Th, y, rcond=None)[0]
u = w.copy()
steps = []
A = Th.T @ Th + np.eye(5) / nu
for _ in range(n_iter):
    w = np.linalg.solve(A, Th.T @ y + u / nu)
    u_new = w * (np.abs(w) > thr)
    steps.append(np.linalg.norm(u_new - u) / nu)
    u = u_new
print("independent: per-iteration |du|/nu =", [f"{v:.1e}" for v in steps], "(first > 1e-5: no exit at k=0)")
print("independent SR3, 5 iterations, gives u =", np.round(u.ravel(), 4))
out, exc, _ = call(ps.SR3(max_iter=n_iter, reg_weight_lam=lam, relax_coeff_nu=nu).fit, Th, y)
print(f"pysindy SR3(max_iter={n_iter}).fit:", fmt_exc(exc))
if exc is None:
    print("pysindy coef_ =", np.round(out.coef_.ravel(), 4))
result(isinstance(exc, ZeroDivisionError))
