"""SR3.objective_history does not hold the SR3 objective F(w, u) (OPT-16, OP section 3)."""
import numpy as np
from _common import header, result

ps = header("BUG-0032", "SR3 objective_history is not the documented objective")
rng = np.random.default_rng(0)
Th = rng.standard_normal((200, 6))
y = (Th @ np.array([2.0, 0, 0, -1.0, 0, 0]) + 0.1 * rng.standard_normal(200))[:, None]
lam, nu = 5.0, 1.0
opt = ps.SR3(regularizer="L1", reg_weight_lam=lam, relax_coeff_nu=nu, max_iter=200).fit(Th, y)
w, u = opt.coef_full_.T, opt.coef_.T
# Independent: SR3 objective (Zheng et al. 2019, as in the verbose header):
#   F(w,u) = 1/2 ||y - X w||^2 + lam R(u) + 1/(2 nu) ||w - u||^2,  R = ||.||_1
F = 0.5 * np.sum((y - Th @ w) ** 2) + lam * np.sum(np.abs(u)) + 0.5 / nu * np.sum((w - u) ** 2)
G = 0.5 * np.sum((y - Th @ w) ** 2) + 0.5 * lam * np.sum(np.abs(w)) + 0.5 / nu * np.sum((w - u) ** 2)
last = opt.objective_history[-1]
print(f"independent F(w,u) = {F:.6f}; objective_history[-1] = {last:.6f}; "
      f"1/2 lam R(w) variant = {G:.6f}")
result(abs(last - F) > 1e-6 * abs(F) and abs(last - G) < 1e-6 * abs(G))
