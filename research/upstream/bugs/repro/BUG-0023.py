"""initial_guess is interpreted in normalized units when normalize_columns=True (OP-B-6)."""
import numpy as np
from _common import header, result

ps = header("BUG-0023", "initial_guess silently rescaled by column norms under normalize_columns")
rng = np.random.default_rng(0)
Th = rng.standard_normal((500, 3)) * np.array([1.0, 30.0, 0.01])
xi = np.array([[2.0, -1.0, 50.0]])  # (n_targets, n_features), physical units
y = Th @ xi.T
opt = ps.SR3(initial_guess=xi, normalize_columns=True, max_iter=1, reg_weight_lam=0.0)
opt.fit(Th, y)
first = np.asarray(opt.history_[0]).ravel()
norms = np.linalg.norm(Th, axis=0)
print("initial_guess (physical units):", xi.ravel())
print("history_[0] (stored starting iterate):", np.round(first, 6))
print("independent: initial_guess / column norms =", np.round(xi.ravel() / norms, 6))
result(np.allclose(first, xi.ravel() / norms, rtol=1e-6) and not np.allclose(first, xi.ravel()))
