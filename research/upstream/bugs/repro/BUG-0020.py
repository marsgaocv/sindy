"""STLSQ silences sklearn's ill-conditioning LinAlgWarning; its fallback branch is dead (OP-B-10)."""
import warnings
import numpy as np
from scipy.linalg import LinAlgWarning
from _common import header, call, result

ps = header("BUG-0020", "STLSQ suppresses ill-conditioning warnings (dead fallback)")
t = np.linspace(0, 1, 400)
Th = np.vander(10 * t + 1, 9, increasing=True)  # monomials of a shifted variable: badly conditioned
y = (Th[:, 1] - 0.5 * Th[:, 2])[:, None]
kappa = np.linalg.cond(Th)
G = Th.T @ Th + 1e-5 * np.eye(9)
print(f"independent: cond(Theta) = {kappa:.1e}; cond(Theta^T Theta + alpha I) = {np.linalg.cond(G):.1e} "
      f"(> 1/eps = {1/np.finfo(float).eps:.1e})")
from sklearn.linear_model import ridge_regression
_, _, w_sk = call(ridge_regression, Th, y.ravel(), 1e-5)
_, _, w_ps = call(ps.STLSQ(threshold=0.0, alpha=1e-5).fit, Th, y)
print("sklearn ridge_regression warnings:", [w[:70] for w in w_sk] or "none")
print("STLSQ warnings:", [w[:70] for w in w_ps] or "none")
result(any("LinAlgWarning" in w for w in w_sk) and not any("LinAlgWarning" in w for w in w_ps))
