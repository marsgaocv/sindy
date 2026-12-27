"""Independent check BUG-0049: EnsembleOptimizer state leaks across fits."""
import numpy as np
import pysindy as ps
print("pysindy", ps.__file__)
rng = np.random.default_rng(1)
X1 = rng.standard_normal((1000, 4)); y1 = (X1 @ np.array([2.0, 0, 0, 0]))[:, None]
X2 = rng.standard_normal((200, 4));  y2 = (X2 @ np.array([0, 0, 0, 3.0]))[:, None]
np.random.seed(0)
e = ps.EnsembleOptimizer(ps.STLSQ(threshold=0.1), bagging=True, n_models=5)
e.fit(X1, y1); n1 = len(e.coef_list); ns1 = e.n_subset
e.fit(X2, y2); n2 = len(e.coef_list)
# fresh optimizer on X2 alone: independent reference is lstsq (exact data)
ref = np.linalg.lstsq(X2, y2, rcond=None)[0].ravel()
print("after fit1 len(coef_list)", n1, "n_subset", ns1, "| after fit2 len", n2, "n_subset", e.n_subset)
print("refit coef_", np.round(e.coef_.ravel(), 3), "lstsq truth", np.round(ref, 3))
bad = n2 != 5 or not np.allclose(e.coef_.ravel(), ref, atol=1e-6)
print("VERDICT-CHECK:", "CONFIRMS" if bad else "REFUTES")
