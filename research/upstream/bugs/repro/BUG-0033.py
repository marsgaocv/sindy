"""BaseOptimizer.fit reads y.ndim before converting: a list y raises AttributeError (OP-B-28)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0033", "optimizer.fit(X, list_y) raises AttributeError")
rng = np.random.default_rng(0)
X = rng.standard_normal((30, 3))
y = list(X @ np.array([1.0, 0.0, -2.0]))
print("independent: np.linalg.lstsq(X, np.asarray(y)) =", np.round(np.linalg.lstsq(X, np.asarray(y), rcond=None)[0], 6))
_, exc, _ = call(ps.STLSQ(threshold=0.1).fit, X, y)
print("STLSQ.fit(X, list):", fmt_exc(exc))
result(isinstance(exc, AttributeError))
