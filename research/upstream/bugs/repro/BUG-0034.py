"""WrappedOptimizer defaults to unbias=True and silently replaces e.g. a Lasso solution by OLS on its support (OPT-27)."""
import numpy as np
from sklearn.linear_model import Lasso
from _common import header, result

ps = header("BUG-0034", "WrappedOptimizer(Lasso) returns an unbiased OLS refit by default")
rng = np.random.default_rng(0)
n, p = 200, 6
X = rng.standard_normal((n, p))
y = X @ np.array([2.0, 0, 0, -1.0, 0, 0]) + 0.1 * rng.standard_normal(n)
alpha = 0.3
# Independent: Lasso with sklearn's scaling (1/(2n))||y-Xw||^2 + alpha||w||_1 via ISTA.
L = np.linalg.norm(X, 2) ** 2 / n
w = np.zeros(p)
for _ in range(5000):
    z = w - X.T @ (X @ w - y) / n / L
    w = np.sign(z) * np.maximum(np.abs(z) - alpha / L, 0)
S = np.abs(w) > 0
ols = np.zeros(p); ols[S] = np.linalg.lstsq(X[:, S], y, rcond=None)[0]
c = ps.WrappedOptimizer(Lasso(alpha=alpha, fit_intercept=False)).fit(X, y[:, None]).coef_.ravel()
print("independent Lasso:", np.round(w, 4))
print("independent OLS on Lasso support:", np.round(ols, 4))
print("WrappedOptimizer(Lasso) default coef_:", np.round(c, 4))
result(np.allclose(c, ols, atol=1e-6) and not np.allclose(c, w, atol=1e-3))
