"""V-BUG-0034: WrappedOptimizer(Lasso) default unbias=True.
Independent check: own proximal-gradient (ISTA) solve of sklearn's Lasso objective
(1/2n)||y-Xw||^2 + alpha||w||_1, then OLS on its support; compare to WrappedOptimizer.coef_
with default and unbias=False. Also checks whether SINDy.predict uses the same coefficients
that coefficients()/equations() report."""
import numpy as np, pysindy as ps
from sklearn.linear_model import Lasso
print("pysindy", ps.__version__, ps.__file__)
rng = np.random.default_rng(7)
n = 200; X = rng.standard_normal((n, 6)); y = X @ np.array([2.0, 0, 0, -1.0, 0, 0]) + 0.05 * rng.standard_normal(n)
alpha = 0.3
L = np.linalg.norm(X, 2) ** 2 / n; w = np.zeros(6)
for _ in range(20000):
    g = w - (X.T @ (X @ w - y) / n) / L
    w = np.sign(g) * np.maximum(np.abs(g) - alpha / L, 0)
supp = np.abs(w) > 1e-10
ols = np.zeros(6); ols[supp] = np.linalg.lstsq(X[:, supp], y, rcond=None)[0]
c_def = ps.WrappedOptimizer(Lasso(alpha=alpha, fit_intercept=False)).fit(X, y).coef_.ravel()
c_nob = ps.WrappedOptimizer(Lasso(alpha=alpha, fit_intercept=False), unbias=False).fit(X, y).coef_.ravel()
print("ISTA lasso", np.round(w, 4)); print("OLS on support", np.round(ols, 4))
print("Wrapped default", np.round(c_def, 4)); print("Wrapped unbias=False", np.round(c_nob, 4))
default_is_ols = np.allclose(c_def, ols, atol=1e-6) and not np.allclose(c_def, w, atol=1e-3)
nob_is_lasso = np.allclose(c_nob, w, atol=1e-4)
# predict vs coef_ consistency inside SINDy
t = np.linspace(0, 10, 1001); xs = np.c_[np.cos(t), -np.sin(t)] + 0.0
m = ps.SINDy(optimizer=ps.WrappedOptimizer(Lasso(alpha=0.05, fit_intercept=False)),
             feature_library=ps.PolynomialLibrary(degree=1)).fit(xs, t=t)
theta = m.feature_library.transform(xs)
pred_coef = np.asarray(theta) @ m.coefficients().T
pred = m.predict(xs)
gap = np.max(np.abs(pred - pred_coef))
print(f"SINDy.predict vs Theta @ coefficients().T: max |diff| = {gap:.3e}")
print("VERDICT-CHECK:", "CONFIRMS" if default_is_ols and nob_is_lasso else "PARTIAL")
lasso_coefs = np.vstack([e.coef_ for e in m.optimizer.optimizer.estimators_])
gap_lasso = np.max(np.abs(pred - np.asarray(theta) @ lasso_coefs.T))
print(f"SINDy.predict vs Theta @ (wrapped Lasso estimators' coef_).T: max |diff| = {gap_lasso:.3e}")
print("ADDITIONAL FINDING:", "predict/simulate use the biased Lasso coefficients while coefficients()/equations() report the unbiased ones" if gap > 1e-6 and gap_lasso < 1e-10 else "none")
