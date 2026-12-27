"""V-BUG-0012: STLSQ.complexity at threshold=0. Independent: count nonzeros of coef_ + (intercept nonzero)."""
import numpy as np, pysindy as ps
print("pysindy", ps.__file__)
rng = np.random.default_rng(7); X = rng.standard_normal((60, 3)); Y = X @ np.array([[1.0, 2.0], [0, 0.5], [3, 0]])
for thr in [0.0, 1e-12, 0.1]:
    o = ps.STLSQ(threshold=thr).fit(X, Y)
    indep = np.count_nonzero(o.coef_) + np.count_nonzero(o.intercept_)
    print(f"thr={thr}: coef nnz={np.count_nonzero(o.coef_)} intercept={o.intercept_!r} complexity={o.complexity} independent={indep}")
o0 = ps.STLSQ(threshold=0.0).fit(X, Y)
m = ps.SINDy(optimizer=ps.STLSQ(threshold=0.0), feature_library=ps.PolynomialLibrary(degree=1)).fit(np.exp(-np.arange(50)*0.1)[:,None], t=0.1)
print("SINDy.complexity at thr 0:", m.complexity, "nnz", np.count_nonzero(m.coefficients()))
print("VERDICT-CHECK:", "CONFIRMS" if o0.complexity == np.count_nonzero(o0.coef_) + 1 and o0.intercept_ == 0 else "REFUTES")
