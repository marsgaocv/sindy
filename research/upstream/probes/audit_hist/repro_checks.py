"""Small reproducibility checks for findings in tests_examples_history.md (pysindy 2.1.0)."""
import warnings
import numpy as np, pysindy as ps
from sklearn.base import clone
rng = np.random.default_rng(0)
# 1. SR3 weighted reg_weight_lam transposed in __init__ -> not clonable
W = np.ones((2, 5)) * 0.01
o = ps.SR3(regularizer="weighted_l1", reg_weight_lam=W)
try:
    clone(o); print("1 clone ok")
except Exception as e:
    print("1 clone FAILS:", type(e).__name__)
# 2. EnsembleOptimizer mutates n_subset during fit
e = ps.EnsembleOptimizer(ps.STLSQ(), bagging=True, replace=False, n_models=3)
x = rng.normal(size=(100, 3)); y = x @ rng.normal(size=(3, 2))
e.fit(x, y); print("2 n_subset after fit(100):", e.n_subset, "get_params:", e.get_params()["n_subset"])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try:
        e.fit(x[:50], y[:50]); print("2 refit(50) ok, n_subset", e.n_subset, [str(i.message)[:60] for i in w])
    except Exception as ex:
        print("2 refit(50) FAILS:", type(ex).__name__, str(ex)[:80])
# 3. Ensemble uses global np.random (no random_state)
np.random.seed(0); e1 = ps.EnsembleOptimizer(ps.STLSQ(), bagging=True, n_models=3).fit(x, y).coef_
np.random.seed(0); e2 = ps.EnsembleOptimizer(ps.STLSQ(), bagging=True, n_models=3).fit(x, y).coef_
print("3 reproducible only via global seed:", np.allclose(e1, e2), "has random_state param:", "random_state" in ps.EnsembleOptimizer(ps.STLSQ(), bagging=True).get_params())
