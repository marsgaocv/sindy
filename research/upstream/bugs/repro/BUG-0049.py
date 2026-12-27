"""EnsembleOptimizer keeps coef_list across fits and writes n_subset back (CA-5.4, OP-B-13)."""
import numpy as np
from _common import header, call, result

ps = header("BUG-0049", "EnsembleOptimizer state leaks across fits")
rng = np.random.default_rng(0)
Th = rng.standard_normal((1000, 4))
Y1 = (Th @ np.array([1.0, 0, 0, 0]))[:, None]
Y2 = (Th @ np.array([0, 0, 0, 3.0]))[:, None]
np.random.seed(0)  # EnsembleOptimizer only uses the global RNG
opt = ps.EnsembleOptimizer(ps.STLSQ(threshold=0.1), bagging=True, n_models=5)
opt.fit(Th, Y1)
n1, sub1 = len(opt.coef_list), opt.get_params()["n_subset"]
opt.fit(Th[:200], Y2[:200])
n2, sub2 = len(opt.coef_list), opt.get_params()["n_subset"]
print("independent expectation: each fit uses 5 models on its own data; n_subset stays None (constructor value)")
print(f"after fit 1: len(coef_list)={n1}, n_subset={sub1}; after fit 2 on 200 rows: len(coef_list)={n2}, n_subset={sub2}")
print("fit-2 aggregated coef_:", np.round(opt.coef_, 3).tolist(), " (independent truth: [0,0,0,3])")
result(n2 != 5 or sub1 is not None)
