"""Fit-level consequence of p01(b): duplicated library columns (Polynomial + Identity, a common
PySINDy pattern) with STLSQ(unbias=False) report full rank on a rank-deficient design."""
import sys
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
import sindy
from sindy import libraries as L

rng = np.random.default_rng(1)
t = np.arange(0, 10, 0.01)
x = np.column_stack([np.cos(t), -np.sin(t)]) + 0.0 * rng.standard_normal((t.size, 2))
lib = sindy.Polynomial(2) + sindy.Polynomial(1, include_bias=False)   # x0, x1 appear twice
seen = {}
for seed in range(40):
    xn = x + 1e-3 * np.random.default_rng(seed).standard_normal(x.shape)
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.0, unbias=False)).fit(xn, dt=0.01)
    s = m.status.solver
    key = (s.solve_method[0], s.rank[0], s.n_columns[0], s.rank_deficient)
    seen.setdefault(key, (seed, s.cond[0]))
for k, v in seen.items():
    print("method/rank/ncols/rank_deficient =", k, " first seed", v[0], " reported cond", f"{v[1]:.3g}")
print("true rank of Θ:", np.linalg.matrix_rank(lib.transform(x)), "of", lib.n_terms(2))
