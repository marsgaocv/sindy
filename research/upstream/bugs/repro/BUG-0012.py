"""STLSQ.complexity counts one extra term when threshold=0 (OP-B-20)."""
import numpy as np
from _common import header, result

ps = header("BUG-0012", "STLSQ.complexity off by one at threshold=0")
rng = np.random.default_rng(0)
Th = rng.standard_normal((100, 6))
y = Th @ rng.standard_normal((6, 2))
opt = ps.STLSQ(threshold=0.0).fit(Th, y)
nnz = int(np.count_nonzero(opt.coef_))  # independent: number of nonzero coefficients
print(f"count_nonzero(coef_) = {nnz}; STLSQ.complexity = {opt.complexity}; intercept_ = {opt.intercept_!r}")
result(opt.complexity != nnz)
