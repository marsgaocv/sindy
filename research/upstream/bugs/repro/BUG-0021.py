"""STLSQ ConvergenceWarning message is missing its f-prefix (OP-B-11)."""
import numpy as np
from _common import header, call, result

ps = header("BUG-0021", "STLSQ non-convergence warning prints a literal {self.max_iter}")
rng = np.random.default_rng(0)
Th = rng.standard_normal((50, 8))
y = Th @ rng.standard_normal((8, 1)) + 0.1 * rng.standard_normal((50, 1))
_, _, w = call(ps.STLSQ(threshold=0.5, max_iter=1).fit, Th, y)
conv = [m for m in w if "converge" in m]
print("warnings:", conv or "none")
print("independent expectation: the message should contain the integer max_iter=1")
result(any("{self.max_iter}" in m for m in conv))
