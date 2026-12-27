"""BaseOptimizer.set_params returns None and skips constructor validation (OP-B-7, CA-5.5)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0022", "optimizer set_params returns None and skips validation")
r = ps.STLSQ().set_params(threshold=0.2)
print("STLSQ().set_params(threshold=0.2) returned:", r)
_, e_ctor, _ = call(ps.STLSQ, max_iter=-1)
_, e_set, _ = call(lambda: ps.STLSQ().set_params(max_iter=-1))
print("constructor max_iter=-1:", fmt_exc(e_ctor), "| set_params(max_iter=-1):", fmt_exc(e_set))
from sklearn.model_selection import GridSearchCV
rng = np.random.default_rng(0)
Th = rng.standard_normal((60, 4)); y = Th @ np.array([1.0, 0, 0, 2.0])
_, e_gs, _ = call(GridSearchCV(ps.STLSQ(), {"threshold": [0.1, 0.5]}, cv=3).fit, Th, y)
print("GridSearchCV(STLSQ):", fmt_exc(e_gs))
print("independent expectation (sklearn contract): set_params returns self")
result(r is None or (e_ctor is not None and e_set is None))
