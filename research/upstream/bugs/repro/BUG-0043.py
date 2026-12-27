"""A single trajectory given as a nested Python list fails with AttributeError (CA 3.1 P11b, DAT-01)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0043", "nested-list x raises AttributeError instead of being converted or rejected clearly")
t = np.arange(100) * 0.01
x = np.c_[np.sin(t), np.cos(t)]
ok = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(x, t=0.01).coefficients()
print("ndarray x: max |coef - truth| =", f"{np.max(np.abs(ok - np.array([[0,0,1],[0,-1,0]]))):.1e}",
      "(independent truth x0'=x1, x1'=-x0)")
_, exc, _ = call(ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit, x.tolist(), t=0.01)
print("x.tolist():", fmt_exc(exc))
result(isinstance(exc, AttributeError))
