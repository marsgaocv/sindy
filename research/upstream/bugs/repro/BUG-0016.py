"""FiniteDifference rewrites a negative axis on first call; a refit on 3-D data is wrong (CA-5.3, LD-C16)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0016", "negative FiniteDifference.axis mutated on fit; refit uses stale axis")
t = np.arange(400) * 0.01
x2 = np.c_[np.sin(t), np.cos(t)]
x3 = np.broadcast_to(x2, (5, 400, 2)).copy()  # same data on 5 spatial points
truth = np.array([[0, 0, 1], [0, -1, 0]])  # independent: x0' = x1, x1' = -x0
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1))
m.fit(x2, t=0.01)
axis_after = m.differentiation_method.axis
print("axis before fit: -2; after first fit:", axis_after)
_, exc, _ = call(m.fit, x3, t=0.01)
err = np.max(np.abs(m.coefficients() - truth)) if exc is None else np.nan
fresh = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(x3, t=0.01)
err_fresh = np.max(np.abs(fresh.coefficients() - truth))
print(f"refit on 3-D data: {fmt_exc(exc)}; max coef error {err:.3g}; fresh instance error {err_fresh:.1e}")
result(axis_after != -2 and (exc is not None or err > 0.1))
