"""NumPy scalar dt (np.float32, np.int64) raises TypeError in SINDy.fit (CA-5.8)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0011", "np.float32 / np.int64 time step rejected with TypeError")
t = np.arange(400) * 0.01
x = np.c_[np.sin(t), np.cos(t)]  # x0' = x1, x1' = -x0 (independent, analytic)
truth = np.array([[0, 0, 1], [0, -1, 0]])
lib = lambda: ps.PolynomialLibrary(degree=1)  # noqa: E731
ok = ps.SINDy(feature_library=lib()).fit(x, t=float(np.float32(0.01))).coefficients()
print("python float dt: max |coef - truth| =", f"{np.max(np.abs(ok - truth)):.1e}")
failed = []
for dt in (np.float32(0.01), np.int64(1)):
    _, exc, _ = call(ps.SINDy(feature_library=lib()).fit, x, t=dt)
    print(f"dt={dt!r}: {fmt_exc(exc)}")
    failed.append(isinstance(exc, TypeError))
for label, tt in (("python list t", list(t)), ("t of shape (n,1)", t[:, None])):
    _, exc, _ = call(ps.SINDy(feature_library=lib()).fit, x, t=tt)
    print(f"{label}: {fmt_exc(exc)}")
result(any(failed))
