"""Integer input gives integer (truncated) output from FiniteDifference and CustomLibrary (LD-C21)."""
import numpy as np
from _common import header, call, result

ps = header("BUG-0028", "integer input -> integer output (silent truncation)")
x = (np.arange(10) ** 2)[:, None]  # int64
dt = 3.0
t = np.arange(10) * dt
d = np.asarray(ps.FiniteDifference()(x, t))  # public call, array t
# Independent: 2nd-order central difference by hand in float64.
xf = x[:, 0].astype(float)
ref = (xf[2:] - xf[:-2]) / (2 * dt)
print(f"FiniteDifference dtype {d.dtype}; interior {np.asarray(d[1:-1, 0]).tolist()[:4]} vs exact {np.round(ref[:4], 4).tolist()}")
print("endpoint values (should be finite or NaN):", d[0, 0], d[-1, 0])
lib = ps.CustomLibrary(library_functions=[lambda a: np.exp(a / 4)]).fit(x)
c = lib.transform(x)
print(f"CustomLibrary exp(a/4) dtype {np.asarray(c).dtype}; first values {np.asarray(c)[:3, 0].tolist()} "
      f"vs exact {np.round(np.exp(xf[:3] / 4), 4).tolist()}")
fd_bad = np.issubdtype(d.dtype, np.integer) and not np.allclose(np.asarray(d[1:-1, 0], float), ref)
cl_bad = not np.allclose(np.asarray(c, float)[:, 0], np.exp(xf / 4))
result(fd_bad or cl_bad, f"FD truncated: {fd_bad}; CustomLibrary truncated: {cl_bad}")
