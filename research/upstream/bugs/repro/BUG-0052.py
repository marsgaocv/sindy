"""FiniteDifference(periodic=True) is broken for odd `order` (LD-C1)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0052", "FiniteDifference(periodic=True) fails for odd order")
n = 64
t = np.arange(n) * 2 * np.pi / n
x = np.sin(t)[:, None]
exact = np.cos(t)  # independent: analytic derivative of a periodic signal
bad = False
for order in (1, 2, 3, 4):
    d, exc, _ = call(ps.FiniteDifference(order=order, periodic=True), x, t)
    if exc is not None:
        print(f"order={order}: {fmt_exc(exc)}"); bad |= order % 2 == 1; continue
    nn = int(np.isnan(d).sum())
    err = np.nanmax(np.abs(d[:, 0] - exact))
    print(f"order={order}: NaNs {nn}; max error {err:.2e}")
    if order % 2 == 1:
        bad |= nn > 0
print("independent expectation: periodic stencils cover every point, so no NaN and no error")
result(bad)
