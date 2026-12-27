"""FiniteDifference with even derivative order d and odd `order` achieves order-1 (LD-C18)."""
import numpy as np
from _common import header, result

ps = header("BUG-0006", "FiniteDifference(d=2, order=3) is only second-order accurate")
errs = {}
for n in (65, 513):
    t = np.linspace(0, 2, n)
    x = np.sin(3 * t)[:, None]
    d2 = np.asarray(ps.FiniteDifference(d=2, order=3)(x, t))  # public call, array t
    exact = -9 * np.sin(3 * t)  # independent: analytic second derivative
    interior = slice(5, -5)
    errs[n] = np.nanmax(np.abs(d2[interior, 0] - exact[interior]))
rate = np.log(errs[65] / errs[513]) / np.log(512 / 64)
print(f"interior max error N=65 {errs[65]:.3e}, N=513 {errs[513]:.3e}; observed rate {rate:.2f} (promised 3)")
result(rate < 2.5, f"rate {rate:.2f} < 3")
