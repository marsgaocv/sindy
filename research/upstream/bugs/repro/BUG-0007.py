"""FiniteDifference(is_uniform=True) on a non-uniform t array silently uses t[1]-t[0] (DIF-05)."""
import numpy as np
from _common import header, call, result

ps = header("BUG-0007", "is_uniform=True is not validated against the t array")
s = np.linspace(0, 1, 257)
t = 2.0 * s**2  # stretched grid on [0, 2]
x = np.sin(t)[:, None]
exact = np.cos(t)  # independent: analytic derivative
ratio = np.max(np.diff(t)) / np.min(np.diff(t))
d, exc, warns = call(ps.FiniteDifference(is_uniform=True), x, t)
err_u = np.nanmax(np.abs(d[:, 0] - exact))
err_n = np.nanmax(np.abs(ps.FiniteDifference()(x, t)[:, 0] - exact))
print(f"grid spacing ratio max/min = {ratio:.0f}; is_uniform=True max error {err_u:.3f}; "
      f"is_uniform=False max error {err_n:.2e}; warnings: {warns or 'none'}")
result(err_u > 0.1 and not warns)
