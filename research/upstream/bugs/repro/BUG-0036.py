"""SpectralDerivative silently assumes uniform spacing for a non-uniform t array (CA-5.14, LD-C12)."""
import numpy as np
from _common import header, call, result

ps = header("BUG-0036", "SpectralDerivative wrong on non-uniform t, no warning")
rng = np.random.default_rng(0)
n = 128
t = np.sort(rng.uniform(0, 2 * np.pi, n)); t[0], t[-1] = 0.0, 2 * np.pi * (n - 1) / n
x = np.sin(t)[:, None]
exact = np.cos(t)  # independent: analytic
d, exc, warns = call(ps.SpectralDerivative(), x, t)
err = np.max(np.abs(np.asarray(d)[:, 0] - exact))
err_fd = np.nanmax(np.abs(ps.FiniteDifference()(x, t)[:, 0] - exact))
print(f"SpectralDerivative max error {err:.3f}; FiniteDifference max error {err_fd:.2e}; warnings: {warns or 'none'}")
result(exc is None and err > 0.1 and not warns)
