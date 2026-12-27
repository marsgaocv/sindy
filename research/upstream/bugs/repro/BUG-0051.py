"""SpectralDerivative drops the imaginary part of complex input and truncates integer input (LD-C12)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0051", "SpectralDerivative discards imaginary part / truncates integer input")
n = 64
t = np.arange(n) * 2 * np.pi / n
z = np.exp(1j * t)[:, None]  # independent: d/dt e^{it} = i e^{it}
d, exc, _ = call(ps.SpectralDerivative()._differentiate, z, t[1] - t[0])
err_c = np.max(np.abs(d - 1j * z)) if exc is None else np.nan
print(f"complex input: {fmt_exc(exc)}; output dtype {None if d is None else d.dtype}; "
      f"max |d - i z| = {err_c:.3g} (exact spectral derivative: ~1e-14)")
# Integer input: x = round(10 sin t) is periodic; exact spectral derivative computed with numpy FFT.
xi = np.round(10 * np.sin(t)).astype(np.int64)[:, None]
k = np.fft.fftfreq(n, d=t[1] - t[0]) * 2 * np.pi
ref = np.real(np.fft.ifft(1j * k * np.fft.fft(xi[:, 0].astype(float))))
di = ps.SpectralDerivative()._differentiate(xi, t[1] - t[0])
err_i = np.max(np.abs(np.asarray(di[:, 0], float) - ref))
print(f"integer input: output dtype {di.dtype}; max |d - FFT reference| = {err_i:.3g}")
result(err_c > 0.5 or (np.issubdtype(di.dtype, np.integer) and err_i > 0.1),
       f"complex error {err_c:.3g}; integer truncation error {err_i:.3g}")
