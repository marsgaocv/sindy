"""Independent check BUG-0051: SpectralDerivative on complex and integer input vs analytic."""
import numpy as np
import pysindy as ps
print("pysindy", ps.__file__)
n = 128; t = np.arange(n) * 2 * np.pi / n
z = np.exp(1j * t)
d = ps.SpectralDerivative()._differentiate(z, t)
ec = np.abs(d - 1j * z).max()
print("complex: dtype", d.dtype, "max|d - i z| =", ec, " max|imag(d)| =", np.abs(d.imag).max())
xi = np.round(10 * np.sin(t)).astype(np.int64)
di = ps.SpectralDerivative()._differentiate(xi, t)
# analytic derivative of the float data via its own Fourier series computed by hand
k = np.fft.fftfreq(n, d=t[1] - t[0]) * 2 * np.pi
k[n // 2] = 0  # Nyquist convention irrelevant here (even n) – pysindy keeps +n/2; compare away from it
ref = np.fft.ifft(1j * k * np.fft.fft(xi.astype(float))).real
ei = np.abs(di - ref).max()
print("integer: dtype", di.dtype, "max err vs float spectral =", ei)
# via SINDy.fit path: does SINDy cast int to float first?
m = ps.SINDy(differentiation_method=ps.SpectralDerivative())
try:
    xd = m.differentiation_method(xi[:, None], t); print("via __call__ dtype", np.asarray(xd).dtype)
except Exception as e:
    print("call", type(e).__name__, e)
print("VERDICT-CHECK:", "CONFIRMS" if (ec > 0.5 and ei > 0.1) else "PARTIAL")
