"""V-BUG-0008: SmoothedFiniteDifference(axis=1) still smooths along axis 0.
Independent: u = x^2 * sin(t)?? choose u = sin(6x) * t^2 (quadratic in t => SG(polyorder 3) along t exact;
along x it distorts sin(6x)). Compare to scipy savgol along axis=1 + FD."""
import numpy as np, pysindy as ps
from scipy.signal import savgol_filter
print("pysindy", ps.__file__)
xg = np.linspace(0, 1, 41); t = np.linspace(0, 1, 101)
u = (np.sin(6 * xg)[:, None] * (t**2)[None, :])[..., None]
s = ps.SmoothedFiniteDifference(axis=1)
print("smoother_kws:", s.smoother_kws)
d = s(u, t)
exact = (np.sin(6 * xg)[:, None] * 2 * t[None, :])[..., None]
ref = ps.FiniteDifference(axis=1)(savgol_filter(u, 11, 3, axis=1), t)
I = (slice(5, -5), slice(5, -5), 0)
e_ps = np.max(np.abs(d[I] - exact[I])); e_ref = np.max(np.abs(ref[I] - exact[I]))
print(f"pysindy interior err {e_ps:.2e}; smooth-along-t reference err {e_ref:.2e}")
print("smoothed_x_ distorted along x:", np.max(np.abs(s.smoothed_x_[I]-u[I])))
print("VERDICT-CHECK:", "CONFIRMS" if s.smoother_kws.get("axis") == 0 and e_ps > 10 * e_ref else "REFUTES")
