"""SINDy.score predicts on raw x but its target comes from smoothed x (CA-5.15)."""
import numpy as np
from scipy.signal import savgol_filter
from _common import header, result

ps = header("BUG-0014", "score() mixes raw-x predictions with a smoothed-x target")
rng = np.random.default_rng(0)
t = np.linspace(0, 10, 501)
dt = t[1] - t[0]
x = np.c_[np.sin(t), np.cos(t)] + 0.05 * rng.standard_normal((501, 2))
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1),
             differentiation_method=ps.SmoothedFiniteDifference(axis=-2)).fit(x, t=dt)
C = m.coefficients()  # (2, 3) over features [1, x0, x1]
# Independent pipeline with SciPy/NumPy: Savitzky-Golay (11, 3) then 2nd-order FD.
xs = savgol_filter(x, 11, 3, axis=0)
target = np.gradient(xs, dt, axis=0, edge_order=2)
theta = lambda z: np.c_[np.ones(len(z)), z]  # noqa: E731
def r2(y, p):
    return np.mean(1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0))
r2_raw = r2(target, theta(x) @ C.T)
r2_smooth = r2(target, theta(xs) @ C.T)
s = m.score(x, t=dt)
print(f"pysindy score {s:.6f}; independent R2(predict on raw x) {r2_raw:.6f}; "
      f"R2(predict on smoothed x, consistent with fit) {r2_smooth:.6f}")
result(abs(s - r2_raw) < 1e-6 and abs(s - r2_smooth) > 1e-4)
