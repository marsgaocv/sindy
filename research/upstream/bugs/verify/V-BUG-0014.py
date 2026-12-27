"""V-BUG-0014: score() uses raw x for prediction but smoothed x for fit features.
Independent: amplify the effect with heavy noise; compute both R^2 by hand from coefficients."""
import numpy as np, pysindy as ps
from scipy.signal import savgol_filter
print("pysindy", ps.__file__)
rng = np.random.default_rng(1)
t = np.linspace(0, 10, 1001); dt = t[1] - t[0]
x = np.c_[np.cos(t), -np.sin(t)] + 0.05 * rng.standard_normal((t.size, 2))
diff = ps.SmoothedFiniteDifference(smoother_kws={"window_length": 31, "polyorder": 3})
m = ps.SINDy(differentiation_method=diff, feature_library=ps.PolynomialLibrary(degree=1),
             optimizer=ps.STLSQ(threshold=0.0)).fit(x, t=t)
xs = savgol_filter(x, 31, 3, axis=0)                      # independent smoothing
xd = np.gradient(xs, dt, axis=0, edge_order=2)            # 2nd-order FD like FiniteDifference(order=2)
C = m.coefficients()
def r2(pred):  # sklearn r2_score default 'uniform_average'
    ss_res = ((xd - pred) ** 2).sum(0); ss_tot = ((xd - xd.mean(0)) ** 2).sum(0)
    return np.mean(1 - ss_res / ss_tot)
raw = r2(np.c_[np.ones(len(x)), x] @ C.T); smooth = r2(np.c_[np.ones(len(x)), xs] @ C.T)
s = m.score(x, t=t)
print(f"score={s:.6f} handR2(raw x)={raw:.6f} handR2(smoothed x)={smooth:.6f}")
print("VERDICT-CHECK:", "CONFIRMS" if abs(s - raw) < 1e-6 and abs(s - smooth) > 1e-6 else "REFUTES")
