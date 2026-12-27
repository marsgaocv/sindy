"""V-BUG-0011: NumPy scalar dt rejected. Independent: float(dt) works and recovers x'=-2x."""
import numpy as np, pysindy as ps
print("pysindy", ps.__file__)
t = np.arange(300) * 0.01; x = np.exp(-2 * t)[:, None]
out = {}
for dt in [0.01, np.float64(0.01), np.float32(0.01), np.int64(1), np.int32(1)]:
    xx = x if not isinstance(dt, np.integer) else np.exp(-0.02 * np.arange(300))[:, None]
    try:
        c = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(xx, t=dt).coefficients()
        out[repr(dt)] = np.round(c, 3).tolist()
    except Exception as e:
        out[repr(dt)] = type(e).__name__ + ": " + str(e)[:50]
    print(repr(dt), out[repr(dt)])
print("VERDICT-CHECK:", "CONFIRMS" if "TypeError" in str(out["np.float32(0.01)"]) else "REFUTES")
