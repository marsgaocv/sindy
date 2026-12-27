"""V-BUG-0016: FiniteDifference(axis=-2) rewrites self.axis on first call; refit on 3-D data.
Independent: analytic dynamics x0'=x1, x1'=-x0 and np.gradient along the time axis."""
import numpy as np, warnings, pysindy as ps
warnings.simplefilter("ignore")
print("pysindy", ps.__file__)
t = np.linspace(0, 2 * np.pi, 400)
x2 = np.c_[np.sin(t), np.cos(t)]
x3 = np.stack([np.c_[np.sin(t + p), np.cos(t + p)] for p in range(5)])  # (5 space, 400 time, 2)
fd = ps.FiniteDifference(axis=-2)
fd(x2, t); ax_after = fd.get_params()["axis"]
ref = np.gradient(x3, t, axis=1, edge_order=2)
try:
    d = fd(x3, t); direct = float(np.nanmax(np.abs(d[:, 2:-2] - ref[:, 2:-2])))
except Exception as e:
    direct = type(e).__name__
true = np.array([[0, 0, 1], [0, -1, 0]])
m = ps.SINDy(differentiation_method=ps.FiniteDifference(axis=-2), feature_library=ps.PolynomialLibrary(degree=1),
             optimizer=ps.STLSQ(threshold=0.1))
m.fit(x2, t=t); e2 = np.abs(m.coefficients() - true).max()
try:
    m.fit(x3, t=t); refit = float(np.abs(m.coefficients() - true).max())
except Exception as e:
    refit = type(e).__name__
fresh = ps.SINDy(differentiation_method=ps.FiniteDifference(axis=-2), feature_library=ps.PolynomialLibrary(degree=1),
                 optimizer=ps.STLSQ(threshold=0.1)).fit(x3, t=t)
ef = np.abs(fresh.coefficients() - true).max()
print(f"axis after 2-D call: {ax_after}; direct 3-D derivative err: {direct}; SINDy 2-D err {e2:.2e}, refit-3D err {refit}, fresh-3D err {ef:.2e}")
bad = ax_after != -2 and (not isinstance(refit, float) or refit > 0.1) and ef < 1e-3
print("VERDICT-CHECK:", "CONFIRMS" if bad else "REFUTES")
# variant with scalar dt (registry's form)
dt = t[1] - t[0]
m2 = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1), optimizer=ps.STLSQ(threshold=0.1)).fit(x2, t=dt)
try:
    m2.fit(x3, t=dt); r2 = float(np.abs(m2.coefficients() - true).max())
except Exception as e:
    r2 = type(e).__name__
print("implicit-default diff, scalar dt: refit-3D err", r2, "(silent if float)")
print("VERDICT-CHECK:", "CONFIRMS" if (not isinstance(r2, float) or r2 > 0.1) else "PARTIAL")
