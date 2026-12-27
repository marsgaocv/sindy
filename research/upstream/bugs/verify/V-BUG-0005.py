"""V-BUG-0005: explicit FiniteDifference() differentiates axis 0, SINDy implicit default is axis -2.
Independent: u(x,t) = cos(x) * exp(-2t) => u_t = -2u. Gridded (n_x, n_t, 1)."""
import warnings, numpy as np, pysindy as ps
print("pysindy", ps.__file__)
xg = np.linspace(0, 1, 30); t = np.linspace(0, 1, 50)
u = (np.cos(xg)[:, None] * np.exp(-2 * t)[None, :])[..., None]
lib = ps.PolynomialLibrary(degree=1)
out = {}
for name, dm in [("implicit", None), ("FD()", ps.FiniteDifference()), ("FD(axis=-2)", ps.FiniteDifference(axis=-2)), ("FD(axis=1)", ps.FiniteDifference(axis=1))]:
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = ps.SINDy(feature_library=lib, optimizer=ps.STLSQ(threshold=0.05), differentiation_method=dm).fit(u, t=t)
        out[name] = (np.round(m.coefficients(), 3).tolist(), len(w))
    except Exception as e:
        out[name] = type(e).__name__ + ": " + str(e)[:60]
    print(name, out[name])
print("FD docstring documents axis default 0:", "axis: int, optional (default 0)" in ps.FiniteDifference.__doc__)
ok = isinstance(out["implicit"], tuple) and abs(out["implicit"][0][0][1] + 2) < 1e-2
wrong = (not isinstance(out["FD()"], tuple)) or abs(out["FD()"][0][0][1] + 2) > 0.5
print("VERDICT-CHECK:", "CONFIRMS" if ok and wrong else "REFUTES")
# shape dependence: does the wrong-axis default crash or fit silently?
for nx, nt in [(30, 50), (60, 50), (50, 50)]:
    xg = np.linspace(0, 1, nx); t = np.linspace(0, 1, nt)
    u = (np.cos(xg)[:, None] * np.exp(-2 * t)[None, :])[..., None]
    try:
        m = ps.SINDy(feature_library=lib, optimizer=ps.STLSQ(threshold=0.05), differentiation_method=ps.FiniteDifference()).fit(u, t=t)
        print(f"n_x={nx}, n_t={nt}: FD() fits silently, coef {np.round(m.coefficients(),3).tolist()} (true -2)")
    except Exception as e:
        print(f"n_x={nx}, n_t={nt}: FD() raises {type(e).__name__}")
# scalar dt (common usage): silent?
xg = np.linspace(0, 1, 30); t = np.linspace(0, 1, 50)
u = (np.cos(xg)[:, None] * np.exp(-2 * t)[None, :])[..., None]
try:
    m = ps.SINDy(feature_library=lib, optimizer=ps.STLSQ(threshold=0.05), differentiation_method=ps.FiniteDifference()).fit(u, t=t[1]-t[0])
    print(f"scalar dt, n_x=30,n_t=50: FD() fits silently, coef {np.round(m.coefficients(),3).tolist()} (true [0,-2])")
except Exception as e:
    print("scalar dt: raises", type(e).__name__, str(e)[:60])
