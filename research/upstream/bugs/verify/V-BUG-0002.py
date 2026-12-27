"""V-BUG-0002: simulate(integrator='odeint') returns finite rows past blow-up."""
import warnings, numpy as np, pysindy as ps
print("pysindy", ps.__file__)
t = np.linspace(0, 0.4, 200); x = (2 / (1 - 2 * t))[:, None]
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2), optimizer=ps.STLSQ(threshold=0.1))
m.fit(x, t=t, x_dot=x**2)
tt = np.linspace(0, 1, 201)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    out = m.simulate(np.array([2.0]), tt, integrator="odeint")
past = tt > 0.5
print("shape", out.shape, "finite rows past blowup:", int(np.isfinite(out[past, 0]).sum()), "/", past.sum())
print("sample values past blowup:", out[past, 0][:5], "min past", out[past,0].min())
print("warnings:", [type(x.message).__name__ + ":" + str(x.message)[:50] for x in w])
# analytic: solution is monotone increasing and infinite past 0.5; any finite value below x(0.49) is impossible
bad = np.isfinite(out[past, 0]).sum()
print("VERDICT-CHECK:", "CONFIRMS" if bad > 0 else "REFUTES")
