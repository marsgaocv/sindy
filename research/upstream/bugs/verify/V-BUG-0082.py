"""V-BUG-0082: spurious AxesWarning on 1-D input.
Independent check: x = exp(-t) solves x' = -x analytically; a correct fit is [0, -1]
(bias, x0). Count AxesWarnings in fit/predict for 1-D and for the equivalent (n,1) input."""
import warnings, numpy as np, pysindy as ps
print("pysindy", ps.__version__, ps.__file__)
t = np.linspace(0, 2, 201); x1 = np.exp(-t)
def run(x):
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1), optimizer=ps.STLSQ(threshold=0.05)).fit(x, t=t)
            m.predict(x); c = m.coefficients().ravel()
        except Exception as e:
            return None, f"{type(e).__name__}: {e}", 0
    n = sum(type(w.message).__name__ == "AxesWarning" for w in W)
    return c, [str(w.message) for w in W if type(w.message).__name__ == "AxesWarning"][:1], n
for name, x in (("1-D", x1), ("(n,1)", x1[:, None])):
    c, msg, n = run(x); print(f"{name}: coef={None if c is None else np.round(c, 4)} AxesWarnings={n} {msg}")
c1, _, n1 = run(x1); c2, _, n2 = run(x1[:, None])
ok = c1 is not None and np.allclose(c1, [0, -1], atol=1e-3)
print("VERDICT-CHECK:", "CONFIRMS" if ok and n1 > 0 and n2 == 0 else ("REFUTES (1-D rejected/no warning)" if c1 is None or n1 == 0 else "PARTIAL"))
# Same 1-D x with a scalar time step instead of a t array
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter("always")
    try:
        m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1), optimizer=ps.STLSQ(threshold=0.05)).fit(x1, t=t[1] - t[0])
        print("1-D x, scalar dt: coef", np.round(m.coefficients().ravel(), 4),
              "AxesWarnings", sum(type(w.message).__name__ == "AxesWarning" for w in W))
    except Exception as e:
        print("1-D x, scalar dt: raises", type(e).__name__, e)
