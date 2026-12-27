"""V-BUG-0001: simulate() via solve_ivp silently truncates on integration failure.
Independent: x' = x^2, x(0)=2, analytic 2/(1-2t), blow-up at t=0.5. Model fitted on exact
derivative data so it is exactly x' = x^2. Sweep integrator settings to see which outcome
(silent truncation / exception) occurs, and compare to raw solve_ivp status."""
import warnings, numpy as np, pysindy as ps
from scipy.integrate import solve_ivp
print("pysindy", ps.__file__)
t = np.linspace(0, 0.4, 200); x = (2 / (1 - 2 * t))[:, None]
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2), optimizer=ps.STLSQ(threshold=0.1))
m.fit(x, t=t, x_dot=x**2)
assert np.allclose(m.coefficients(), [[0, 0, 1]], atol=1e-8)
tt = np.linspace(0, 1, 201)
silent = 0
import sys
CASES = [{"method": "RK45"}, {"method": "RK45", "rtol": 1e-3}, {"method": "DOP853"}]
if "--default" in sys.argv: CASES = [None]
for kws in CASES:
    raw = solve_ivp(lambda s, y: y**2, (0, 1), [2.0], t_eval=tt, **(kws or {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12}))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            out = m.simulate(np.array([2.0]), tt, **({} if kws is None else {"integrator_kws": kws}))
            o = f"shape {out.shape}, {len(w)} warnings"
            if out.shape[0] < len(tt) and not w: silent += 1
        except Exception as e:
            o = f"raises {type(e).__name__}: {str(e)[:50]}"
    print(f"kws={kws}: raw solve_ivp status={raw.status} n={raw.y.shape[1]}; pysindy -> {o}")
print("silent truncations:", silent)
print("VERDICT-CHECK:", "CONFIRMS" if silent else "REFUTES")
