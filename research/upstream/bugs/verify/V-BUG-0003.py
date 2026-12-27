"""V-BUG-0003: odeint path drops default rtol/atol=1e-12. Compare to odeint called directly."""
import numpy as np, pysindy as ps
from scipy.integrate import odeint
print("pysindy", ps.__file__)
t = np.linspace(0, 10, 501); x = np.exp(-t)[:, None]
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1), optimizer=ps.STLSQ(threshold=0.1))
m.fit(x, t=t, x_dot=-x)
print("coef", m.coefficients())
e_ps = np.max(np.abs(m.simulate(np.array([1.0]), t, integrator="odeint")[:, 0] - np.exp(-t)))
e_tight = np.max(np.abs(odeint(lambda y, s: -y, 1.0, t, rtol=1e-12, atol=1e-12)[:, 0] - np.exp(-t)))
e_def = np.max(np.abs(odeint(lambda y, s: -y, 1.0, t)[:, 0] - np.exp(-t)))
e_ivp = np.max(np.abs(m.simulate(np.array([1.0]), t)[:, 0] - np.exp(-t)))
print(f"pysindy odeint err {e_ps:.2e}; raw odeint 1e-12 {e_tight:.2e}; raw odeint default {e_def:.2e}; pysindy solve_ivp {e_ivp:.2e}")
e_kw = np.max(np.abs(m.simulate(np.array([1.0]), t, integrator="odeint", integrator_kws={"rtol":1e-12,"atol":1e-12})[:, 0] - np.exp(-t)))
print(f"pysindy odeint with explicit kws {e_kw:.2e} (explicit tolerances do work)")
print("VERDICT-CHECK:", "CONFIRMS" if e_ps > 100 * e_tight and abs(e_ps - e_def) < 1e-3*max(e_def,1e-30)+1e-15 else "PARTIAL")
