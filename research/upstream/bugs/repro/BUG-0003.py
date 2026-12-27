"""simulate(integrator='odeint') silently replaces the default 1e-12 tolerances by odeint's ~1.5e-8 (CA-5.2)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0003", "simulate(odeint) silently drops the default rtol=atol=1e-12")
t = np.linspace(0, 10, 201)
x = np.exp(-t)[:, None]
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(x, t=t)
m.optimizer.coef_[:] = [[0.0, -1.0]]  # x' = -x exactly
exact = np.exp(-t)  # independent: analytic solution
e_ivp = np.max(np.abs(m.simulate(np.array([1.0]), t)[:, 0] - exact))
out, exc, _ = call(m.simulate, np.array([1.0]), t, integrator="odeint")
e_ode = np.max(np.abs(out[:, 0] - exact)) if exc is None else np.nan
print(f"max |error| vs exp(-t): solve_ivp default (LSODA 1e-12) {e_ivp:.2e}; odeint default {e_ode:.2e}")
print("the signature default integrator_kws advertises rtol=atol=1e-12 for both integrators")
result(exc is None and e_ode > 100 * max(e_ivp, 1e-12),
       "odeint ran at a looser tolerance than advertised" )
