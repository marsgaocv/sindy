"""compat SINDy.simulate integrator_kws fidelity vs PySINDy 2.1.0 (run in sindy-ref).
(The simulate() edge cases are in p05/p06; the earlier version of this probe hung on
RK45 with an all-NaN rhs, which p06 isolates.)"""
import sys, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
warnings.filterwarnings("ignore")
import pysindy as ps
from sindy.compat import pysindy as cps
from scipy.integrate import solve_ivp
tt = np.arange(0, 10, 0.01)
X = np.column_stack([np.cos(tt), -np.sin(tt)])
up = ps.SINDy().fit(X, t=0.01)
me = cps.SINDy().fit(X, t=0.01)
ts = np.arange(0, 20, 0.01)
for kws in ({"method": "RK45"}, {"method": "LSODA"}, {"method": "LSODA", "rtol": 1e-12, "atol": 1e-12}):
    a = up.simulate(X[0], ts, integrator_kws=dict(kws))
    b = me.simulate(X[0], ts, integrator_kws=dict(kws))
    print(f"compat vs upstream simulate integrator_kws={kws}: max|diff| = {np.max(np.abs(a-b)):.2e}")
a = up.simulate(X[0], ts, integrator="odeint", integrator_kws={"rtol": 1e-12, "atol": 1e-12})
b = me.simulate(X[0], ts, integrator="odeint", integrator_kws={"rtol": 1e-12, "atol": 1e-12})
print(f"odeint with user rtol=atol=1e-12: max|diff| = {np.max(np.abs(a-b)):.2e}")
