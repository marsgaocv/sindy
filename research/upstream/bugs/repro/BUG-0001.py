"""SINDy.simulate returns a silently truncated trajectory when solve_ivp fails (CA-5.1)."""
import numpy as np
from scipy.integrate import solve_ivp
from _common import header, call, fmt_exc, result

ps = header("BUG-0001", "simulate silently truncates when solve_ivp fails")
# Model x' = x^2 (features [1, x0, x0^2]); exact solution from x(0)=1 is 1/(1-t): blows up at t=1.
t_fit = np.linspace(0, 0.5, 51)
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2)).fit(
    (1.0 / (1.0 - t_fit))[:, None], t=t_fit
)
m.optimizer.coef_[:] = 0.0
m.optimizer.coef_[0, 2] = 1.0
t = np.linspace(0, 2, 101)
kws = {"method": "RK45", "rtol": 1e-3, "atol": 1e-6}
# Independent check: scipy itself (hand-written RHS) reports failure for this problem.
ref = solve_ivp(lambda s, x: x**2, (t[0], t[-1]), [1.0], t_eval=t, **kws)
print(f"independent: analytic blow-up at t=1; scipy solve_ivp success={ref.success}, "
      f"status={ref.status}, rows={ref.y.shape[1]}")
out, exc, warns = call(m.simulate, np.array([1.0]), t, integrator_kws=kws)
print("pysindy simulate:", fmt_exc(exc), "| warnings:", warns or "none")
if exc is None:
    print(f"returned shape {out.shape} for {len(t)} requested times")
reproduced = (not ref.success and exc is None and out.shape[0] < len(t)
              and not any("integrat" in w.lower() or "fail" in w.lower() for w in warns))
result(reproduced, "silent truncation" if reproduced else "failure was reported or no truncation")
