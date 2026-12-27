"""simulate(integrator='odeint') returns finite non-solution rows (zeros or stale values) after an integration failure (CA-5.2)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0002", "simulate(odeint) returns finite non-solution rows after integration failure")
t_fit = np.linspace(0, 0.5, 51)
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2)).fit(
    (1.0 / (1.0 - t_fit))[:, None], t=t_fit
)
m.optimizer.coef_[:] = 0.0
m.optimizer.coef_[0, 2] = 1.0  # x' = x^2
t = np.linspace(0, 10, 101)
print("independent: x(t)=1/(1-t) diverges at t=1; no finite value is correct for t>1, "
      "least of all x=0 (x' = x^2 >= 0 with x(0)=1 makes x nondecreasing)")
out, exc, warns = call(m.simulate, np.array([1.0]), t, integrator="odeint")
print("pysindy:", fmt_exc(exc), "| warnings:", [w[:80] for w in warns] or "none")
if exc is None:
    tail = out[t > 1.0, 0]
    print(f"shape {out.shape}; rows with t>1: {len(tail)}, finite: {int(np.isfinite(tail).sum())}, "
          f"exactly 0: {int(np.sum(tail == 0.0))}; sample values {np.round(tail[:4], 3).tolist()}")
    print("(the content of the unfilled rows varies between runs: zeros, 1.0 or stale values)")
reproduced = exc is None and np.all(np.isfinite(out[t > 1.0]))
result(reproduced)
