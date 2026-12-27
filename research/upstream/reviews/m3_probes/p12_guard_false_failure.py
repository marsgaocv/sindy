"""Does the new non-finite-derivative guard (simulate._guard, a0d66c9) abort rollouts that SciPy
would have completed by rejecting the step? Cases: solution stays in the domain of the rhs, but
trial stages / Newton iterates of a large step leave it.  Compares against plain solve_ivp.
Usage: python p12_guard_false_failure.py"""
import sys, warnings
import numpy as np
from scipy.integrate import solve_ivp
sys.path.insert(0, "/home/mars/sindy/src")
from sindy.simulate import simulate
warnings.filterwarnings("ignore")
cases = {
    # x' = -k x written through log/exp (NaN for x<0); exact solution e^{-kt} > 0
    "k=50, -k*exp(log x)": (lambda t, x: -50.0 * np.exp(np.log(x)), [1.0], np.linspace(0, 2, 21)),
    # logistic-type with sqrt: x' = sqrt(x)(1-x); solution stays in (0,1]
    "sqrt(x)(1-x) from 1e-3": (lambda t, x: np.sqrt(x) * (1 - x), [1e-3], np.linspace(0, 10, 21)),
    # stiff-ish decay to 0 with sqrt: x' = -10 x + 0*sqrt(x)
    "-10x + 0*sqrt(x)": (lambda t, x: -10.0 * x + 0.0 * np.sqrt(x), [1.0], np.linspace(0, 5, 21)),
}
for name, (f, x0, t) in cases.items():
    for method in ("LSODA", "RK45", "DOP853", "Radau", "BDF"):
        for rt in (1e-3, 1e-12):
            try:
                ref = solve_ivp(f, (t[0], t[-1]), x0, t_eval=t, method=method, rtol=rt, atol=rt)
                ref_ok = ref.success and np.all(np.isfinite(ref.y))
            except ValueError:
                ref_ok = False          # Radau/BDF: lu_factor on a NaN Jacobian
            s = simulate(f, x0, t, method=method, rtol=rt, atol=rt).status
            flag = "  <-- guard aborts a rollout solve_ivp completes" if ref_ok and not s.ok else ""
            print(f"{name:24s} {method:6s} rtol={rt:g}: solve_ivp ok={ref_ok}  sindy ok={s.ok} "
                  f"n_valid={s.n_valid}/{t.size} {s.message[:60]!r}{flag}")
