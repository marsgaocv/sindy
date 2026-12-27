"""Re-review: a programming error in a user rhs (shape mismatch -> ValueError) is converted into a
rollout status by the adaptive path (simulate._adaptive catches ValueError around step()),
but raised by rk4. Output saved in p15_swallowed_valueerror.out."""
import sys, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
warnings.filterwarnings("ignore")
import sindy
def bad(t, x):
    if t > 0.3:
        return np.ones(3) @ np.ones((2, 2))
    return -x
for m in ("LSODA", "RK45", "rk4"):
    try:
        f = sindy.simulate(bad, [1.0, 1.0], np.linspace(0, 1, 11), method=m)
        print(m, "status:", f.status.ok, f.status.message[:110])
    except Exception as e:
        print(m, "raised", type(e).__name__)
