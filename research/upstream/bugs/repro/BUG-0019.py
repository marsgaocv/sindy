"""main: scalar dt is expanded with float np.arange, giving n+1 points for some n (CA-7.3.2)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0019", "fit success depends on trajectory length (float arange grid, main)")
dt = 0.1
# Independent: count lengths n for which np.arange(0, dt*n, dt) does not have n elements.
bad_n = [n for n in range(2, 60) if len(np.arange(0, dt * n, dt)) != n]
print("independent: n in [2,60) with len(np.arange(0, 0.1*n, 0.1)) != n:", bad_n[:8])
n = bad_n[0]
tt = np.arange(n) * dt
x = np.c_[np.sin(tt), np.cos(tt)]
fails = []
for nn in (n, n + 1):
    tt = np.arange(nn) * dt
    xx = np.c_[np.sin(tt), np.cos(tt)]
    _, exc, _ = call(ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit, xx, t=dt)
    print(f"n={nn}: {fmt_exc(exc)}")
    fails.append(exc is not None)
result(fails[0] and not fails[1], "fit fails only for the arange-unsafe length")
