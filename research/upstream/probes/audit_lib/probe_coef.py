import numpy as np
from pysindy.differentiation import FiniteDifference
ex2 = np.array([-1/560, 8/315, -1/5, 8/5, -205/72, 8/5, -1/5, 8/315, -1/560])
ex1 = np.array([1/280, -4/105, 1/5, -4/5, 0, 4/5, -1/5, 4/105, -1/280])
for dt in [1e-1, 1e-2, 1e-3, 1e-4, 1.7e-5]:
    c2 = FiniteDifference(order=8, d=2)._constant_coefficients(dt)*dt**2
    c1 = FiniteDifference(order=8, d=1)._constant_coefficients(dt)*dt
    print(f"dt={dt:.1e}: d=1 max coef err {np.max(np.abs(c1-ex1)):.1e} (sum c = {c1.sum():.1e}); d=2 max coef err {np.max(np.abs(c2-ex2)):.1e} (sum c = {c2.sum():.1e})")
