"""Independent check BUG-0037: utils.lorenz default beta vs 8/3, from the function itself."""
import inspect
from fractions import Fraction
import numpy as np
import pysindy as ps
from pysindy.utils import lorenz
print("pysindy", ps.__file__)
beta_default = inspect.signature(lorenz).parameters["beta"].default
x = [1.0, 2.0, 3.0]
z = lorenz(0.0, x)[2]
exact = Fraction(1 * 2) - Fraction(8, 3) * 3  # = -6 exactly
print("beta default", beta_default, "rel err vs 8/3", abs(beta_default - 8 / 3) / (8 / 3))
print("z' =", repr(z), "exact", float(exact))
# effect on a trajectory over a short horizon (chaotic amplification): compare to beta=8/3
from scipy.integrate import solve_ivp
t = np.linspace(0, 10, 1001)
a = solve_ivp(lorenz, (0, 10), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12).y
b = solve_ivp(lambda t, x: lorenz(t, x, beta=8 / 3), (0, 10), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12).y
d = np.abs(a - b).max(axis=0)
print("trajectory divergence at t=1,5,10:", d[100], d[500], d[1000])
ok = beta_default != 8 / 3 and abs(z - float(exact)) > 1e-6
print("VERDICT-CHECK:", "CONFIRMS" if ok else "REFUTES")
