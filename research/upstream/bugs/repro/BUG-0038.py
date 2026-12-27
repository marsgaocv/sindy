"""utils.mhd: 4th equation's dissipation term uses x[4] where the pattern implies x[3] (CA-5.18, HYPOTHESIS on intent)."""
import numpy as np
from _common import header, result

ps = header("BUG-0038", "mhd 4th equation damps x4 instead of x3 (hypothesis on intent)")
from pysindy.utils import mhd
x = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0])  # only x3 nonzero: nonlinear terms vanish
mu = 1.0
d = mhd(0, x, nu=0.0, mu=mu, sigma=0.0)
print("independent (pattern of the other dissipative terms -2nu x0, -5nu x1, -9nu x2, ..., -9mu x5):")
print(f"  expected d(x3)/dt = -2*mu*x3 = {-2*mu:.1f}; observed {d[3]:.1f}")
result(d[3] == 0.0, "the x3 equation has no damping of x3 (it multiplies x[4])")
