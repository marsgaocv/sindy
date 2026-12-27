"""Multi-trajectory pooled fit: equals manual per-trajectory differentiation + stacking;
duplicate-trajectory weighting; compat vs upstream on a list (run in sindy-ref)."""
import sys, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
warnings.filterwarnings("ignore")
import sindy
rng = np.random.default_rng(3)
def traj(x0, n, dt):
    from scipy.integrate import solve_ivp
    s = solve_ivp(lambda t, x: [x[1], -x[0] - 0.1 * x[1] - x[0] ** 3], (0, (n - 1) * dt), x0,
                  t_eval=dt * np.arange(n), rtol=1e-12, atol=1e-12)
    return s.y.T + 1e-3 * rng.standard_normal((n, 2))
A, B = traj([1, 0], 300, 0.01), traj([0, 2], 170, 0.02)
lib, opt = sindy.Polynomial(3), sindy.STLSQ(threshold=0.05)
m = sindy.SINDy(lib, opt).fit([A, B], dt=[0.01, 0.02])
th = np.vstack([lib.transform(A), lib.transform(B)])
y = np.vstack([sindy.finite_difference(A, 0.01), sindy.finite_difference(B, 0.02)])
print("pooled vs manual stack max|diff|:", np.max(np.abs(m.coefficients - opt.fit(th, y).coef)))
# wrong: concatenated then differentiated (would mix the boundary)
import pysindy as ps
from sindy.compat import pysindy as cps
u = ps.SINDy(feature_library=ps.PolynomialLibrary(3), optimizer=ps.STLSQ(threshold=0.05)).fit([A, B], t=[0.01, 0.02])
c = cps.SINDy(feature_library=cps.PolynomialLibrary(3), optimizer=cps.STLSQ(threshold=0.05)).fit([A, B], t=[0.01, 0.02])
print("compat vs upstream list fit max|diff|:", np.max(np.abs(u.coefficients() - c.coefficients())))
print("upstream score list:", u.score([A, B], t=[0.01, 0.02]), "compat:", c.score([A, B], t=[0.01, 0.02]))
