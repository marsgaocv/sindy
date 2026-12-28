"""Tutorial 09: the PySINDy-compatible layer, `sindy.compat.pysindy`.

Run: PYTHONPATH=src python docs/tutorials/09_compat.py

A classic PySINDy 2.x snippet runs unchanged after swapping the import:

    import pysindy as ps                       ->   from sindy.compat import pysindy as ps

The layer maps PySINDy's constructors and calls (fit / predict / simulate / score /
coefficients / equations / print / get_feature_names) onto the native package. Neither
PySINDy nor scikit-learn is needed (with scikit-learn installed, the classes additionally
derive from its BaseEstimator). Documented differences from PySINDy 2.1.0 are listed in the
module docstring of sindy/compat/pysindy.py; e.g. `simulate` never truncates silently.
"""
import sys

import numpy as np
from scipy.integrate import solve_ivp

from sindy.compat import pysindy as ps


def lorenz(t, s, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    x, y, z = s
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


dt = 0.002
t_train = np.arange(0, 10, dt)
x_train = solve_ivp(lorenz, (t_train[0], t_train[-1]), [-8, 8, 27], t_eval=t_train,
                    rtol=1e-12, method="LSODA", atol=1e-12).y.T

# ---- the classic PySINDy example, unchanged below the import ------------------------------
model = ps.SINDy(
    feature_library=ps.PolynomialLibrary(degree=2),
    optimizer=ps.STLSQ(threshold=0.1),
    differentiation_method=ps.FiniteDifference(order=2),
)
model.fit(x_train, t=dt, feature_names=["x", "y", "z"])
model.print()

t_test = np.arange(0, 0.5, dt)
x_test = solve_ivp(lorenz, (t_test[0], t_test[-1]), [8, 7, 15], t_eval=t_test,
                   rtol=1e-12, method="LSODA", atol=1e-12).y.T
score = model.score(x_test, t=dt)
x_sim = model.simulate(x_test[0], t_test)
print("R^2 on the test trajectory:", round(score, 6))
print("coefficients() shape (PySINDy convention: n_targets x n_features):",
      model.coefficients().shape)
print("feature names:", model.get_feature_names())
# --------------------------------------------------------------------------------------------

sim_err = np.abs(x_sim - x_test).max() / np.abs(x_test).max()
print("scikit-learn imported:", "sklearn" in sys.modules, "| pysindy imported:",
      "pysindy" in sys.modules)
print(f"simulate vs. truth over 0.5 time units: max relative error {sim_err:.1e}")

# Checks.
assert "pysindy" not in sys.modules                 # the real PySINDy is never imported
coef = model.coefficients()
assert coef.shape == (3, 10)                        # (n_targets, n_features), as upstream
assert np.count_nonzero(coef) == 7
names = model.get_feature_names()
assert abs(coef[0, names.index("x")] + 10) < 1e-2
assert abs(coef[1, names.index("x z")] + 1) < 1e-2 and abs(coef[2, names.index("x y")] - 1) < 1e-2
assert x_sim.shape == x_test.shape                  # PySINDy's simulate includes x0
assert score > 0.9999 and sim_err < 1e-2
print("09_compat: all checks passed")
