"""main: WeakSINDy.fit validates u but never uses it, and mislabels features (CA-7.3.3)."""
import numpy as np
from scipy.integrate import solve_ivp
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0045", "WeakSINDy ignores control input u and labels a state as u0")
if not hasattr(ps, "WeakSINDy"):
    not_applicable("WeakSINDy does not exist in this version")
t = np.arange(0, 10, 0.01)
u = np.sin(2 * t)[:, None]
# Independent system: x0' = -x0 + u, x1' = x0 - x1 (simulated with SciPy, u interpolated exactly)
sol = solve_ivp(lambda s, z: [-z[0] + np.sin(2 * s), z[0] - z[1]], (t[0], t[-1]), [1.0, 0.0],
                t_eval=t, rtol=1e-10, atol=1e-10)
x = sol.y.T
m = ps.WeakSINDy(feature_library=ps.PolynomialLibrary(degree=1), n_subdomains=50)
_, exc, _ = call(m.fit, x, t[:, None], u=u)
if exc is not None:
    print("fit:", fmt_exc(exc)); result(True, "fit with u fails")
names = m.get_feature_names()
print(f"n_features_in_={m.n_features_in_}, n_control_features_={m.n_control_features_}, names={names}")
print("coefficients:", np.round(m.coefficients(), 3).tolist())
print("independent: true model needs a u0 column with coefficient +1 in the x0 equation; "
      "a library on [x0, x1, u0] at degree 1 has 4 columns")
result(m.coefficients().shape[1] != 4 or "u0" not in names or len(names) != m.coefficients().shape[1])
