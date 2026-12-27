"""An explicit FiniteDifference() defaults to axis=0, unlike SINDy's implicit axis=-2 (REF-0001)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0005", "FiniteDifference() default axis=0 differentiates PDE data along space")
# u(x,t) = (1 + x^2) exp(-t) on (n_x, n_t, 1): exact dynamics u_t = -u (independent, analytic).
xs = np.linspace(0, 1, 20)
t = np.linspace(0, 1, 200)
u = ((1 + xs[:, None] ** 2) * np.exp(-t)[None, :])[..., None]
dt = t[1] - t[0]
lib = ps.PolynomialLibrary(degree=1, include_bias=False)
m_def = ps.SINDy(feature_library=lib, optimizer=ps.STLSQ(threshold=0.01)).fit(u, t=dt)
m_exp, exc, _ = call(ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1, include_bias=False),
                              optimizer=ps.STLSQ(threshold=0.01),
                              differentiation_method=ps.FiniteDifference(order=2)).fit, u, t=dt)
c_def = m_def.coefficients()[0, 0]
c_exp = m_exp.coefficients()[0, 0] if exc is None else np.nan
if exc is not None:
    print("explicit FiniteDifference(order=2):", fmt_exc(exc))
print("independent: u_t = -u, coefficient -1")
print(f"implicit default differentiator: {c_def:.4f}; explicit FiniteDifference(order=2): {c_exp:.4f}")
print("FiniteDifference().axis =", ps.FiniteDifference().axis)
print("criterion: the explicit default-axis differentiator does not give the analytic -1 (wrong model or crash)")
result(abs(c_def + 1) < 1e-2 and not abs(c_exp + 1) < 0.1)
