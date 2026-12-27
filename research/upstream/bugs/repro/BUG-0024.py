"""SINDy.fit does not validate the length of feature_names; equations()/print() crash later (CA-5.11)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0024", "feature_names length not validated at fit")
t = np.arange(200) * 0.01
x = np.c_[np.sin(t), np.cos(t), np.sin(2 * t)]  # 3 state variables
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1))
_, e_fit, _ = call(m.fit, x, t=0.01, feature_names=["a", "b"])
print("independent: 3 state columns but 2 names -> fit should reject the input")
print("fit:", fmt_exc(e_fit))
_, e_eq, _ = call(m.equations)
_, e_pr, _ = call(m.print)
print("equations():", fmt_exc(e_eq), "| print():", fmt_exc(e_pr))
result(e_fit is None and (e_eq is not None or e_pr is not None))
