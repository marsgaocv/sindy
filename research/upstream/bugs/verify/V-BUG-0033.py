"""V-BUG-0033: optimizer.fit(X, y) with y a Python list.
Independent check: sklearn LinearRegression (contract reference: y is array-like) and
np.linalg.lstsq on np.asarray(y) give the expected coefficients."""
import numpy as np, pysindy as ps
from sklearn.linear_model import LinearRegression
print("pysindy", ps.__version__, ps.__file__)
X = np.array([[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
beta = np.array([1.0, 0.0, -2.0]); y = (X @ beta).tolist()
ref = np.linalg.lstsq(X, np.asarray(y), rcond=None)[0]
LinearRegression(fit_intercept=False).fit(X, y)  # sklearn accepts list y
out = {}
for name, opt in [("STLSQ", ps.STLSQ(threshold=0.1)), ("SR3", ps.SR3(reg_weight_lam=0.0)), ("list-of-lists y", ps.STLSQ(threshold=0.1))]:
    yy = [[v] for v in y] if name == "list-of-lists y" else y
    try:
        c = opt.fit(X, yy).coef_.ravel(); out[name] = np.allclose(c, ref, atol=1e-6); print(name, "OK", c)
    except Exception as e:
        out[name] = False; print(name, "raises", type(e).__name__, e)
print("lstsq ref", ref)
print("VERDICT-CHECK:", "CONFIRMS" if not any(out.values()) else ("REFUTES" if all(out.values()) else "PARTIAL"))
