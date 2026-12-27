"""1-D input triggers a spurious AxesWarning from an invalid intermediate axis map (CA 3.1, DAT-01)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0082", "1-D x produces a spurious AxesWarning")
t = np.arange(200) * 0.01
x = np.exp(-t)  # 1-D state; independent: x' = -x
m, exc, w_fit = call(ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit, x, t=0.01)
if exc is not None:
    result(False, f"1-D x is rejected explicitly: {fmt_exc(exc)}")
_, _, w_pred = call(m.predict, x[:5])
coef = m.coefficients().ravel()
print(f"fit coefficients {np.round(coef, 4).tolist()} (independent truth [0, -1]); "
      f"AxesWarnings: fit {sum('AxesWarning' in w for w in w_fit)}, predict {sum('AxesWarning' in w for w in w_pred)}")
print("example:", next((w[:150] for w in w_fit + w_pred if "AxesWarning" in w), "none"))
result(abs(coef[1] + 1) < 1e-3 and any("AxesWarning" in w for w in w_fit + w_pred),
       "the result is correct, so the warning is noise")
