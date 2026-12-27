"""deeptime SINDyModel.print() fails: feature_names never set (CA-5.10)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0040", "pysindy.deeptime SINDyModel.print() raises AttributeError")
try:
    from pysindy.deeptime import SINDyEstimator
except ImportError as e:
    not_applicable(f"pysindy.deeptime not importable: {e}")
t = np.arange(300) * 0.01
x = np.c_[np.sin(t), np.cos(t)]
est, exc, _ = call(lambda: SINDyEstimator(feature_library=ps.PolynomialLibrary(degree=1)).fit(x, t=0.01))
if exc is not None:
    print("fit:", fmt_exc(exc)); result(False, "estimator fit failed; claim concerns print()")
mod = est.fetch_model()
print("independent: x0' = x1, x1' = -x0; SINDyModel.coefficients() =", np.round(mod.coefficients(), 3).tolist())
_, e_pr, _ = call(mod.print)
_, e_pd, _ = call(mod.predict, x[:2])
print("SINDyModel.print():", fmt_exc(e_pr), "| predict:", fmt_exc(e_pd))
result(e_pr is not None and e_pd is None)
