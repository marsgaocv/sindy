"""Independent check BUG-0040: deeptime SINDyModel.print()."""
import numpy as np
import pysindy as ps
from pysindy.deeptime import SINDyEstimator
print("pysindy", ps.__file__)
t = np.linspace(0, 10, 2001); x = np.c_[np.sin(t), np.cos(t)]  # x0'=x1, x1'=-x0
est = SINDyEstimator(feature_library=ps.PolynomialLibrary(degree=1)).fit(x, t=t)
m = est.fetch_model()
print("coef", np.round(m.coefficients(), 4).tolist())
try:
    m.print(); fails = False
except AttributeError as e:
    fails = True; print("print AttributeError:", e)
print("hasattr feature_names:", hasattr(m, "feature_names"))
print("VERDICT-CHECK:", "CONFIRMS" if fails else "REFUTES")
