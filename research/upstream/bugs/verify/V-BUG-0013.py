"""V-BUG-0013: drop_nan_samples semantics vs docstring. Independent: numpy row mask."""
import numpy as np, warnings, pysindy as ps
from pysindy.utils import AxesArray, drop_nan_samples
print("pysindy", ps.__file__)
x = np.array([[1.0, np.nan], [np.nan, np.nan], [3.0, 4.0]])
y = np.array([[1.0], [2.0], [3.0]])
X = AxesArray(x, {"ax_sample": 0, "ax_coord": 1}); Y = AxesArray(y, {"ax_sample": 0, "ax_coord": 1})
xo, yo = drop_nan_samples(X, Y)[:2]
doc_mask = ~(np.isnan(x).any(1) | np.isnan(y).any(1))   # "drops samples where either has a nan value"
print("kept rows:", np.asarray(xo).tolist(), "doc-expected:", x[doc_mask].tolist())
contradicts = np.asarray(xo).shape[0] != doc_mask.sum()
# consequence: does SINDy.fit crash with a partially NaN x_dot?
t = np.linspace(0, 1, 50); xs = np.c_[np.sin(t), np.cos(t)]; xd = np.c_[np.cos(t), -np.sin(t)]; xd[5, 0] = np.nan
try:
    ps.SINDy().fit(xs, t=t, x_dot=xd); crash = "no error"
except Exception as e:
    crash = f"{type(e).__name__}: {e}"[:100]
print("fit with one NaN in x_dot:", crash)
print("VERDICT-CHECK:", "CONFIRMS" if contradicts else "REFUTES")
