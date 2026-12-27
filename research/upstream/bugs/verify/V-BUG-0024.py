"""V-BUG-0024: feature_names length not validated at fit."""
import numpy as np, pysindy as ps
print("pysindy", ps.__file__)
t = np.linspace(0, 1, 100); x = np.c_[t, t**2, np.sin(t)]
try:
    m = ps.SINDy().fit(x, t=t, feature_names=["a", "b"]); fit = "accepted"
except Exception as e:
    fit = type(e).__name__; m = None
later = None
if m is not None:
    try:
        m.equations(); later = "ok"
    except Exception as e:
        later = type(e).__name__
print("fit:", fit, "| equations():", later)
print("VERDICT-CHECK:", "CONFIRMS" if fit == "accepted" and later != "ok" else "REFUTES")
m4 = ps.SINDy().fit(x, t=t, feature_names=["a", "b", "c", "d"])
print("too-long list (4 names, 3 columns) accepted silently; feature names:", m4.get_feature_names()[:4])
