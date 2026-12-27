"""V-BUG-0022: set_params return value and validation. Contract: sklearn BaseEstimator.set_params returns self."""
import numpy as np, pysindy as ps
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
print("pysindy", ps.__file__)
r = ps.STLSQ().set_params(threshold=0.2)
ref = Ridge().set_params(alpha=2.0)
try:
    ps.STLSQ(max_iter=-1); ctor = "accepted"
except ValueError:
    ctor = "rejected"
try:
    ps.STLSQ().set_params(max_iter=-1); sp = "accepted"
except ValueError:
    sp = "rejected"
X = np.random.default_rng(0).standard_normal((60, 4)); y = X[:, 0] * 2
try:
    GridSearchCV(ps.STLSQ(), {"threshold": [0.1, 0.5]}, cv=3, error_score="raise").fit(X, y); gs = "ok"
except Exception as e:
    gs = type(e).__name__
print(f"set_params returns {type(r).__name__} (sklearn Ridge returns {type(ref).__name__}); ctor max_iter=-1 {ctor}; set_params max_iter=-1 {sp}; GridSearchCV: {gs}")
print("VERDICT-CHECK:", "CONFIRMS" if r is None and ctor == "rejected" and sp == "accepted" else "REFUTES")
