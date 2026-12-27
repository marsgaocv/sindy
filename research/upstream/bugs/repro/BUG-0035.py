"""GridSearchCV(SINDy).fit(x, t=dt) silently yields NaN scores and an arbitrary best_params_ (CA-5.6)."""
import warnings
import numpy as np
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from _common import header, call, fmt_exc, result

ps = header("BUG-0035", "GridSearchCV over SINDy with scalar t gives all-NaN scores")
t = np.arange(600) * 0.01
x = np.c_[np.sin(t), np.cos(t)]
print("independent expectation: each candidate model has a finite R^2 on held-out data "
      "(x0'=x1, x1'=-x0 is recovered at threshold 0.01)")
gs = GridSearchCV(ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2)),
                  {"optimizer__threshold": [0.01, 0.5]}, cv=TimeSeriesSplit(3))
_, exc, warns = call(gs.fit, x, t=0.01)
print("fit:", fmt_exc(exc), "| 'Scoring failed' warnings:", sum("Scoring failed" in w for w in warns))
if exc is None:
    s = gs.cv_results_["mean_test_score"]
    print("mean_test_score:", s, "best_params_:", gs.best_params_)
result(exc is None and np.all(np.isnan(gs.cv_results_["mean_test_score"])))
