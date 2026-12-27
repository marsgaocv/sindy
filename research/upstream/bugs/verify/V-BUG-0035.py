"""V-BUG-0035: GridSearchCV over SINDy with t passed as a fit parameter.
Independent check: hand-rolled K-fold (contiguous blocks, as KFold without shuffle) with
held-out R^2 of the derivative computed in NumPy (central differences + lstsq on the
thresholded support), giving finite scores and a clear preference for the small threshold."""
import warnings, numpy as np, pysindy as ps
from scipy.integrate import solve_ivp
from sklearn.model_selection import GridSearchCV, KFold
print("pysindy", ps.__version__, ps.__file__)
dt = 0.01; t = np.arange(0, 10, dt)
x = solve_ivp(lambda _, z: [z[1], -z[0]], (0, 10), [1.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-10).y.T
grid = {"optimizer__threshold": [0.5, 2.0]}   # 2.0 kills the true terms (|coef|=1)
with warnings.catch_warnings(record=True) as W:
    warnings.simplefilter("always")
    gs = GridSearchCV(ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2)), grid, cv=KFold(3)).fit(x, t=dt)
print("mean_test_score", gs.mean_test_score if hasattr(gs, "mean_test_score") else gs.cv_results_["mean_test_score"], "best", gs.best_params_)
print("n scoring warnings:", sum("Scoring failed" in str(w.message) for w in W))
# hand-rolled CV
def r2(a, b): return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean(0)) ** 2)
def theta(z): return np.c_[np.ones(len(z)), z, z[:, :1] ** 2, z[:, :1] * z[:, 1:], z[:, 1:] ** 2]
def deriv(z): d = np.gradient(z, dt, axis=0, edge_order=2); return d
Dfull = deriv(x)  # differentiate once on the whole trajectory (folds may be non-contiguous)
mine = {}
for thr in grid["optimizer__threshold"]:
    sc = []
    for tr, te in KFold(3).split(x):
        Th, D = theta(x[tr]), Dfull[tr]
        C = np.linalg.lstsq(Th, D, rcond=None)[0]
        for _ in range(10):
            small = np.abs(C) < thr; C[small] = 0
            for j in range(2):
                s = ~small[:, j]
                C[:, j] = 0
                if s.any(): C[s, j] = np.linalg.lstsq(Th[:, s], D[:, j], rcond=None)[0]
        sc.append(r2(Dfull[te], theta(x[te]) @ C))
    mine[thr] = np.mean(sc)
print("hand-rolled CV R^2:", mine)
nan_scores = np.all(np.isnan(gs.cv_results_["mean_test_score"]))
print("VERDICT-CHECK:", "CONFIRMS" if nan_scores and np.isfinite(list(mine.values())).all() and mine[0.5] > mine[2.0] else "PARTIAL")
