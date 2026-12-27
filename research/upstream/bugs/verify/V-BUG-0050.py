"""Independent check BUG-0050: n_candidates_to_drop == n_features."""
import numpy as np
import pysindy as ps
print("pysindy", ps.__file__)
rng = np.random.default_rng(0); X = rng.standard_normal((50, 4)); y = X[:, :1]
out = {}
for k in (3, 4, 5):
    try:
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                ps.EnsembleOptimizer(ps.STLSQ(), library_ensemble=True, n_candidates_to_drop=k, n_models=3).fit(X, y)
        out[k] = "ok" + (f" (warned: {w[0].message})" if w else "")
    except Exception as e:
        out[k] = f"{type(e).__name__}: {str(e)[:90]}"
for k, v in out.items(): print("drop", k, "->", v)
bug = out[3].startswith("ok") and not out[4].startswith("ok") and out[5].startswith("ok")
print("VERDICT-CHECK:", "CONFIRMS" if bug else "PARTIAL")
