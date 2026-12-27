"""V-BUG-0021: STLSQ non-convergence message lacks f-string."""
import numpy as np, warnings, pysindy as ps
print("pysindy", ps.__file__)
rng = np.random.default_rng(3); X = rng.standard_normal((50, 8)); y = X @ rng.standard_normal((8, 1)) + rng.standard_normal((50, 1))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); ps.STLSQ(threshold=0.5, max_iter=1).fit(X, y)
msgs = [str(x.message) for x in w if "converge" in str(x.message)]
print(msgs)
print("VERDICT-CHECK:", "CONFIRMS" if msgs and "{self.max_iter}" in msgs[0] else "REFUTES")
