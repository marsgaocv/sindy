"""V-BUG-0010: zero library column + normalize_columns=True. Independent: scipy lstsq (rank-aware) handles it."""
import numpy as np, pysindy as ps, scipy.linalg as sl
print("pysindy", ps.__file__)
rng = np.random.default_rng(5); Th = rng.standard_normal((80, 3)); Th = np.c_[Th, np.zeros(80)]
xi = np.array([0.7, 0.0, -1.3, 0.0]); y = Th @ xi
ref = sl.lstsq(Th, y)[0]; print("scipy lstsq min-norm:", np.round(ref, 8))
res = {}
for name, mk in [("STLSQ", lambda n: ps.STLSQ(threshold=0.1, normalize_columns=n)), ("SR3", lambda n: ps.SR3(normalize_columns=n)), ("SSR", lambda n: ps.SSR(normalize_columns=n))]:
    for n in (False, True):
        try:
            c = mk(n).fit(Th, y).coef_.ravel(); res[(name, n)] = np.round(c, 4).tolist()
        except Exception as e:
            res[(name, n)] = type(e).__name__ + ": " + str(e)[:40]
        print(name, "normalize" if n else "raw", res[(name, n)])
crash = [k for k, v in res.items() if k[1] and isinstance(v, str)]
print("VERDICT-CHECK:", "CONFIRMS" if crash and not isinstance(res[("STLSQ", False)], str) else "REFUTES")
