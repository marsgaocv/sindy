"""V-BUG-0019 (main): scalar dt expanded with float np.arange. Independent: count arange lengths."""
import numpy as np, warnings, pysindy as ps
print("pysindy", ps.__file__)
dt = 0.1
bad_n = [n for n in range(2, 40) if len(np.arange(0, dt * n, dt)) != n]
print("n with len(arange) != n:", bad_n)
res = {}
for n in [3, 4, bad_n[1] if len(bad_n) > 1 else 6]:
    x = np.c_[np.exp(-np.arange(n) * dt)]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(x, t=dt); res[n] = "ok"
    except Exception as e:
        res[n] = type(e).__name__
print("fit results:", res)
fails_on_bad = all(res[n] != "ok" for n in res if n in bad_n)
works_on_good = all(res[n] == "ok" for n in res if n not in bad_n)
print("VERDICT-CHECK:", "CONFIRMS" if fails_on_bad and works_on_good and any(n in bad_n for n in res) else "REFUTES")
