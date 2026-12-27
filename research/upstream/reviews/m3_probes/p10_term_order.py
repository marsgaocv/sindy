"""Term order / names parity with PySINDy 2.1.0 for polynomial variants, Fourier, Custom, concat (sindy-ref)."""
import sys, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
warnings.filterwarnings("ignore")
import pysindy as ps
from sindy.compat import pysindy as cps
X = np.random.default_rng(0).standard_normal((20, 3))
cases = []
for deg in (0, 1, 2, 3):
    for io in (False, True):
        for ii in (True, False):
            for b in (True, False):
                if (io and not ii) or (deg == 0 and not b):
                    continue
                cases.append((f"poly deg={deg} io={io} ii={ii} bias={b}",
                              lambda m, deg=deg, io=io, ii=ii, b=b: m.PolynomialLibrary(degree=deg, interaction_only=io, include_interaction=ii, include_bias=b)))
cases += [("fourier n=2 sin only", lambda m: m.FourierLibrary(n_frequencies=2, include_cos=False)),
          ("fourier n=2", lambda m: m.FourierLibrary(n_frequencies=2)),
          ("custom", lambda m: m.CustomLibrary([lambda x: np.exp(x), lambda x, y: x * y],
                                               [lambda x: f"exp({x})", lambda x, y: f"{x}*{y}"])),
          ("poly2 + fourier", lambda m: m.PolynomialLibrary(2) + m.FourierLibrary())]
bad = 0
for name, mk in cases:
    try:
        u = mk(ps).fit(X); c = mk(cps).fit(X)
        nu, nc = u.get_feature_names(), c.get_feature_names()
        tu, tc = np.asarray(u.transform(X)), np.asarray(c.transform(X))
        ok = nu == nc and tu.shape == tc.shape and np.allclose(tu, tc, rtol=1e-13, atol=0)
    except Exception as e:
        ok, nu, nc = False, repr(e)[:80], ""
    bad += not ok
    if not ok:
        print("MISMATCH", name, nu, nc)
print(f"{len(cases) - bad}/{len(cases)} library configurations identical (names and columns)")
