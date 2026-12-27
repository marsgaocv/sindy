"""Non-convergence reporting: does native fit / compat fit warn like PySINDy's ConvergenceWarning?
(run in sindy-ref)"""
# Note: SR3 max_iter < 10 hits upstream BUG-0004 ZeroDivisionError, so max_iter=10 with tol=1e-14 is used.
import sys, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
import pysindy as ps
import sindy
from sindy.compat import pysindy as cps
t = np.arange(0, 10, 0.01)
X = np.column_stack([np.cos(t), -np.sin(t)]) + 0.05 * np.random.default_rng(0).standard_normal((t.size, 2))
for label, mk in (("upstream SR3(max_iter=10, tol=1e-14)", lambda: ps.SINDy(optimizer=ps.SR3(max_iter=10, tol=1e-14)).fit(X, t=0.01)),
                  ("compat   SR3(max_iter=10, tol=1e-14)", lambda: cps.SINDy(optimizer=cps.SR3(max_iter=10, tol=1e-14)).fit(X, t=0.01)),
                  ("upstream STLSQ(max_iter=1)", lambda: ps.SINDy(optimizer=ps.STLSQ(threshold=0.3, max_iter=1)).fit(X, t=0.01)),
                  ("compat   STLSQ(max_iter=1)", lambda: cps.SINDy(optimizer=cps.STLSQ(threshold=0.3, max_iter=1)).fit(X, t=0.01)),
                  ("native   SR3(max_iter=10, tol=1e-14)", lambda: sindy.SINDy(optimizer=sindy.SR3(max_iter=10, tol=1e-14)).fit(X, dt=0.01))):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = mk()
    msgs = sorted({f"{x.category.__name__}: {str(x.message)[:60]}" for x in w if "Axes" not in x.category.__name__})
    st = getattr(getattr(m, "status", None), "solver", None) or getattr(getattr(m, "optimizer", None), "status_", None)
    print(f"{label}: warnings={msgs} state={getattr(st, 'state', '-')}")
