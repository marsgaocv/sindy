"""Independent check BUG-0048 (main only): ParallelImplicitSINDy.fit with u on one trajectory."""
import numpy as np
import pysindy as ps
print("pysindy", ps.__file__)
if not hasattr(ps, "ParallelImplicitSINDy"):
    print("ParallelImplicitSINDy absent"); print("VERDICT-CHECK: NOT_APPLICABLE"); raise SystemExit
t = np.linspace(0, 5, 501); dt = t[1] - t[0]
x = np.c_[np.sin(t), np.cos(t)]; u = np.sin(3 * t)[:, None]
def mk():
    return ps.ParallelImplicitSINDy(feature_library=ps.PolynomialLibrary(degree=1)) \
        if "feature_library" in ps.ParallelImplicitSINDy.__init__.__code__.co_varnames else ps.ParallelImplicitSINDy()
res = {}
for name, kw in [("no u", {}), ("u array", {"u": u}), ("u list-wrapped", None)]:
    try:
        if kw is None:
            mk().fit([x], t=[t], u=[u])
        else:
            mk().fit(x, t=dt, **kw)
        res[name] = "ok"
    except Exception as e:
        res[name] = f"{type(e).__name__}: {e}"
print(res)
bug = res["no u"] == "ok" and res["u array"] != "ok"
print("VERDICT-CHECK:", "CONFIRMS" if bug else "REFUTES")
