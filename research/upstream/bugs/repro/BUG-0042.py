"""DiscreteSINDy.simulate rejects a NumPy integer number of steps (CA-5.8)."""
import inspect
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0042", "DiscreteSINDy.simulate(t=np.int64) raises ValueError")
if not hasattr(ps, "DiscreteSINDy"):
    not_applicable("DiscreteSINDy absent")
x = 0.9 ** np.arange(30)  # independent: x_{k+1} = 0.9 x_k
fit_kw = {"t": 1} if "t" in inspect.signature(ps.DiscreteSINDy.fit).parameters else {}
m = ps.DiscreteSINDy(feature_library=ps.PolynomialLibrary(degree=1, include_bias=False)).fit(x[:, None], **fit_kw)
ok, e1, _ = call(m.simulate, np.array([1.0]), 10)
_, e2, _ = call(m.simulate, np.array([1.0]), np.int64(10))
print("int 10:", fmt_exc(e1), "| max err vs 0.9**k:", None if e1 else f"{np.max(np.abs(np.asarray(ok)[:,0] - 0.9**np.arange(10))):.1e}")
print("np.int64(10):", fmt_exc(e2))
result(e1 is None and e2 is not None)
