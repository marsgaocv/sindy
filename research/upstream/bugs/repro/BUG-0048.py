"""main: ParallelImplicitSINDy.fit with u on a single trajectory raises (CA-7.3.6)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0048", "ParallelImplicitSINDy rejects u for a single trajectory")
if not hasattr(ps, "ParallelImplicitSINDy"):
    not_applicable("ParallelImplicitSINDy does not exist in this version")
t = np.arange(400) * 0.01
x = np.c_[np.sin(t), np.cos(t)]
u = np.sin(3 * t)[:, None]
ok, e0, _ = call(ps.ParallelImplicitSINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit, x, t=0.01)
_, e1, _ = call(ps.ParallelImplicitSINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit, x, t=0.01, u=u)
print("independent expectation: u with u.shape[0] == x.shape[0] is valid control input, as in SINDy.fit")
print("without u:", fmt_exc(e0), "| with u:", fmt_exc(e1))
result(e0 is None and e1 is not None)
