"""main: WeakSINDy.fit replaces self.feature_library by its flattened form (CA-7.3.5)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0047", "WeakSINDy.fit mutates the feature_library hyperparameter")
if not hasattr(ps, "WeakSINDy"):
    not_applicable("WeakSINDy does not exist in this version")
t = np.arange(0, 5, 0.01)
x = np.c_[np.sin(t), np.cos(t)]
lib = ps.PolynomialLibrary(degree=2)
m = ps.WeakSINDy(feature_library=lib, n_subdomains=30)
before = m.get_params(deep=False)["feature_library"]
_, exc, _ = call(m.fit, x, t[:, None])
after = m.get_params(deep=False)["feature_library"]
print("fit:", fmt_exc(exc))
print(f"feature_library before fit: {type(before).__name__}; after fit: {type(after).__name__}; "
      f"same object: {after is lib}")
print("independent expectation (sklearn contract): fit does not modify constructor parameters")
result(after is not lib)
