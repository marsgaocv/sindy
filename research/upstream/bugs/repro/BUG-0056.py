"""WeakPDELibrary crashes with user multiindices, with set_params, and with sklearn clone (LD-C5)."""
import numpy as np
from sklearn.base import clone
from _common import header, call, fmt_exc, result

ps = header("BUG-0056", "WeakPDELibrary: multiindices / set_params / clone crash")
grid = np.linspace(0, 1, 50)
print("independent expectation: valid arguments (multiindices=[[1]] is the first derivative) must "
      "construct; sklearn clone/set_params must succeed on a constructed estimator")
_, e1, _ = call(ps.WeakPDELibrary, spatiotemporal_grid=grid, K=5, multiindices=[[1]])
print("WeakPDELibrary(..., multiindices=[[1]]):", fmt_exc(e1))
w = ps.WeakPDELibrary(spatiotemporal_grid=grid, K=5)
_, e2, _ = call(w.set_params, K=7)
print("set_params(K=7):", fmt_exc(e2))
_, e3, _ = call(clone, ps.WeakPDELibrary(spatiotemporal_grid=grid, K=5))
print("clone:", fmt_exc(e3))
result(any(e is not None for e in (e1, e2, e3)))
