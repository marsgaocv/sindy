"""EnsembleOptimizer(library_ensemble=True, n_candidates_to_drop=n_features) crashes (OP-B-13)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0050", "n_candidates_to_drop == n_features passes validation then crashes")
rng = np.random.default_rng(0)
Th = rng.standard_normal((100, 4))
Y = (Th @ np.array([1.0, 0, 2.0, 0]))[:, None]
np.random.seed(0)
opt = ps.EnsembleOptimizer(ps.STLSQ(), library_ensemble=True, n_candidates_to_drop=4, n_models=3)
_, exc, _ = call(opt.fit, Th, Y)
print("independent: dropping all 4 of 4 candidates leaves an empty library; the guard "
      "should reject n_candidates_to_drop >= n_features with a clear error")
print("fit:", fmt_exc(exc))
result(exc is not None and "n_candidates_to_drop" not in str(exc))
