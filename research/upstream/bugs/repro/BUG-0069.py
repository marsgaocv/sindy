"""SR3 transposes an array reg_weight_lam in __init__, so get_params/clone round-trips fail (OP-B-8, TH 5.4)."""
import numpy as np
from sklearn.base import clone
from _common import header, call, fmt_exc, result

ps = header("BUG-0069", "SR3 with array reg_weight_lam cannot be cloned")
lam = np.arange(30, dtype=float).reshape(3, 10) / 100  # (n_targets, n_features) weights
opt = ps.SR3(reg_weight_lam=lam, regularizer="weighted_l0")
stored = np.asarray(opt.get_params()["reg_weight_lam"])
print(f"independent expectation (sklearn contract): get_params() returns the argument unchanged, shape {lam.shape}")
print(f"stored reg_weight_lam shape: {stored.shape}; equal to argument: {stored.shape == lam.shape and np.array_equal(stored, lam)}")
_, e_clone, _ = call(clone, opt)
print("clone:", fmt_exc(e_clone))
rng = np.random.default_rng(0)
Th, Y = rng.standard_normal((50, 10)), rng.standard_normal((50, 3))
_, e_rt, _ = call(lambda: ps.SR3(**opt.get_params()).fit(Th, Y))
print("SR3(**get_params()).fit:", fmt_exc(e_rt))
result(e_clone is not None or e_rt is not None)
