"""clone(TrappingSR3(...)) / clone(SBR(...)) silently drops hyperparameters passed via **kwargs (OP-B-9)."""
import importlib.util
import numpy as np
from sklearn.base import clone
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0070", "clone() drops **kwargs hyperparameters of TrappingSR3 / SBR")
if not hasattr(ps, "TrappingSR3"):
    not_applicable("TrappingSR3 not importable")
print("independent expectation (sklearn contract): clone(est).get_params() == est.get_params()")
lost = False
opt = ps.TrappingSR3(_n_tgts=3, _include_bias=True, reg_weight_lam=0.3, max_iter=7)
c, exc, _ = call(clone, opt)
if exc is None:
    for k in ("reg_weight_lam", "max_iter"):
        print(f"TrappingSR3 {k}: original {getattr(opt, k)!r}, clone {getattr(c, k)!r}")
        lost |= getattr(opt, k) != getattr(c, k)
else:
    print("clone(TrappingSR3):", fmt_exc(exc))
if hasattr(ps, "SBR") and importlib.util.find_spec("numpyro") is not None:
    s = ps.SBR(max_iter=3)
    cs, exc, _ = call(clone, s)
    print("SBR max_iter: original", s.max_iter, "clone", None if exc else cs.max_iter, fmt_exc(exc))
    lost |= exc is None and cs.max_iter != s.max_iter
else:
    print("SBR not available (numpyro/jax absent); TrappingSR3 part only")
result(lost)
