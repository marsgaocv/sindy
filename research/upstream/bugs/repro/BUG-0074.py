"""TrappingSR3 construction calls np.random.seed(1), resetting the user's global RNG (OP-B-14)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0074", "TrappingSR3() reseeds the global NumPy RNG")
if not hasattr(ps, "TrappingSR3"):
    not_applicable("TrappingSR3 not importable")
# Independent: the stream a user expects after seeding with 123 and drawing once.
ref = np.random.RandomState(123).rand(2)
np.random.seed(123)
a = np.random.rand()
_, exc, _ = call(ps.TrappingSR3, _n_tgts=3, _include_bias=True)
b = np.random.rand()
after_seed1 = np.random.RandomState(1).rand(4)[3]  # seed(1), 3 draws for m0, then the user's draw
print(f"construction: {fmt_exc(exc)}")
print(f"user's 2nd draw: observed {b:.6f}; expected (seed 123 stream) {ref[1]:.6f}; "
      f"value after seed(1)+3 draws {after_seed1:.6f}")
m0 = ps.TrappingSR3(_n_tgts=3, _include_bias=True).m0
print(f"default m0 = {np.round(m0, 4)} (docstring: 'randomly in [-1, 1]'; code draws in [-2, 0))")
result(exc is None and not np.isclose(b, ref[1]))
