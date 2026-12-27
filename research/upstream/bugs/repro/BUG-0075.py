"""TrappingSR3 ignores a user constraint_separation_index (hasattr on a dict) and then raises TypeError (OP-B-14)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0075", "TrappingSR3(constraint_separation_index=...) raises TypeError")
if not hasattr(ps, "TrappingSR3"):
    not_applicable("TrappingSR3 not importable")
print("independent: hasattr({'constraint_separation_index': 0}, 'constraint_separation_index') =",
      hasattr({"constraint_separation_index": 0}, "constraint_separation_index"),
      "(dict keys are not attributes), so the documented kwarg is never read")
_, exc, _ = call(ps.TrappingSR3, _n_tgts=3, _include_bias=True, constraint_separation_index=0)
print("TrappingSR3(..., constraint_separation_index=0):", fmt_exc(exc))
result(isinstance(exc, TypeError))
