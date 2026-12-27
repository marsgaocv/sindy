"""SINDyPI prints 'Model i' to stdout for every model and writes model_subset during fit (OP-B-22)."""
import contextlib
import io
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0079", "SINDyPI prints unconditionally and mutates model_subset")
if not hasattr(ps, "SINDyPI"):
    not_applicable("SINDyPI not importable")
rng = np.random.default_rng(0)
Th = rng.standard_normal((100, 5))
opt = ps.SINDyPI(reg_weight_lam=0.1)
before = opt.get_params()["model_subset"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    _, exc, _ = call(opt.fit, Th, Th)
lines = [l for l in buf.getvalue().splitlines() if l.strip()]
after = opt.get_params()["model_subset"]
print("fit:", fmt_exc(exc), "| verbose =", opt.verbose)
print(f"stdout lines during fit with verbose=False: {len(lines)} (e.g. {lines[:2]})")
print(f"model_subset hyperparameter before fit: {before!r}; after fit: {after!r}")
print("independent expectation: verbose=False prints nothing; fit leaves __init__ parameters unchanged")
result(exc is None and (len(lines) > 0 or before != after))
