"""MIOSR ignores the Gurobi status: a time-limited solve returns all-zero coefficients silently (OP-B-15)."""
import importlib.util
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable
from _lorenz import data, TRUE

ps = header("BUG-0076", "MIOSR returns zeros silently on solver timeout")
if not hasattr(ps, "MIOSR") or importlib.util.find_spec("gurobipy") is None:
    not_applicable("MIOSR / gurobipy not available")
Th, dX = data(noise=1.0)
# Independent: least squares on the true Lorenz support (7 terms) gives the reference model.
ref = np.zeros((3, 10))
for k in range(3):
    s = TRUE[k] != 0
    ref[k, s] = np.linalg.lstsq(Th[:, s], dX[:, k], rcond=None)[0]
print("independent LS on true support, max |coef| =", f"{np.abs(ref).max():.3f}", "nnz =", np.count_nonzero(ref))
opt = ps.MIOSR(target_sparsity=7, regression_timeout=1e-4)  # forces Gurobi TIME_LIMIT
o, exc, warns = call(opt.fit, Th, dX)
status = getattr(getattr(opt, "model", None), "Status", None)
print(f"MIOSR(regression_timeout=1e-4): {fmt_exc(exc)}; gurobi Status={status} (9 = TIME_LIMIT); "
      f"warnings: {[w[:60] for w in warns if 'license' not in w.lower()] or 'none'}")
silent_zero = False
if exc is None:
    print("coef_ nnz:", np.count_nonzero(o.coef_), "| max |coef_|:", np.abs(o.coef_).max())
    silent_zero = np.count_nonzero(o.coef_) == 0 and not any("time" in w.lower() or "status" in w.lower() for w in warns)
C = np.zeros((1, 30)); C[0, 1] = 1.0
_, e2, _ = call(ps.MIOSR(target_sparsity=None, group_sparsity=(2, 3, 2), constraint_lhs=C,
                         constraint_rhs=np.array([-10.0])).fit, Th, dX)
print("target_sparsity=None with constraints:", fmt_exc(e2))
result(silent_zero or isinstance(e2, TypeError),
       f"silent all-zero model on timeout: {silent_zero}; TypeError with constraints: {isinstance(e2, TypeError)}")
