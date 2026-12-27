"""Independent check for BUG-0075. Own check: (1) the documented kwarg path - construct TrappingSR3
with constraint_separation_index, with and without user constraints; (2) control: the same
construction without that kwarg succeeds (so the TypeError is caused by the kwarg alone);
(3) Python semantics: hasattr on a dict key is False."""
import numpy as np, pysindy as ps, warnings
warnings.simplefilter("ignore")
print("numpy", np.__version__, "pysindy", ps.__file__)
print("hasattr(dict(k=1), 'k') =", hasattr(dict(k=1), "k"))
def make(**kw):
    try:
        ps.TrappingSR3(_n_tgts=3, _include_bias=True, **kw); return "OK"
    except Exception as e:
        return f"{type(e).__name__}: {e}"
nf = 10 * 3
C = np.zeros((1, nf)); C[0, 0] = 1; d = np.zeros(1)
r_ctrl = make()
r_ctrl2 = make(constraint_lhs=C, constraint_rhs=d, inequality_constraints=True)
r_bug = make(constraint_separation_index=0)
r_bug2 = make(constraint_lhs=C, constraint_rhs=d, inequality_constraints=True, constraint_separation_index=1)
print("control (no kwargs):", r_ctrl); print("control (user ineq constraints, no sep index):", r_ctrl2)
print("with constraint_separation_index=0:", r_bug); print("with user ineq + sep index=1:", r_bug2)
ok = r_ctrl == "OK" and "multiple values" in r_bug and "multiple values" in r_bug2
print("VERDICT-CHECK:", "CONFIRMS" if ok else "PARTIAL")
