"""SSR removes one term from every target per step and picks one path index: equal sparsity forced (OP-B-4)."""
import numpy as np
from scipy.integrate import solve_ivp
from _common import header, result

ps = header("BUG-0067", "SSR forces the same number of terms in every equation")
def lorenz(t, u, s=10.0, r=28.0, b=8.0 / 3.0):
    x, y, z = u
    return [s * (y - x), x * (r - z) - y, x * y - b * z]
t = np.linspace(0, 10, 2001)
X = solve_ivp(lorenz, (0, 10), [-8, 8, 27], t_eval=t, rtol=1e-10, atol=1e-10).y.T
dX = np.array([lorenz(0, u) for u in X])  # exact derivatives from the RHS (no differentiation error)
x, y, z = X.T
Th = np.c_[np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z]  # hand-built degree-2 library
true_nnz = [2, 3, 2]  # independent: Lorenz has 2, 3, 2 terms
print("independent true terms per equation:", true_nnz)
ok_hist, finals = True, []
for kw in ({}, {"kappa": 1e-3}, {"criteria": "model_residual"}):
    opt = ps.SSR(**kw).fit(Th, dX)
    nnz = np.count_nonzero(opt.coef_, axis=1).tolist()
    hist_equal = all(len(set(np.count_nonzero(h, axis=1).tolist())) == 1 for h in opt.history_)
    print(f"SSR({kw}): coef_ nnz per equation {nnz}; every history entry has equal nnz across targets: {hist_equal}")
    ok_hist &= hist_equal
    finals.append(nnz)
result(ok_hist and all(f != true_nnz for f in finals), "true support [2,3,2] is unreachable")
