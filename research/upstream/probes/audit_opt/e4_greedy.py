import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from pysindy.optimizers import FROLS, SSR
rng = np.random.default_rng(1)
# FROLS: can the full model (all p features) ever be returned?
n, p = 200, 3
X = rng.standard_normal((n, p)); y = X @ np.array([1.0, 2.0, 3.0])
o = FROLS(max_iter=10, unbias=True).fit(X, y)
print("FROLS 3 features, y = 1x0+2x1+3x2 (exact): coef_ =", np.round(o.coef_, 4), " history nnz:", [int(np.count_nonzero(h)) for h in o.history_])
o = FROLS(max_iter=10, kappa=1e-12).fit(X, y)
print("  with kappa tiny: coef_ =", np.round(o.coef_, 4))
print("  ERR_global[:,0] =", np.round(o.ERR_global[:,0], 4), " loss_ =", np.round(o.loss_[:,0], 6))
# multi-target: cumsum over axis=1 mixes targets
Y = np.column_stack([X @ [1, 0, 0.0], X @ [1, 2, 3.0]])
o = FROLS(max_iter=10).fit(X, Y)
print("FROLS 2 targets ERR_global:\n", np.round(o.ERR_global, 4), "\n loss_ (cumsum axis=1 => across targets):\n", np.round(o.loss_, 4))
print(" coef_:", np.round(o.coef_, 4))
# Lorenz FROLS
Th, Yl, names = lorenz_data(noise=0.01)
o = FROLS().fit(Th, Yl)
print("FROLS Lorenz default: nnz per eq", np.count_nonzero(o.coef_, axis=1), "support ok:", np.array_equal(o.coef_!=0, true_xi()!=0))
for kap in [1e-6, 1e-4, 1e-2, 1]:
    o = FROLS(kappa=kap).fit(Th, Yl)
    print(f"  kappa={kap}: nnz per eq {np.count_nonzero(o.coef_, axis=1)} support ok {np.array_equal(o.coef_!=0, true_xi()!=0)}")
# SSR
for crit in ['coefficient_value', 'model_residual']:
    o = SSR(criteria=crit).fit(Th, Yl)
    print(f"SSR {crit} default: nnz {np.count_nonzero(o.coef_, axis=1)} support ok {np.array_equal(o.coef_!=0, true_xi()!=0)} hist len {len(o.history_)}")
    for kap in [1e-6, 1e-3, 1e-1]:
        o = SSR(criteria=crit, kappa=kap).fit(Th, Yl)
        print(f"   kappa={kap}: nnz {np.count_nonzero(o.coef_, axis=1)} support ok {np.array_equal(o.coef_!=0, true_xi()!=0)}")
# SSR max_iter truncation on wide library
lib = ps.PolynomialLibrary(degree=4).fit(Th[:, 1:4]); Th4 = np.asarray(lib.transform(Th[:, 1:4]))
o = SSR().fit(Th4, Yl)
print(f"SSR p={Th4.shape[1]} default max_iter=20: min support size explored = {min(np.count_nonzero(h[0]) for h in o.history_)}; chosen nnz {np.count_nonzero(o.coef_,axis=1)}")
# SSR uses err of ridge-coefs; inflection
o = SSR().fit(Th, Yl)
print("SSR err_history_ (summed over targets):", np.array(o.err_history_).round(1)[:12])
