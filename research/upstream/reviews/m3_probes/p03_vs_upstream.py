"""Run in sindy-ref: compare sindy (src on sys.path) against PySINDy 2.1.0 / sklearn on
small cases: FD stencils/boundaries, SR3 L0/L1/L2, Lasso, STLSQ normalize_columns, SmoothedFD."""
import sys, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
warnings.filterwarnings("ignore")
import pysindy as ps
from sklearn.linear_model import Lasso as SkLasso
import sindy
from sindy.compat import pysindy as cps

rng = np.random.default_rng(0)
t = np.linspace(0, 2, 41); dt = t[1] - t[0]
x = np.column_stack([np.sin(3 * t), np.exp(0.5 * t), t ** 3])
print("FD max |ours - upstream| (order, d, drop):")
for order in (1, 2, 3, 4, 5):
    for d in (1, 2, 3):
        if d % 2 == 0 and order % 2 == 1:
            continue
        for drop in (False, True):
            try:
                up = ps.FiniteDifference(order=order, d=d, drop_endpoints=drop)._differentiate(x, dt)
            except Exception as e:
                print(f"  o{order} d{d} drop={drop}: upstream error {type(e).__name__}"); continue
            ours = sindy.finite_difference(x, dt, order, d, "drop" if drop else "one_sided")
            nan_match = np.array_equal(np.isnan(up), np.isnan(ours))
            m = np.isfinite(up) & np.isfinite(ours)
            print(f"  o{order} d{d} drop={drop}: {np.max(np.abs(up[m]-ours[m])/np.maximum(1,np.abs(up[m]))):.2e} nan-pattern-equal={nan_match}")

# Optimizers on a random regression
N, P, D = 300, 10, 3
th = rng.standard_normal((N, P)) * np.logspace(0, 1, P)
xi = np.zeros((P, D)); xi[[0, 3, 7], 0] = [1, -2, 0.5]; xi[[1, 2], 1] = [3, 0.2]; xi[[5], 2] = [-1]
y = th @ xi + 0.05 * rng.standard_normal((N, D))
def cmp(name, up_coef_DxP, ours_PxD):
    print(f"{name}: max|Δ| = {np.max(np.abs(up_coef_DxP.T - ours_PxD)):.2e}  support equal="
          f"{np.array_equal(up_coef_DxP.T != 0, ours_PxD != 0)}")
for reg, lam in (("L0", 0.05), ("L1", 0.5), ("L2", 0.5)):
    for normc in (False, True):
        up = ps.SR3(reg_weight_lam=lam, regularizer=reg, max_iter=200, normalize_columns=normc).fit(th, y)
        ours = sindy.SR3(lam=lam, regularizer=reg.lower(), max_iter=200, normalize_columns=normc).fit(th, y)
        cmp(f"SR3 {reg} normalize={normc}", up.coef_, ours.coef)
for normc in (False, True):
    for thr in (0.1, 0.5):
        up = ps.STLSQ(threshold=thr, normalize_columns=normc).fit(th, y)
        ours = sindy.STLSQ(threshold=thr, normalize_columns=normc).fit(th, y)
        cmp(f"STLSQ thr={thr} normalize={normc}", up.coef_, ours.coef)
for a in (0.01, 0.1, 1.0):
    sk = SkLasso(alpha=a, fit_intercept=False, max_iter=10000, tol=1e-4).fit(th, y)
    ours = sindy.Lasso(alpha=a, max_iter=10000).fit(th, y)
    cmp(f"Lasso alpha={a} vs sklearn", sk.coef_, ours.coef)
    up = ps.WrappedOptimizer(SkLasso(alpha=a, fit_intercept=False, max_iter=10000)).fit(th, y)
    oc = cps.WrappedOptimizer(SkLasso(alpha=a, fit_intercept=False, max_iter=10000)).fit(th, y)
    cmp(f"WrappedOptimizer(Lasso alpha={a}) compat vs upstream", up.coef_, oc.coef_.T)
    print("   status:", oc.status_.state, oc.status_.iterations, "sklearn n_iter", sk.n_iter_)
