import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from pysindy.optimizers import SR3, STLSQ
Th, Y, names = lorenz_data(noise=0.01)
T = true_xi()
for reg, lam in [('L0', SR3.calculate_l0_weight(0.1, 1.0)), ('L0', 0.5), ('L1', 0.1), ('L1', 5.0), ('L2', 0.1)]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        o = SR3(reg_weight_lam=lam, regularizer=reg, max_iter=10000, tol=1e-8).fit(Th, Y)
    obj = o.objective_history
    mono = np.all(np.diff(obj) <= 1e-9*np.abs(obj[:-1]))
    # true objective: 0.5||y-Xw||^2 + lam R(u) + 0.5/nu ||w-u||^2
    W, U = o.coef_full_.T, o.coef_.T
    R = {'L0': lam*np.count_nonzero(U), 'L1': lam*np.abs(U).sum(), 'L2': lam*(U**2).sum()}[reg]
    true_obj = 0.5*np.sum((Y-Th@W)**2) + R + 0.5*np.sum((W-U)**2)
    print(f"SR3 {reg} lam={lam:.4g}: iters={o.iters} nnz={np.count_nonzero(o.coef_)} supp_ok={np.array_equal(o.coef_!=0, T!=0)} "
          f"max|u-w|={np.max(np.abs(o.coef_-o.coef_full_)):.3e} reported_obj_last={obj[-1]:.6g} correct_obj={true_obj:.6g} monotone={mono} warns={len(w)}")
# SR3 L0 nu->0 vs STLSQ
for nu in [1.0, 1e-2, 1e-4]:
    lam = SR3.calculate_l0_weight(0.1, nu)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        o = SR3(reg_weight_lam=lam, regularizer='L0', relax_coeff_nu=nu, max_iter=20000, tol=1e-10, unbias=True).fit(Th, Y)
    print(f"SR3 L0 thr=0.1 nu={nu}: nnz={np.count_nonzero(o.coef_)} supp_ok={np.array_equal(o.coef_!=0, T!=0)} iters={o.iters} err_vs_true={np.max(np.abs(o.coef_-T)):.3e} conv_warn={len(w)>0}")
# scale dependence of 1/nu ridge: scale Theta by 1e-3
o1 = SR3(reg_weight_lam=0.005, max_iter=5000).fit(Th, Y)
s = 1e-3
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    o2 = SR3(reg_weight_lam=0.005, max_iter=5000).fit(Th*s, Y)
print("SR3 scale equivariance: max|coef(Th) - s*coef(s*Th)| =", np.max(np.abs(o1.coef_ - s*o2.coef_)), " nnz", np.count_nonzero(o1.coef_), np.count_nonzero(o2.coef_), "warn", len(w))
# convergence criterion: ||u_k - u_{k-1}|| / nu, absolute, unscaled
o = SR3(reg_weight_lam=0.005, max_iter=30).fit(Th, Y)
# trimming
rng = np.random.default_rng(0)
Yo = Y.copy(); bad = rng.choice(len(Y), 100, replace=False); Yo[bad] += 500*rng.standard_normal((100,3))
for tf in [0.0, 0.02, 0.05]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        o = SR3(reg_weight_lam=SR3.calculate_l0_weight(0.1,1), trimming_fraction=tf, max_iter=3000).fit(Th, Yo)
    extra = ""
    if tf > 0:
        tr = o.trimming_array; extra = f" trimmed outliers detected={np.mean(tr[bad] < 0.5):.2f} mean weight={tr.mean():.3f}"
    print(f"SR3 trimming {tf}: supp_ok={np.array_equal(o.coef_!=0, T!=0)} err={np.max(np.abs(o.coef_-T)):.3f} iters={o.iters} warn={len(w)}{extra}")
# disable_trimming then fit
o = SR3(trimming_fraction=0.1); o.disable_trimming()
try:
    o.fit(Th, Y); print("after disable_trimming fit OK, get_params trimming_fraction=", o.get_params()['trimming_fraction'])
except Exception as e: print("disable_trimming fit EXC", type(e).__name__, e)
