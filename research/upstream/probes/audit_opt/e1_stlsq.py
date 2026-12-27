import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from pysindy.optimizers import STLSQ
for noise in [0.0, 0.01, 0.05, 0.2]:
    Th, Y, names = lorenz_data(noise=noise)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        opt = STLSQ(threshold=0.1, alpha=0.05).fit(Th, Y)
    ref, its = np_stlsq(Th, Y, 0.1, 0.05)
    T = true_xi()
    print(f"noise={noise}: max|ups-np|={np.max(np.abs(opt.coef_-ref)):.3e} support_equal={np.array_equal(opt.coef_!=0, ref!=0)} "
          f"ups_iters(ridge calls)={opt.iters} np_iters={its} hist_len={len(opt.history_)} "
          f"nnz={np.count_nonzero(opt.coef_)} support_vs_truth={np.array_equal(opt.coef_!=0,T!=0)} "
          f"max_err_vs_true={np.max(np.abs(opt.coef_-T)):.3e} warns={[str(x.message)[:60] for x in w]}")
# without unbias
Th, Y, _ = lorenz_data(noise=0.05)
o2 = STLSQ(threshold=0.1, alpha=0.05, unbias=False).fit(Th, Y)
r2, _ = np_stlsq(Th, Y, 0.1, 0.05, unbias=False)
print("unbias=False max diff", np.max(np.abs(o2.coef_-r2)))
