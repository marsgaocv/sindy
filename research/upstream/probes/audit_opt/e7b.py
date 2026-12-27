import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from pysindy.optimizers import MIOSR
Th, Y, names = lorenz_data(n=2000, noise=0.05)
for deg in [3, 4]:
    lib = ps.PolynomialLibrary(degree=deg).fit(Th[:,1:4]); Thd = np.asarray(lib.transform(Th[:,1:4]))
    for to in [0.001, 10]:
        try:
            o = MIOSR(target_sparsity=7, regression_timeout=to).fit(Thd, Y)
            print(f"deg={deg} p={Thd.shape[1]} timeout={to}: status={o.model.Status} gap={o.model.MIPGap:.3g} nnz/eq={np.count_nonzero(o.coef_,axis=1)} runtime={o.model.Runtime:.3f}")
        except Exception as e: print(f"deg={deg} timeout={to} EXC {type(e).__name__}: {str(e)[:120]}")
