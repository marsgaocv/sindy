import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
import time
from pysindy.optimizers import MIOSR, SBR, STLSQ
Th, Y, names = lorenz_data(n=2000, noise=0.01)
T = true_xi()
for kw in [dict(), dict(target_sparsity=7), dict(target_sparsity=None, group_sparsity=(2,3,2))]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        t0 = time.perf_counter()
        try:
            o = MIOSR(**kw).fit(Th, Y)
            print(f"MIOSR {kw}: nnz/eq {np.count_nonzero(o.coef_,axis=1)} supp_ok {np.array_equal(o.coef_!=0,T!=0)} err {np.max(np.abs(o.coef_-T)):.3e} t={time.perf_counter()-t0:.2f}s status={o.model.Status}")
        except Exception as e:
            print(f"MIOSR {kw} EXC {type(e).__name__}: {str(e)[:200]}")
# constraints without target_sparsity
C = np.zeros((1, 30)); C[0,1]=1; C[0,2]=1
try:
    MIOSR(target_sparsity=None, group_sparsity=(2,3,2), constraint_lhs=C, constraint_rhs=np.zeros(1)).fit(Th, Y); print("MIOSR constraints w/o target_sparsity OK")
except Exception as e:
    print("MIOSR constraints + target_sparsity=None EXC", type(e).__name__, str(e)[:150])
# timeout status not checked: big problem
lib = ps.PolynomialLibrary(degree=5).fit(Th[:,1:4]); Th5 = np.asarray(lib.transform(Th[:,1:4]))
t0=time.perf_counter()
try:
    o = MIOSR(target_sparsity=7, regression_timeout=0.5).fit(Th5, Y)
    print(f"MIOSR p={Th5.shape[1]} timeout=0.5s: status={o.model.Status} (2=OPTIMAL, 9=TIME_LIMIT) MIPGap={o.model.MIPGap:.3g} nnz={np.count_nonzero(o.coef_)} t={time.perf_counter()-t0:.2f}s; any warning raised? no status check in code")
except Exception as e:
    print("MIOSR big EXC", type(e).__name__, str(e)[:200])
# SBR
import numpyro
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    t0 = time.perf_counter()
    mk = {"seed": 3, "progress_bar": False}
    o = SBR(num_warmup=200, num_samples=500, mcmc_kwargs=mk).fit(Th[::4], Y[::4])
    print(f"SBR: t={time.perf_counter()-t0:.1f}s nnz={np.count_nonzero(o.coef_)} of {o.coef_.size}; |coef| of true-zero terms max={np.max(np.abs(o.coef_[T==0])):.3e}; err true terms={np.max(np.abs(o.coef_[T!=0]-T[T!=0])):.3e}")
    print("   mcmc_kwargs after fit (seed popped => mutated param):", mk)
    print("   warns", sorted(set(x.category.__name__+':'+str(x.message)[:60] for x in w)))
try:
    import numpy as _np; SBR(num_samples=_np.int64(10)); print("SBR np.int64 OK")
except Exception as e: print("SBR np.int64 num_samples EXC", type(e).__name__, e)
