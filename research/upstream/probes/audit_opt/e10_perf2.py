import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
import time
from pysindy.optimizers import SR3, ConstrainedSR3, TrappingSR3
warnings.simplefilter('ignore')
rng = np.random.default_rng(0)
for p, m in [(56, 3), (120, 6)]:
    X = rng.standard_normal((10000, p)); Y = X[:, :m]*2 + 0.01*rng.standard_normal((10000, m))
    C = np.zeros((1, p*m)); C[0, 0] = 1; d = np.array([2.0])
    t0 = time.perf_counter(); SR3(max_iter=100, tol=1e-300).fit(X, Y); t1 = time.perf_counter()
    ConstrainedSR3(max_iter=100, tol=1e-300, constraint_lhs=C, constraint_rhs=d, equality_constraints=True).fit(X, Y); t2 = time.perf_counter()
    print(f"p={p} m={m}, 100 iters: SR3 {1e3*(t1-t0):.0f} ms, ConstrainedSR3(eq) {1e3*(t2-t1):.0f} ms")
Th, Yl, _ = lorenz_data(n=5000, noise=0.01)
for lam in [0.0, 0.1]:
    t0 = time.perf_counter()
    tr = TrappingSR3(_n_tgts=3, _include_bias=True, reg_weight_lam=lam, eta=1.0, max_iter=20).fit(Th, Yl)
    print(f"Trapping lam={lam}, 20 iters, n=5000: {time.perf_counter()-t0:.2f}s")
