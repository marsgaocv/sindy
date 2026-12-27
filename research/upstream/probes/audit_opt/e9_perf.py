import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
import time, os
from pysindy.optimizers import STLSQ, SR3, SSR, FROLS, EnsembleOptimizer
warnings.simplefilter('ignore')
def tm(f, reps=3):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter(); f(); best = min(best, time.perf_counter()-t0)
    return best
rng = np.random.default_rng(0)
def problem(n, p, m, k=5):
    X = rng.standard_normal((n, p))
    Xi = np.zeros((m, p))
    for i in range(m): Xi[i, rng.choice(p, k, replace=False)] = rng.uniform(1, 3, k)*rng.choice([-1,1],k)
    return X, X @ Xi.T + 0.01*rng.standard_normal((n, m)), Xi
print("threads:", os.environ.get('OMP_NUM_THREADS'), "cpus", os.cpu_count())
print("== STLSQ upstream vs direct numpy reimplementation (threshold 0.5, alpha 0.05) ==")
for n, p, m in [(1000, 10, 3), (10000, 20, 3), (10000, 84, 3), (100000, 56, 3), (10000, 120, 10), (200000, 20, 3)]:
    X, Y, Xi = problem(n, p, m)
    tu = tm(lambda: STLSQ(threshold=0.5).fit(X, Y))
    tn = tm(lambda: np_stlsq(X, Y, 0.5, 0.05))
    # gram-precomputed variant: form G=X^T X, b=X^T Y once, solve subsystems
    def gram():
        G = X.T @ X; B = X.T @ Y
        Xi_ = np.linalg.solve(G, B).T; ind = np.ones_like(Xi_, bool)
        for it in range(20):
            prev = ind.copy()
            for i in range(m):
                s = ind[i]
                c = np.linalg.solve(G[np.ix_(s, s)] + 0.05*np.eye(s.sum()), B[s, i])
                full = np.zeros(p); full[s] = c; ind[i] = np.abs(full) >= 0.5; Xi_[i] = full*ind[i]
            if np.array_equal(prev, ind): break
        for i in range(m):
            s = ind[i]; Xi_[i, s] = np.linalg.solve(G[np.ix_(s, s)], B[s, i])
        return Xi_
    tg = tm(gram)
    o = STLSQ(threshold=0.5).fit(X, Y)
    agree = np.max(np.abs(o.coef_ - gram()))
    print(f"n={n:>6} p={p:>3} m={m:>2}: upstream {tu*1e3:8.2f} ms | numpy direct {tn*1e3:8.2f} ms | gram-precomp {tg*1e3:8.2f} ms | max|diff upstream-gram|={agree:.1e}")
print("== fit() overhead breakdown (n=100000,p=56,m=3) ==")
X, Y, _ = problem(100000, 56, 3)
from sklearn.utils.validation import check_X_y
from pysindy.utils import AxesArray, drop_nan_samples
def pre():
    x_ = AxesArray(np.asarray(X), {"ax_sample": 0, "ax_coord": 1}); y = AxesArray(np.asarray(Y), {"ax_sample": 0, "ax_coord": 1})
    x_, y = drop_nan_samples(x_, y); check_X_y(x_, y, multi_output=True, y_numeric=True)
print(f"  validation+drop_nan: {tm(pre)*1e3:.1f} ms; initial lstsq: {tm(lambda: np.linalg.lstsq(X, Y, rcond=None))*1e3:.1f} ms; copy: {tm(lambda: np.copy(X))*1e3:.1f} ms; total STLSQ fit {tm(lambda: STLSQ(threshold=0.5).fit(X, Y))*1e3:.1f} ms")
print("== SR3 (L0) ==")
for n, p, m in [(10000, 20, 3), (100000, 56, 3)]:
    X, Y, _ = problem(n, p, m)
    o = SR3(reg_weight_lam=0.1, max_iter=1000)
    t = tm(lambda: o.fit(X, Y))
    print(f"n={n} p={p}: {t*1e3:.1f} ms, iters={o.iters}")
print("== FROLS / SSR scaling in p (n=2000, m=3) ==")
for p in [10, 20, 40, 80]:
    X, Y, _ = problem(2000, p, 3)
    tf = tm(lambda: FROLS(max_iter=p).fit(X, Y), reps=1)
    ts = tm(lambda: SSR(max_iter=p).fit(X, Y), reps=1)
    tr = tm(lambda: SSR(max_iter=p, criteria='model_residual').fit(X, Y), reps=1) if p <= 40 else float('nan')
    print(f"p={p:>3}: FROLS {tf:.3f}s | SSR coef {ts:.3f}s | SSR model_residual {tr:.3f}s")
print("== Ensemble (bagging 100 models, n=10000,p=20) ==")
X, Y, _ = problem(10000, 20, 3)
t1 = tm(lambda: STLSQ(threshold=0.5).fit(X, Y))
te = tm(lambda: EnsembleOptimizer(STLSQ(threshold=0.5), bagging=True, n_models=100).fit(X, Y), reps=1)
print(f"single {t1*1e3:.1f} ms, ensemble x100 {te*1e3:.1f} ms")
