import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from pysindy.optimizers import STLSQ, SR3, SSR, FROLS, EnsembleOptimizer, WrappedOptimizer
from sklearn.linear_model import Lasso
from sklearn.base import clone
def run(name, f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try:
            r = f()
            print(f"[{name}] OK -> {r}")
        except Exception as e:
            print(f"[{name}] EXC {type(e).__name__}: {str(e)[:150]}")
        ws = sorted(set(f"{x.category.__name__}: {str(x.message)[:90]}" for x in w))
        for s in ws: print(f"     warn {s}")

Th, Y, names = lorenz_data(noise=0.01)
norms = np.linalg.norm(Th, axis=0)
print("column norms:", np.round(norms, 1))
# E2a: threshold scale under normalize_columns
o = STLSQ(threshold=0.1, normalize_columns=True).fit(Th, Y)
print("normalize_columns=True, threshold=0.1: nnz", np.count_nonzero(o.coef_), "min |coef| kept (orig scale)", np.min(np.abs(o.coef_[o.coef_!=0])))
print("  normalized-scale coef magnitudes of kept terms:", np.round(np.abs(o.coef_*norms)[o.coef_!=0],2)[:8])
o = STLSQ(threshold=0.1*1, normalize_columns=False).fit(Th, Y)
print("normalize_columns=False nnz", np.count_nonzero(o.coef_))
# a tiny true coefficient on a big column survives with normalization
Y2 = Y.copy(); Y2[:,0] += 0.02*Th[:,9]   # 0.02 z^2, below threshold 0.1 in original units
for nc in [False, True]:
    o = STLSQ(threshold=0.1, normalize_columns=nc).fit(Th, Y2)
    print(f"  injected 0.02*z^2 in x-eqn; normalize={nc}: coef z^2 = {o.coef_[0,9]:.4f}")

# E3 zero column
Z = Th.copy(); Z[:, 4] = 0.0
run("STLSQ zero col", lambda: np.round(STLSQ(threshold=0.1).fit(Z, Y).coef_[:,4],3))
run("STLSQ zero col alpha=0", lambda: np.round(STLSQ(threshold=0.1, alpha=0).fit(Z, Y).coef_[:,4],3))
run("STLSQ zero col normalize", lambda: STLSQ(threshold=0.1, normalize_columns=True).fit(Z, Y).coef_[0])
run("SR3 zero col", lambda: np.round(SR3(reg_weight_lam=0.005, max_iter=1000).fit(Z, Y).coef_[0],3))
run("SSR zero col", lambda: SSR(max_iter=20).fit(Z, Y).coef_[0])
run("FROLS zero col", lambda: FROLS().fit(Z, Y).coef_[0])
# E4 duplicated column
D = np.hstack([Th, Th[:, [1]]])
run("STLSQ dup col (x duplicated)", lambda: np.round(STLSQ(threshold=0.1).fit(D, Y).coef_[0, [1, 10]],4))
run("STLSQ dup col alpha=0", lambda: np.round(STLSQ(threshold=0.1, alpha=0.0).fit(D, Y).coef_[0, [1, 10]],4))
run("SR3 dup col", lambda: np.round(SR3(reg_weight_lam=0.005, max_iter=2000).fit(D, Y).coef_[0, [1, 10]],4))
run("FROLS dup col", lambda: np.round(FROLS().fit(D, Y).coef_[0, [1,10]],4))
run("SSR dup col", lambda: np.round(SSR().fit(D, Y).coef_[0, [1,10]],4))
# constant duplicate (two constant columns)
C = np.hstack([Th, np.full((Th.shape[0],1), 3.0)])
run("STLSQ two constant cols", lambda: np.round(STLSQ(threshold=0.1).fit(C, Y).coef_[1, [0,10]],4))
# E6 warnings
run("STLSQ max_iter=1 warning text", lambda: STLSQ(threshold=0.1, max_iter=1).fit(Th, Y).coef_.shape)
run("STLSQ threshold huge", lambda: STLSQ(threshold=1e6).fit(Th, Y).coef_.sum())
run("SR3 max_iter=5", lambda: SR3(max_iter=5).fit(Th, Y).coef_.shape)
run("SR3 max_iter=9", lambda: SR3(max_iter=9).fit(Th, Y).coef_.shape)
run("SR3 max_iter=10", lambda: SR3(max_iter=10).fit(Th, Y).coef_.shape)
# E7 sklearn API
run("set_params return", lambda: STLSQ().set_params(threshold=0.2))
run("set_params max_iter=-1 accepted?", lambda: STLSQ().set_params(max_iter=-1))
lam = np.ones((3, 10))*0.01; lam[0,0]=5
run("SR3 weighted lam stored shape", lambda: SR3(reg_weight_lam=lam, regularizer='weighted_l0').reg_weight_lam.shape)
run("clone SR3 weighted", lambda: clone(SR3(reg_weight_lam=lam, regularizer='weighted_l0')).reg_weight_lam.shape)
run("fit SR3 weighted", lambda: SR3(reg_weight_lam=lam, regularizer='weighted_l0').fit(Th, Y).coef_.shape)
run("fit clone SR3 weighted", lambda: clone(SR3(reg_weight_lam=lam, regularizer='weighted_l0')).fit(Th, Y).coef_.shape)
lam_sq = np.ones((3,3))
# E8 ensemble refit
np.random.seed(0)
ens = EnsembleOptimizer(STLSQ(threshold=0.1), bagging=True, n_models=10)
ens.fit(Th, Y); n1 = len(ens.coef_list)
ens.fit(Th[:2000], Y[:2000]); n2 = len(ens.coef_list)
print("Ensemble coef_list length after fit1, fit2:", n1, n2, " n_subset after fit2:", ens.n_subset)
run("Ensemble n_models=0 msg", lambda: EnsembleOptimizer(STLSQ(), bagging=True, n_models=0))
run("Ensemble library drop all", lambda: EnsembleOptimizer(STLSQ(), library_ensemble=True, n_candidates_to_drop=10).fit(Th, Y).coef_.shape)
run("Ensemble normalize_columns propagated?", lambda: EnsembleOptimizer(STLSQ(normalize_columns=True), bagging=True).normalize_columns)
# E12 STLSQ initial_guess
ig = np.zeros((3,10)); ig[:, 0] = 1.0
a = STLSQ(threshold=0.1).fit(Th, Y).coef_
b = STLSQ(threshold=0.1, initial_guess=ig).fit(Th, Y).coef_
print("STLSQ initial_guess effect on result: max diff", np.max(np.abs(a-b)))
# initial guess on normalized scale
o = SR3(reg_weight_lam=0.005, initial_guess=true_xi(), normalize_columns=True, max_iter=1)
with warnings.catch_warnings():
    warnings.simplefilter('ignore'); o.fit(Th, Y)
print("SR3 normalize + initial_guess=true: history_[0] (rescaled) row0 =", np.round(o.history_[0][0,:3],4), "(true -10,10 would be if interpreted in original units)")
# Wrapped Lasso
run("Wrapped Lasso", lambda: np.count_nonzero(WrappedOptimizer(Lasso(alpha=0.1, fit_intercept=False, max_iter=10000)).fit(Th, Y).coef_))
# 1D y
run("STLSQ 1D y", lambda: STLSQ().fit(Th, Y[:,0]).coef_.shape)
run("STLSQ list y", lambda: STLSQ().fit(Th, Y[:,0].tolist()).coef_.shape)
run("intercept_ type", lambda: repr(STLSQ().fit(Th, Y).intercept_))
