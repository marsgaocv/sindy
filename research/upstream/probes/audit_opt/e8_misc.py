import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from pysindy.optimizers import STLSQ, SR3, EnsembleOptimizer
Th, Y, names = lorenz_data(noise=0.01)
for si in [[1,2,3], np.array([1,2,3])]:
    try:
        o = STLSQ(threshold=0.1, sparse_ind=si).fit(Th, Y)
        print(f"sparse_ind={type(si).__name__}: coef_ shape {o.coef_.shape}, optvar_non_sparse_ shape {o.optvar_non_sparse_.shape}")
    except Exception as e:
        print(f"sparse_ind={type(si).__name__} EXC {type(e).__name__}: {str(e)[:120]}")
# sparse_ind with unbias: non-sparse terms are ridge-regularized? compare
o = STLSQ(threshold=0.1, sparse_ind=[1,2,3], unbias=False).fit(Th, Y)
print("sparse_ind coef_ (only sparse_ind columns):", np.round(o.coef_,3))
# NaN handling: rows with nan dropped only if ALL entries nan?
Thn = Th.copy(); Thn[5, 3] = np.nan
try:
    o = STLSQ().fit(Thn, Y); print("single NaN entry: fit OK?", o.coef_.shape)
except Exception as e: print("single NaN entry in Theta EXC", type(e).__name__, str(e)[:100])
Thn = Th.copy(); Thn[5, :] = np.nan
o = STLSQ().fit(Thn, Y); print("whole NaN row: fit OK, dropped")
# copy_X=False does it mutate?
Tc = Th.copy(); STLSQ(copy_X=False, normalize_columns=True).fit(Tc, Y); print("copy_X=False normalize mutates input:", not np.array_equal(Tc, Th))
# sample_weight
w = np.ones(len(Y)); w[:2500] = 0.0
a = STLSQ().fit(Th, Y, sample_weight=w).coef_; b = STLSQ().fit(Th[2500:], Y[2500:]).coef_
print("sample_weight zero-half equals subset fit:", np.allclose(a, b))
# Theta_ stored before normalization ; history_ after rescale
o = STLSQ(normalize_columns=True, threshold=1.0).fit(Th, Y)
print("history_[0] equals lstsq orig-scale:", np.allclose(o.history_[0], np.linalg.lstsq(Th, Y, rcond=None)[0].T))
# STLSQ alpha mutated?
o = STLSQ(alpha=0.05); o.fit(Th, Y); print("alpha after fit", o.alpha)
# ensemble with library ensemble: inner initial guess? ; library_ensemble aggregator median produces non-sparse?
np.random.seed(0)
e = EnsembleOptimizer(STLSQ(threshold=0.1), library_ensemble=True, n_models=20).fit(Th, Y)
print("library ensemble median nnz", np.count_nonzero(e.coef_), "(true 7)")
np.random.seed(0)
e = EnsembleOptimizer(STLSQ(threshold=0.1), bagging=True, n_models=20, ensemble_aggregator=lambda c: np.mean(c, axis=0)).fit(Th, Y)
print("bagging mean aggregator nnz", np.count_nonzero(e.coef_))
