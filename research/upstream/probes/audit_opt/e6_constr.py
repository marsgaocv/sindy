import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from pysindy.optimizers import ConstrainedSR3, StableLinearSR3, TrappingSR3, SINDyPI
import time
Th, Y, names = lorenz_data(noise=0.05)
T = true_xi()
p, m = 10, 3
# constraint: in x-eqn, coef[x] + coef[y] = 0 ; also coef[x] = -10.5 (deliberately off-truth) in target order
C = np.zeros((2, m*p)); C[0, 0*p+1] = 1; C[0, 0*p+2] = 1; C[1, 0*p+1] = 1
d = np.array([0.0, -10.5])
for nc in [False, True]:
    for lam in [0.005, 2.0]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            o = ConstrainedSR3(reg_weight_lam=lam, constraint_lhs=C.copy(), constraint_rhs=d, equality_constraints=True, normalize_columns=nc, max_iter=200).fit(Th, Y)
        u = o.coef_.flatten(); wv = o.coef_full_.flatten()
        print(f"CSR3 eq normalize={nc} lam={lam}: |C u - d|={np.abs(C@u-d).max():.3e} |C w - d|={np.abs(C@wv-d).max():.3e} coef x-eq [x,y]={np.round(o.coef_[0,1:3],4)} warns={sorted(set(x.category.__name__+':'+str(x.message)[:50] for x in w))}")
# inequality via cvxpy: coef[x] in x-eqn <= -10.5
Ci = np.zeros((1, m*p)); Ci[0, 1] = 1; di = np.array([-10.5])
for reg in ['l1', 'l2']:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        t0 = time.perf_counter()
        try:
            o = ConstrainedSR3(reg_weight_lam=0.1, regularizer=reg, constraint_lhs=Ci, constraint_rhs=di, inequality_constraints=True, max_iter=1000).fit(Th, Y)
            print(f"CSR3 ineq {reg}: Ci u={Ci@o.coef_.flatten()} coef_full_ == initial lstsq? {np.allclose(o.coef_full_, np.linalg.lstsq(Th, Y, rcond=None)[0].T)} nnz={np.count_nonzero(o.coef_)} t={time.perf_counter()-t0:.2f}s objective_history={o.objective_history}")
        except Exception as e:
            print(f"CSR3 ineq {reg} EXC {type(e).__name__}: {str(e)[:200]}")
        print("   warns", sorted(set(x.category.__name__+':'+str(x.message)[:70] for x in w)))
# infeasible inequality
Cb = np.zeros((2, m*p)); Cb[0,1]=1; Cb[1,1]=-1; db=np.array([-1.0, -1.0])  # x<=-1 and -x<=-1 -> x>=1 : infeasible
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    try:
        o = ConstrainedSR3(reg_weight_lam=0.1, regularizer='l1', constraint_lhs=Cb, constraint_rhs=db, inequality_constraints=True).fit(Th, Y)
        print("infeasible: coef_", o.coef_)
    except Exception as e:
        print(f"CSR3 infeasible ineq EXC {type(e).__name__}: {str(e)[:150]}")
# deprecation warning on default constraint_order
# Trapping
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    np.random.seed(123); before = np.random.rand()
    np.random.seed(123)
    tr = TrappingSR3(_n_tgts=3, _include_bias=True, reg_weight_lam=0.0, eta=1.0, max_iter=50)
    after = np.random.rand()
    print("TrappingSR3 __init__ reseeds global RNG:", before != after, " m0 =", np.round(tr.m0,3), "(doc says uniform in [-1,1])")
    t0=time.perf_counter()
    try:
        tr.fit(Th, Y); print(f"Trapping lam=0 eta=1 fit ok t={time.perf_counter()-t0:.2f}s, iters {len(tr.history_)}; coef x-eq[x,y]", np.round(tr.coef_[0,1:3],3), "max PW eig", np.max(np.real(tr.PWeigs_history_[-1])))
    except Exception as e:
        print("Trapping fit EXC", type(e).__name__, str(e)[:200])
    print("   warns", sorted(set(x.category.__name__+':'+str(x.message)[:60] for x in w)))
try:
    TrappingSR3(_n_tgts=3, _include_bias=True, constraint_separation_index=0)
    print("trapping constraint_separation_index kw OK")
except Exception as e:
    print("Trapping constraint_separation_index kw EXC", type(e).__name__, str(e)[:150])
# Trapping objective local bug: just show source line
# StableLinearSR3 on linear system
A = np.array([[-0.5, 2.0], [-2.0, -0.5]])
rng = np.random.default_rng(0)
Xl = rng.standard_normal((500, 2)); Yl = Xl @ A.T + 0.01*rng.standard_normal((500,2))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    o = StableLinearSR3(reg_weight_lam=0.0, max_iter=100, gamma=-0.1).fit(Xl, Yl)
    print("StableLinearSR3 lam=0 coef_:\n", np.round(o.coef_, 3), "\n coef_full_ eigs", np.round(np.linalg.eigvals(o.coef_full_),3), "coef_ eigs", np.round(np.linalg.eigvals(o.coef_),3))
    o = StableLinearSR3(reg_weight_lam=0.01, max_iter=20, gamma=-0.1).fit(Xl, Yl)
    print("StableLinearSR3 lam=0.01 coef_:\n", np.round(o.coef_, 3), " eigs_history_ is svd? ", np.round(o.eigs_history[-1],3))
    # with a library containing a constant first (wrong assumption)
    Xc = np.column_stack([np.ones(500), Xl])
    o = StableLinearSR3(reg_weight_lam=0.0, max_iter=50, gamma=-0.1).fit(Xc, Yl)
    print("StableLinearSR3 with constant column first: coef_ =\n", np.round(o.coef_,3), "\n eigs of coef_[:, 1:]", np.round(np.linalg.eigvals(o.coef_[:,1:]),3))
    print("   warns", sorted(set(x.category.__name__+':'+str(x.message)[:60] for x in w)))
# SINDyPI
import io, contextlib
buf = io.StringIO()
with warnings.catch_warnings(record=True) as w, contextlib.redirect_stdout(buf):
    warnings.simplefilter('always')
    try:
        sp = SINDyPI(reg_weight_lam=0.1, max_iter=1000)
        sp.fit(Th, Y)
        res = f"SINDyPI coef_ shape {sp.coef_.shape}, model_subset after fit={sp.model_subset!r}, y ignored? "
        sp2 = SINDyPI(reg_weight_lam=0.1, max_iter=1000).fit(Th, np.zeros_like(Y))
        res += str(np.allclose(sp.coef_, sp2.coef_))
    except Exception as e:
        res = f"SINDyPI EXC {type(e).__name__}: {str(e)[:200]}"
print(res, "| stdout lines printed:", len(buf.getvalue().splitlines()), repr(buf.getvalue()[:40]))
