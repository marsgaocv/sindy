import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
import cvxpy as cp
from pysindy.optimizers import ConstrainedSR3
Th, Y, names = lorenz_data(noise=0.05)
p, m = 10, 3
Ci = np.zeros((1, m*p)); Ci[0, 1] = 1; di = np.array([-10.5])
for mi in [30, 1000]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        o = ConstrainedSR3(reg_weight_lam=0.1, regularizer='l1', constraint_lhs=Ci, constraint_rhs=di, inequality_constraints=True, max_iter=mi).fit(Th, Y)
    print(f"ineq max_iter={mi}: Ci u - d = {(Ci@o.coef_.flatten()-di)[0]:.4f} (must be <=0) x-eq coefs {np.round(o.coef_[0,:4],3)} warns {[str(x.message)[:40] for x in w if 'Target' not in str(x.message)]}")
# equality constraint on a small coefficient: coef(z^2) in x-eqn == 0.05, L0 threshold sqrt(2*lam*nu)=0.1
C = np.zeros((1, m*p)); C[0, 9] = 1; d = np.array([0.05])
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    o = ConstrainedSR3(reg_weight_lam=SR3_l0 if False else 0.005, constraint_lhs=C, constraint_rhs=d, equality_constraints=True, max_iter=200).fit(Th, Y)
print(f"eq constraint coef(z^2,x-eq)=0.05 with L0 thr 0.1: coef_ (u) value={o.coef_[0,9]:.4f}, coef_full_ (w) value={o.coef_full_[0,9]:.4f}")
