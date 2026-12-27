import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
import cvxpy as cp
from pysindy.optimizers import ConstrainedSR3
Th, Y, names = lorenz_data(noise=0.05)
p, m = 10, 3
xi = cp.Variable(3)
prob = cp.Problem(cp.Minimize(cp.sum_squares(xi) + cp.sum(cp.abs(xi))), [xi[0] <= -1, -xi[0] <= -1 + 0*xi[1]])
for kw in [dict(max_iter=30, eps_abs=1e-5, eps_rel=1e-5), dict(max_iter=30)]:
    try:
        prob.solve(**kw); print("solve", kw, "->", prob.status, prob.solver_stats.solver_name, xi.value)
    except Exception as e: print("solve", kw, "EXC", type(e).__name__, str(e)[:150])
# infeasible truly
prob = cp.Problem(cp.Minimize(cp.sum_squares(xi)), [xi[0] <= -1, xi[0] >= 1])
try:
    prob.solve(max_iter=30, eps_abs=1e-5, eps_rel=1e-5); print("infeasible:", prob.status, xi.value)
except Exception as e: print("infeasible EXC", type(e).__name__, str(e)[:200])
# patch to see what happened in CSR3 infeasible case
Cb = np.zeros((2, m*p)); Cb[0,1]=1; Cb[1,1]=-1; db=np.array([-1.0, -1.0])
o = ConstrainedSR3(reg_weight_lam=0.1, regularizer='l1', constraint_lhs=Cb, constraint_rhs=db, inequality_constraints=True)
orig = cp.Problem.solve
def spy(self, *a, **k):
    try:
        r = orig(self, *a, **k); print("   spy: status", self.status, "solver", self.solver_stats.solver_name if self.solver_stats else None, "kwargs", list(k)); return r
    except Exception as e:
        print("   spy EXC", type(e).__name__, str(e)[:120]); raise
cp.Problem.solve = spy
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always')
    o.fit(Th, Y)
print("CSR3 infeasible returned coef_ equals initial lstsq?", np.allclose(o.coef_, np.linalg.lstsq(Th, Y, rcond=None)[0].T), [str(x.message)[:60] for x in w])
print("constraint residual Cb u - db:", Cb@o.coef_.flatten()-db)
