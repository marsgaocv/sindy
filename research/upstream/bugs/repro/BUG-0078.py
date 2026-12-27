"""cvxpy-based optimizers crash with GurobiError when gurobipy is installed (OP-B-17, REF-0002).

Environment-dependent: observed upstream with cvxpy 1.10.0 + gurobipy 14.0.0. The pinned env has
cvxpy 1.7.5 + gurobipy; this script records what happens there.
"""
import importlib.util
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable
from _lorenz import data

ps = header("BUG-0078", "cvxpy optimizers pass OSQP-only kwargs to an auto-selected Gurobi")
if importlib.util.find_spec("cvxpy") is None or not hasattr(ps, "ConstrainedSR3"):
    not_applicable("cvxpy not installed")
import cvxpy as cp
gp = importlib.util.find_spec("gurobipy") is not None
print(f"cvxpy {cp.__version__}; gurobipy installed: {gp}; installed solvers: {cp.installed_solvers()}")
if not gp:
    not_applicable("gurobipy not installed; the failure mode needs it")
# Which solver does cvxpy pick for the QP that ConstrainedSR3 builds?
v = cp.Variable(2)
prob = cp.Problem(cp.Minimize(cp.sum_squares(v - 1) + cp.norm1(v)), [v[0] <= 0.5])
prob.solve()
print("cvxpy default solver for an L1-regularized constrained QP:", prob.solver_stats.solver_name)
print("independent expectation: these are feasible convex problems; fit must not raise")
Th, dX = data(noise=0.1)
C = np.zeros((1, 30)); C[0, 3] = 1.0
cases = {
    "ConstrainedSR3(inequality)": lambda: ps.ConstrainedSR3(
        constraint_lhs=C, constraint_rhs=np.array([-10.5]), inequality_constraints=True,
        constraint_order="feature", regularizer="l1", reg_weight_lam=0.1).fit(Th, dX),
    "TrappingSR3(reg_weight_lam=0.1)": lambda: ps.TrappingSR3(
        _n_tgts=3, _include_bias=True, reg_weight_lam=0.1, max_iter=3).fit(Th, dX),
}
gurobi_err = False
for name, f in cases.items():
    _, exc, _ = call(f)
    print(f"{name}: {fmt_exc(exc)}")
    gurobi_err |= exc is not None and "Gurobi" in type(exc).__name__ + str(exc)
result(gurobi_err)
