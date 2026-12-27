"""Independent check for BUG-0071. Own data: Lorenz via scipy solve_ivp, exact RHS as target (no
noise), library [1,x,y,z,x^2,xy,xz,y^2,yz,z^2] built in NumPy. Constraint residual C xi - d evaluated
with NumPy on coef_ (used by predict) and coef_full_, for three constraints:
 (A) xi_x[zz] = 0.05    (constrained value below the L0 threshold sqrt(2*nu*lam)=0.1; registry case)
 (B) xi_x[x] + xi_y[y] = -11  (both terms large; true values -10, -1)
 (C) same as B with regularizer='l1' (soft threshold shrinks every term).
The docstring objective is 'subject to Cw = d' and documents coef_ = u (regularized), coef_full_ = w."""
import numpy as np, pysindy as ps, warnings
from scipy.integrate import solve_ivp
warnings.simplefilter("ignore")
print("numpy", np.__version__, "pysindy", ps.__file__)
f = lambda t, s: [10*(s[1]-s[0]), s[0]*(28-s[2])-s[1], s[0]*s[1]-8/3*s[2]]
t = np.linspace(0, 5, 2000)
X = solve_ivp(f, (0, 5), [-8, 8, 27], t_eval=t, rtol=1e-10, atol=1e-10).y.T
dX = np.array([f(0, s) for s in X])
x, y, z = X.T
Th = np.c_[np.ones_like(x), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z]
nf, nt = 10, 3
def idx(feat, tgt):  # feature-major flattening: row = feature, column = target
    return feat * nt + tgt
def run(C, d, **kw):
    o = ps.ConstrainedSR3(constraint_lhs=C, constraint_rhs=d, equality_constraints=True,
                          constraint_order="feature", max_iter=200, **kw).fit(Th, dX)
    rc = C @ o.coef_.T.ravel() - d; rf = C @ o.coef_full_.T.ravel() - d
    return float(np.max(np.abs(rc))), float(np.max(np.abs(rf)))
CA = np.zeros((1, 30)); CA[0, idx(9, 0)] = 1
CB = np.zeros((1, 30)); CB[0, idx(1, 0)] = 1; CB[0, idx(2, 1)] = 1
out = {"A_l0": run(CA, np.array([0.05])), "B_l0": run(CB, np.array([-11.0])),
       "B_l1": run(CB, np.array([-11.0]), regularizer="l1")}
for k, (rc, rf) in out.items():
    print(f"{k}: |C coef_ - d| = {rc:.3e}   |C coef_full_ - d| = {rf:.3e}")
viol = [k for k, (rc, rf) in out.items() if rc > 1e-3 and rf < 1e-6]
print("cases where predict-coefficients violate constraints while w satisfies them:", viol)
print("VERDICT-CHECK:", "CONFIRMS" if len(viol) == 3 else ("PARTIAL" if viol else "REFUTES"))
