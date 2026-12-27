"""V-BUG-0023: initial_guess units under normalize_columns. Independent: a physical-unit exact solution given as
initial guess to SR3 with max_iter=1 and tiny threshold should be (nearly) a fixed point if interpreted physically."""
import numpy as np, warnings, pysindy as ps
warnings.simplefilter("ignore")
print("pysindy", ps.__file__)
rng = np.random.default_rng(0)
X = rng.standard_normal((200, 3)) * np.array([1.0, 100.0, 0.01])  # very different column scales
xi = np.array([[2.0, -1.0, 50.0]])
y = X @ xi.T
norms = np.linalg.norm(X, axis=0)
res = {}
for nc in (False, True):
    o = ps.SR3(reg_weight_lam=1e-12, relax_coeff_nu=1.0, max_iter=1, normalize_columns=nc,
               initial_guess=xi.copy(), unbias=False).fit(X, y)
    res[nc] = (o.history_[0], o.coef_)
h0 = res[True][0]
print("history_[0] normalize=False:", res[False][0], "\nhistory_[0] normalize=True :", h0, " guess/norms:", xi / norms)
print("coef after 1 iter, False:", res[False][1], " True:", res[True][1])
ok = np.allclose(h0, xi / norms) and np.allclose(res[False][0], xi)
print("VERDICT-CHECK:", "CONFIRMS" if ok else "REFUTES")
