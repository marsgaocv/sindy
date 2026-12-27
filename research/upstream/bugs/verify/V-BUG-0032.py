"""V-BUG-0032: SR3.objective_history vs the SR3 objective stated in the class docstring,
F(w,u) = 0.5||y-Xw||^2 + lam R(u) + (0.5/nu)||w-u||^2.
Independent check: evaluate F by hand from coef_full_ (w) and coef_ (u); also run my own SR3
alternating iteration in NumPy and check that F is what that iteration actually decreases."""
import numpy as np, pysindy as ps
print("pysindy", ps.__version__, ps.__file__)
rng = np.random.default_rng(3)
X = rng.standard_normal((80, 5)); y = X @ np.array([2.0, 0, 0, -1.5, 0]) + 0.3 * rng.standard_normal(80)
lam, nu = 4.0, 1.0
opt = ps.SR3(reg_weight_lam=lam, regularizer="L1", relax_coeff_nu=nu, max_iter=200, tol=1e-12, unbias=False)
opt.fit(X, y)
w = opt.coef_full_.ravel(); u = opt.coef_.ravel()
F = 0.5 * np.sum((y - X @ w) ** 2) + lam * np.sum(np.abs(u)) + 0.5 / nu * np.sum((w - u) ** 2)
alt = 0.5 * np.sum((y - X @ w) ** 2) + 0.5 * lam * np.sum(np.abs(w)) + 0.5 / nu * np.sum((w - u) ** 2)
hist = opt.objective_history[-1]
print(f"objective_history[-1]={hist:.6f}  F(w,u) by hand={F:.6f}  0.5*lam*R(w) variant={alt:.6f}")
# own SR3 iteration (w-step: (X'X + I/nu) w = X'y + u/nu ; u-step: soft-threshold(w, lam*nu))
uu = np.zeros(5); Fs = []
A = X.T @ X + np.eye(5) / nu
for _ in range(200):
    ww = np.linalg.solve(A, X.T @ y + uu / nu)
    uu = np.sign(ww) * np.maximum(np.abs(ww) - lam * nu, 0)
    Fs.append(0.5 * np.sum((y - X @ ww) ** 2) + lam * np.sum(np.abs(uu)) + 0.5 / nu * np.sum((ww - uu) ** 2))
mono = np.all(np.diff(Fs) <= 1e-9)
print("own iteration matches pysindy coef_:", np.allclose(uu, u, atol=1e-8), "| F monotone along own iteration:", mono)
print("F_own_final", Fs[-1])
mismatch = abs(hist - F) > 1e-6 * abs(F) and abs(hist - alt) < 1e-8 * abs(alt)
print("VERDICT-CHECK:", "CONFIRMS" if mismatch and np.allclose(uu, u, atol=1e-8) else "PARTIAL")
