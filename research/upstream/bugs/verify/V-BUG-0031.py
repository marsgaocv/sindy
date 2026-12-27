"""V-BUG-0031: SINDy.coefficients() shape vs docstring.
Independent check: fit a 2-state linear system x0'=-2 x0, x1'= x0 - x1 with an identity+bias
library of 3 terms (1, x0, x1); locate the -2 entry by hand to decide the orientation."""
import inspect, numpy as np, pysindy as ps
from scipy.integrate import solve_ivp
print("pysindy", ps.__version__, ps.__file__)
t = np.linspace(0, 3, 301)
sol = solve_ivp(lambda _, z: [-2 * z[0], z[0] - z[1]], (0, 3), [1.0, 0.5], t_eval=t, rtol=1e-12, atol=1e-12)
x = sol.y.T
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1), optimizer=ps.STLSQ(threshold=0.1)).fit(x, t=t)
C = m.coefficients(); names = m.get_feature_names()
print("feature names", names, "shape", C.shape); print(np.round(C, 3))
# library has 3 terms, 2 targets: Xi (n_features x n_targets) = (3,2); Xi^T = (2,3)
doc = inspect.getdoc(m.coefficients)
print("doc:", [l for l in doc.splitlines() if "shape" in l or "Xi" in l])
orientation_targets_rows = C.shape == (2, 3) and abs(C[0, names.index("x0")] + 2) < 1e-3
doc_claims = "shape (n_input_features, n_output_features)" in doc and "Xi^\\top" in doc.replace("\\\\", "\\") or "\\Xi^\\top" in doc
print("returned is (n_targets, n_library_terms):", orientation_targets_rows)
# n_input_features in pysindy's own vocabulary = number of state variables (n_features_in_)
print("model.n_features_in_ =", m.n_features_in_, " n_output_features_ =", m.n_output_features_)
print("no-control orientation check (CONFIRMS would mean docstring wrong):", "CONFIRMS" if orientation_targets_rows and "(n_input_features, n_output_features)" in doc else "REFUTES")
# Control case: library input = states + controls, targets = states only.
u = np.sin(t).reshape(-1, 1)
mu = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1), optimizer=ps.STLSQ(threshold=0.1)).fit(x, t=t, u=u)
print("with control: coef shape", mu.coefficients().shape, "n_features_in_ =", mu.n_features_in_,
      "n_control_features_ =", mu.n_control_features_, "n_output_features_ =", mu.n_output_features_,
      "feature_library.n_features_in_ =", mu.feature_library.n_features_in_)
ctrl_mismatch = mu.coefficients().shape[0] != mu.feature_library.n_features_in_
print("control-case docstring mismatch (rows != library input features):", ctrl_mismatch)
print("VERDICT-CHECK (revised):", "PARTIAL: docstring correct in PySINDy vocabulary without control; wrong only with u" if ctrl_mismatch else "REFUTES: docstring consistent")
