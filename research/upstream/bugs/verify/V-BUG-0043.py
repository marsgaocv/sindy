"""V-BUG-0043: single trajectory as nested Python list.
Independent check: the same data as ndarray, and a NumPy lstsq fit of central-difference
derivatives on [x0, x1], recover x0'=x1, x1'=-x0. Also tests whether the list is interpreted
as a list of trajectories (documented meaning of 'list of array-like')."""
import numpy as np, pysindy as ps
print("pysindy", ps.__version__, ps.__file__)
t = np.linspace(0, 2 * np.pi, 400); x = np.c_[np.cos(t), -np.sin(t)]
d = np.gradient(x, t, axis=0, edge_order=2)
C_ref = np.linalg.lstsq(x, d, rcond=None)[0].T
print("numpy reference coef\n", np.round(C_ref, 4))
lib = ps.PolynomialLibrary(degree=1, include_bias=False)
arr = ps.SINDy(feature_library=lib, optimizer=ps.STLSQ(threshold=0.1)).fit(x, t=t).coefficients()
print("ndarray input coef\n", np.round(arr, 4))
try:
    r = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1, include_bias=False), optimizer=ps.STLSQ(threshold=0.1)).fit(x.tolist(), t=t)
    print("nested list fit OK\n", np.round(r.coefficients(), 4)); crash = False
except Exception as e:
    print("nested list fit raises", type(e).__name__, ":", e); crash = True
# list of 2-D trajectories (documented multi-trajectory form) works:
r2 = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1, include_bias=False), optimizer=ps.STLSQ(threshold=0.1)).fit([x], t=[t])
print("[ndarray] (multi-trajectory form) coef\n", np.round(r2.coefficients(), 4))
print("VERDICT-CHECK:", "CONFIRMS" if crash and np.allclose(arr, C_ref, atol=1e-3) else "REFUTES")
