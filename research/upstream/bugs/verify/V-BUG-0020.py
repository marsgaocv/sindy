"""V-BUG-0020: STLSQ suppresses LinAlgWarning. Independent: numpy condition numbers, and SciPy's own
solve(assume_a='pos') on the ridge normal matrix (does SciPy itself consider it ill-conditioned?)."""
import numpy as np, warnings, scipy.linalg as sl, pysindy as ps
print("pysindy", ps.__file__)
t = np.linspace(1, 3, 200)
Th = np.vander(t, 9, increasing=True)
y = np.sin(t)[:, None]
alpha = 1e-8
A = Th.T @ Th + alpha * np.eye(Th.shape[1])
print(f"cond(Theta)={np.linalg.cond(Th):.2e} cond(A)={np.linalg.cond(A):.2e} 1/eps={1/np.finfo(float).eps:.2e}")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    try: sl.solve(A, Th.T @ y, assume_a="pos")
    except Exception as e: print("scipy solve error", e)
scipy_warns = any(issubclass(x.category, sl.LinAlgWarning) for x in w)
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); o = ps.STLSQ(threshold=0.0, alpha=alpha).fit(Th, y)
stlsq_warns = [x.category.__name__ for x in w]
print("scipy solve warns:", scipy_warns, "| STLSQ warnings:", stlsq_warns, "| alpha after fit:", o.alpha)
print("VERDICT-CHECK:", "CONFIRMS" if scipy_warns and "LinAlgWarning" not in stlsq_warns else "REFUTES")
