"""V-BUG-0007: FD(is_uniform=True) on non-uniform t silently uses t[1]-t[0]."""
import warnings, numpy as np, pysindy as ps
print("pysindy", ps.__file__)
rng = np.random.default_rng(3)
t = np.sort(np.concatenate([[0.0], rng.uniform(0, 5, 199)]))  # jittered non-uniform
x = np.sin(t)[:, None]
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    a = ps.FiniteDifference(is_uniform=True)(x, t)[:, 0]
b = ps.FiniteDifference()(x, t)[:, 0]
ea = np.nanmax(np.abs(a - np.cos(t))); eb = np.nanmax(np.abs(b - np.cos(t)))
print(f"is_uniform=True err {ea:.3g} (warnings {len(w)}); default err {eb:.3g}")
print("docstring:", "although a N-dim" in ps.FiniteDifference.__doc__)
print("VERDICT-CHECK:", "CONFIRMS" if ea > 100 * eb and not w else "REFUTES")
