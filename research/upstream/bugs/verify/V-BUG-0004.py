"""V-BUG-0004: SR3 max_iter<10 -> q % (max_iter//10.0) = q % 0.0."""
import numpy as np, pysindy as ps
print("pysindy", ps.__file__)
rng = np.random.default_rng(1); X = rng.standard_normal((50, 4)); y = X @ np.array([1.0, 0, -2, 0.5]) + 0.1*rng.standard_normal(50)
res = {}
for mi in [1, 5, 9, 10]:
    try:
        ps.SR3(max_iter=mi, tol=1e-30).fit(X, y); res[mi] = "ok"
    except Exception as e:
        res[mi] = type(e).__name__ + ": " + str(e)
print(res)
print("python itself:", end=" ")
try: 3 % (5 // 10.0)
except ZeroDivisionError as e: print("ZeroDivisionError", e)
print("VERDICT-CHECK:", "CONFIRMS" if "ZeroDivision" in res[5] and res[10] == "ok" else "REFUTES")
