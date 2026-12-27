"""simulate() when rhs(x0) is not finite (e.g. a Custom 1/x or log term at x0): does it return
a status, raise, or hang?  Usage: python p06_nan_x0.py METHOD {nan|inf}"""
import sys, time, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
from sindy.simulate import simulate
warnings.filterwarnings("ignore")
method, kind = sys.argv[1], sys.argv[2]
rhs = (lambda t, x: np.log(x)) if kind == "nan" else (lambda t, x: 1.0 / x)
x0 = [-1.0] if kind == "nan" else [0.0]
t0 = time.time()
f = simulate(rhs, x0, np.linspace(0, 1, 11), method=method, max_steps=1000)
print(method, kind, f.status, f"{time.time()-t0:.2f}s", flush=True)
