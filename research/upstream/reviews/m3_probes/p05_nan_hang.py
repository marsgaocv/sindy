"""simulate() hangs when the RHS turns NaN mid-trajectory with RK-family solvers:
scipy's RK step() loops forever on a NaN error norm, and the max_steps guard counts only
accepted steps. Usage: python p05_nan_hang.py METHOD"""
import sys, time, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
from sindy.simulate import simulate
warnings.filterwarnings("ignore")
method = sys.argv[1]
# x' = -sqrt(x) reaches x=0 at t=2 from x0=1, then sqrt(negative) -> NaN
t0 = time.time()
f = simulate(lambda t, x: -np.sqrt(x), [1.0], np.linspace(0, 4, 41), method=method,
             max_steps=10_000)
print(method, f.status, f"{time.time()-t0:.2f}s", flush=True)
