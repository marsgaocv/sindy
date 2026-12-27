"""WeakPDELibrary accepts p=0 and silently returns an all-zero weak time-derivative target (LD-C10)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0060", "WeakPDELibrary(p=0) gives a zero weak target without error")
t = np.linspace(0, 1, 100)
u = np.sin(t)[:, None]
np.random.seed(0)
lib, exc, _ = call(ps.WeakPDELibrary, spatiotemporal_grid=t, K=5, p=0)
if exc is not None:
    print("construction:", fmt_exc(exc)); result(False, "p=0 rejected")
tgt = np.asarray(lib.convert_u_dot_integral(u))
H = (t[-1] - t[0]) / 20
# Independent: with phi == 1 (p=0) the weak target integral of u_t over a cell [c-H, c+H] equals
# sin(c+H) - sin(c-H) = 2 sin(H) cos(c) >= 2 sin(H) cos(1) on [0, 1]; integration by parts needs
# phi to vanish at the cell boundary, i.e. p >= 1.
print(f"p=0 accepted; weak target = {tgt.ravel()}")
print(f"independent: |integral of u_t over any cell| >= 2 sin(H) cos(1) = {2*np.sin(H)*np.cos(1):.4f}")
result(np.all(tgt == 0.0))
