"""WeakPDELibrary cell resampling raises on numpy>=2 for coarse grids (LD-C6)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0057", "WeakPDELibrary resampling raises ValueError on coarse grids")
print("numpy", np.__version__)
fails = {}
last = None
for N in (10, 15, 20, 25):
    nf = 0
    for seed in range(10):
        np.random.seed(seed)
        _, exc, _ = call(ps.WeakPDELibrary, spatiotemporal_grid=np.linspace(0, 1, N), K=100)
        if exc is not None:
            nf += 1; last = exc
    fails[N] = nf
    print(f"N={N}: {nf}/10 seeds fail" + (f" ({fmt_exc(last)[:90]})" if nf else ""))
# Independent: with default H = L/20 a cell of width 2H = 0.1 holds >= 2 points of a grid with spacing
# 1/(N-1) only when such placement exists; a valid library is still constructible by resampling.
print("independent expectation: construction either succeeds or raises a clear parameter error, "
      "never 'setting an array element with a sequence'")
result(any(v > 0 for v in fails.values()) and "sequence" in str(last))
