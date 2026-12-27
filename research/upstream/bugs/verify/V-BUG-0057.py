"""Independent check for BUG-0057 (WeakPDELibrary resampling crash on numpy>=2).
Own logic: compute with plain NumPy, for each seed, whether any of the K uniformly sampled cell
centres contains < 2 grid points (the only path that executes the size=1 assignment). The claim
holds if construction fails exactly for those seeds, and succeeds otherwise; and if a plain
ndarray reproduces the same ValueError for `a[k, i] = rng.uniform(size=1)` (numpy semantics,
not a pysindy-specific artefact)."""
import numpy as np, pysindy as ps, sys
print("python", sys.version.split()[0], "numpy", np.__version__, "pysindy", ps.__file__)
a = np.zeros((2, 1))
try:
    a[0, 0] = np.ones(1); plain = "ok"
except ValueError as e:
    plain = f"ValueError: {e}"
print("plain ndarray size-1 assignment:", plain)
K = 100
agree = 0; tot = 0; crashes = 0; needed = 0
for N in (15, 20, 25, 41):
    t = np.linspace(0, 1, N); H = 1 / 20
    for seed in range(8):
        np.random.seed(seed)
        c = np.random.uniform(H, 1 - H, size=K)           # same first draw as the library
        cnt = np.array([np.sum((t > ci - H) & (t < ci + H)) for ci in c])
        need_resample = bool(np.any(cnt < 2))
        np.random.seed(seed)
        try:
            ps.WeakPDELibrary(spatiotemporal_grid=t, K=K); crashed = False
        except ValueError as e:
            crashed = "sequence" in str(e)
        tot += 1; agree += (crashed == need_resample); crashes += crashed; needed += need_resample
    print(f"N={N}: spacing={1/(N-1):.4f} vs cell width {2*H}")
print(f"seeds where resampling needed={needed}, crashes={crashes}, crash<->resample agreement {agree}/{tot}")
ok = crashes > 0 and agree == tot and plain != "ok"
print("VERDICT-CHECK:", "CONFIRMS" if ok else ("PARTIAL" if crashes else "REFUTES"))
