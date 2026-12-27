"""M-1 fix side effect: which solve path do STLSQ blocks take on benchmark-like libraries now
(RANK_CERT=1e-8 => cond(Θ_S) <= 1e4 for Cholesky), and the STLSQ fit time vs the pre-fix gate.
Usage: python p13_gate_mix.py OLD_SRC_DIR  (OLD_SRC_DIR holds the bf65c3a copy of src/)"""
import sys, time, importlib, collections
import numpy as np
from scipy.integrate import solve_ivp
old_src = sys.argv[1]

def load(src):
    for k in [k for k in sys.modules if k == "sindy" or k.startswith("sindy.")]:
        del sys.modules[k]
    sys.path.insert(0, src)
    mod = importlib.import_module("sindy")
    sys.path.pop(0)
    return mod

def lorenz(t, x):
    return [10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]]

rng = np.random.default_rng(0)
data = {}
for N in (2000, 20000):
    t = np.arange(N) * 0.002
    X = solve_ivp(lorenz, (0, t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-10, atol=1e-10).y.T
    data[N] = X + 0.01 * rng.standard_normal(X.shape)
for label, src in (("new", "/home/mars/sindy/src"), ("old", old_src)):
    sindy = load(src)
    for N, X in data.items():
        for deg in (2, 3, 4):
            lib = sindy.Polynomial(deg)
            theta = lib.transform(X); y = sindy.finite_difference(X, 0.002)
            meth = collections.Counter()
            orig = sindy.optimizers._solve_block
            def spy(*a, **k):
                r = orig(*a, **k); meth[r[3]] += 1; return r
            sindy.optimizers._solve_block = spy
            res = sindy.STLSQ(threshold=0.1).fit(theta, y)
            sindy.optimizers._solve_block = orig
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); r2 = sindy.STLSQ(threshold=0.1).fit(theta, y); ts.append(time.perf_counter() - t0)
            print(f"{label} N={N} deg={deg} P={theta.shape[1]} cond(Θ)={np.linalg.cond(theta):.2e} "
                  f"blocks={dict(meth)} fit={1e3*np.median(ts):.2f} ms support={int(r2.support.sum())}")
