import warnings; warnings.simplefilter("ignore")
import numpy as np, time, tracemalloc
from pysindy.feature_library import *
from pysindy.differentiation import FiniteDifference
from sklearn.preprocessing import PolynomialFeatures
def tm(fn, rep=3):
    best=1e9
    for _ in range(rep):
        t0=time.perf_counter(); fn(); best=min(best, time.perf_counter()-t0)
    return best
rng = np.random.default_rng(0)
print("PolynomialLibrary.transform (best of 3) vs sklearn PolynomialFeatures vs raw incremental numpy")
def incremental(x, deg):
    # build degree-by-degree reusing previous degree columns (combinations_with_replacement order)
    n = x.shape[1]; cols=[np.ones(len(x))]; prev=[(np.ones(len(x)), 0)]
    out=[np.ones((len(x),1))]
    last = [ (x[:,i:i+1], i) for i in range(n)]
    out.append(x)
    for d in range(2, deg+1):
        new=[]
        for col, start in last:
            blk = col * x[:, start:]
            for j in range(start, n): new.append((blk[:, j-start:j-start+1], j))
        out.append(np.hstack([c for c,_ in new])); last=new
    return np.hstack(out)
for N, n, deg in [(10000,3,2),(10000,3,5),(10000,10,3),(100000,10,3),(10000,20,4),(1000,50,3)]:
    x = rng.standard_normal((N,n))
    lib = PolynomialLibrary(degree=deg).fit(x); nout = lib.n_output_features_
    a = tm(lambda: lib.transform(x)); 
    sk = PolynomialFeatures(degree=deg).fit(x); b = tm(lambda: sk.transform(x))
    c = tm(lambda: incremental(x, deg))
    ok = np.allclose(incremental(x,deg), lib.transform(x))
    print(f" N={N} n={n} deg={deg} n_out={nout}: pysindy {a*1e3:.1f} ms, sklearn {b*1e3:.1f} ms, incremental {c*1e3:.1f} ms (match={ok})")
print("\nFiniteDifference d=1 order=2, x shape (N, 10)")
for N in [10**4, 10**5, 10**6]:
    t = np.linspace(0,1,N); x = rng.standard_normal((N,10))
    a = tm(lambda: FiniteDifference()._differentiate(x, t[1]-t[0]))
    b = tm(lambda: FiniteDifference()._differentiate(x, t))
    c = tm(lambda: np.gradient(x, t, axis=0, edge_order=2))
    tracemalloc.start(); FiniteDifference()._differentiate(x, t); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    print(f" N={N}: uniform(dt) {a*1e3:.1f} ms, array-t {b*1e3:.1f} ms (peak alloc {peak/2**20:.0f} MiB, x={x.nbytes/2**20:.0f} MiB), np.gradient(t) {c*1e3:.1f} ms")
print("\nPDELibrary (1D space, degree 2, derivative_order 3) transform, u shape (Nx, Nt, 2)")
for Nx, Nt in [(128,128),(256,512)]:
    xs = np.linspace(0,1,Nx); u = rng.standard_normal((Nx,Nt,2))
    lib = PDELibrary(function_library=PolynomialLibrary(degree=2,include_bias=False), derivative_order=3, spatial_grid=xs).fit(u)
    a = tm(lambda: lib.transform(u), rep=2)
    print(f" Nx={Nx} Nt={Nt}: n_out={lib.n_output_features_} {a*1e3:.0f} ms")
print("\nWeakPDELibrary construction (weights) and transform, 2D (x,t) grid, derivative_order=2, degree 2")
for Ng, K in [(64,100),(128,100),(128,400),(256,100)]:
    xs = np.linspace(0,1,Ng); ts = np.linspace(0,1,Ng); X,T = np.meshgrid(xs,ts,indexing='ij'); G=np.stack([X,T],-1)
    u = rng.standard_normal((Ng,Ng,1))
    t0=time.perf_counter(); w = WeakPDELibrary(function_library=PolynomialLibrary(degree=2,include_bias=False), derivative_order=2, spatiotemporal_grid=G, K=K); a=time.perf_counter()-t0
    w.fit(u)
    t0=time.perf_counter(); w.transform(u); b=time.perf_counter()-t0
    t0=time.perf_counter(); w.convert_u_dot_integral(u); c=time.perf_counter()-t0
    print(f" grid {Ng}x{Ng} K={K}: init {a*1e3:.0f} ms, transform {b*1e3:.0f} ms, target {c*1e3:.1f} ms, n_out={w.n_output_features_}")
print("\nWeakPDELibrary 1D time-only, N=10000, K=200, degree 3, 3 features")
t = np.linspace(0,10,10000); x = rng.standard_normal((10000,3))
t0=time.perf_counter(); w = WeakPDELibrary(spatiotemporal_grid=t, K=200); a=time.perf_counter()-t0
w.fit(x); t0=time.perf_counter(); w.transform(x); b=time.perf_counter()-t0
print(f" init {a*1e3:.0f} ms, transform {b*1e3:.0f} ms")
