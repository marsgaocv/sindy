import warnings, traceback
warnings.simplefilter("ignore")
import numpy as np
import pysindy as ps
from pysindy.feature_library import *
from pysindy.differentiation import *
def run(name, f):
    print(f"=== {name}")
    try:
        r = f()
        if r is not None: print(r)
    except Exception as e:
        print("EXC", type(e).__name__, str(e)[:200])

rng = np.random.default_rng(0)
x = rng.standard_normal((50, 3))

# B1 GeneralizedLibrary tensored names with input_features=None
def b1():
    lib = GeneralizedLibrary([PolynomialLibrary(degree=1, include_bias=False), FourierLibrary()], tensor_array=[[1,1]])
    lib.fit(x)
    return lib.get_feature_names()[-4:]
run("B1 generalized tensored default names", b1)

# B2 exclude_libraries n_output_features_ mismatch
def b2():
    lib = GeneralizedLibrary([PolynomialLibrary(degree=1, include_bias=False), FourierLibrary()], tensor_array=[[1,1]], exclude_libraries=[0,1])
    lib.fit(x)
    out = lib.transform(x)
    return f"n_output_features_={lib.n_output_features_} transform cols={out.shape[1]} names={len(lib.get_feature_names())}"
run("B2 exclude_libraries count", b2)
def b2b():
    lib = ParameterizedLibrary(num_features=2, num_parameters=1)
    lib.fit(x)
    out = lib.transform(x)
    return f"Parameterized: n_output_features_={lib.n_output_features_} transform cols={out.shape[1]} names={len(lib.get_feature_names())}"
run("B2b ParameterizedLibrary count", b2b)

# B3 weak/nonweak mixing check dead
def b3():
    t = np.linspace(0,1,50)
    w = WeakPDELibrary(spatiotemporal_grid=t, K=10)
    g = GeneralizedLibrary([w, PolynomialLibrary()])
    return "constructed without error (mixing check did not fire)"
run("B3 weak+nonweak Generalized", b3)

# B4 PDELibrary implicit_terms names
def b4():
    t = np.linspace(0,1,20); xs = np.linspace(0,1,10)
    lib = PDELibrary(function_library=PolynomialLibrary(degree=1, include_bias=False), derivative_order=1, spatial_grid=xs, temporal_grid=t, implicit_terms=True)
    u = rng.standard_normal((10,20,1))
    lib.fit(u)
    return lib.get_feature_names()
run("B4 PDELibrary implicit names", b4)

# B5 WeakPDELibrary user multiindices / set_params / clone
def b5():
    t = np.linspace(0,1,50); 
    return WeakPDELibrary(spatiotemporal_grid=t, K=5, multiindices=[[1]])
run("B5a Weak user multiindices", b5)
def b5b():
    from sklearn.base import clone
    xs = np.linspace(0,1,30); t = np.linspace(0,1,40)
    X,T = np.meshgrid(xs,t,indexing='ij'); g = np.stack([X,T],-1)
    w = WeakPDELibrary(spatiotemporal_grid=g, derivative_order=2, K=5)
    print("multiindices type after init:", type(w.multiindices))
    w2 = clone(w)
    return "clone ok"
run("B5b Weak clone", b5b)
def b5c():
    t = np.linspace(0,1,50)
    w = WeakPDELibrary(spatiotemporal_grid=t, K=5)
    w.set_params(K=7)
    return f"set_params ok K={w.K}"
run("B5c Weak set_params", b5c)
def b5d():
    t = np.linspace(0,1,50)
    np.random.seed(0); w1 = WeakPDELibrary(spatiotemporal_grid=t, K=3)
    np.random.seed(1); w2 = WeakPDELibrary(spatiotemporal_grid=t, K=3)
    return f"inds_k first idx: {[i[0][0] for i in w1.inds_k]} vs {[i[0][0] for i in w2.inds_k]} (global RNG)"
run("B5d Weak RNG", b5d)

# B6 Weak p=0 -> zero target
def b6():
    t = np.linspace(0,1,200)
    w = WeakPDELibrary(spatiotemporal_grid=t, K=5, p=0)
    u = np.sin(t)[:,None]
    return w.convert_u_dot_integral(u).ravel()
run("B6 Weak p=0 target", b6)

# B7 SINDyPI names reversed
def b7():
    t = np.linspace(0,1,50)
    lib = SINDyPILibrary(library_functions=[lambda a: a], x_dot_library_functions=[lambda a: a, lambda a: a**2],
            function_names=[lambda s: s, lambda s: s, lambda s: s+"^2"], t=t)
    lib.fit(x[:, :1])
    xp = lib.transform(x[:, :1]); names = lib.get_feature_names()
    return names
run("B7 SINDyPI x_dot names", b7)
def b7b():
    t = np.linspace(0,1,50)
    lib = SINDyPILibrary(library_functions=[lambda a: a], t=t)
    lib.fit(x); return lib.n_output_features_
run("B7b SINDyPI x-only no names", b7b)
def b7c():
    t = np.linspace(0,1,50)
    lib = SINDyPILibrary(x_dot_library_functions=[lambda a: a], t=t, function_names=[lambda s: s])
    lib.fit(x); return lib.n_output_features_
run("B7c SINDyPI x_dot-only", b7c)

# B8 Spectral complex and int
def b8():
    n=32; t = np.arange(n)*2*np.pi/n
    z = np.exp(1j*t)[:,None]
    d = SpectralDerivative()._differentiate(z, t)
    return f"dtype={d.dtype}, max|d - i z|={np.max(np.abs(d - 1j*z)):.3e}"
run("B8a Spectral complex input", b8)
def b8b():
    n=32; t = np.arange(n, dtype=float)
    xi = (10*np.sin(2*np.pi*t/n)).astype(int)[:,None]
    d = SpectralDerivative()._differentiate(xi, t)
    return f"dtype={d.dtype} first={d[:4].ravel()}"
run("B8b Spectral int input", b8b)
def b8c():
    t = np.sort(rng.uniform(0, 2*np.pi, 64)); t[0]=0
    d = SpectralDerivative()._differentiate(np.sin(t)[:,None], t)
    return f"nonuniform t, no warning; max err={np.max(np.abs(d.ravel()-np.cos(t))):.3e}"
run("B8c Spectral nonuniform", b8c)

# B9 SmoothedFD axis forced and shared dict
def b9():
    a = SmoothedFiniteDifference(axis=1)
    b = SmoothedFiniteDifference()
    b.smoother_kws["window_length"] = 5
    c = SmoothedFiniteDifference()
    return f"a.axis={a.axis} a.smoother_kws={a.smoother_kws}; c.window_length={c.smoother_kws['window_length']} (shared default dict: {a.smoother_kws is c.smoother_kws})"
run("B9 SmoothedFD axis/default dict", b9)

# B10 SINDyDerivative
def b10():
    return SINDyDerivative()._differentiate(x, 0.1)
run("B10a SINDyDerivative no kind", b10)
def b10b():
    s = SINDyDerivative(kind="finite_difference", k=1)
    s.set_params(save_smooth=False); return "ok"
run("B10b SINDyDerivative set_params(save_smooth)", b10b)

# B11 FD periodic odd order
def b11():
    n=64; t=np.arange(n)*2*np.pi/n
    out={}
    for order in [1,2,3,4]:
        try:
            d = FiniteDifference(order=order, periodic=True)._differentiate(np.sin(t)[:,None], t)
            out[order]=(int(np.isnan(d).sum()), float(np.nanmax(np.abs(d.ravel()-np.cos(t)))))
        except Exception as e:
            out[order]=("EXC", type(e).__name__, str(e)[:80])
    return out
run("B11 FD periodic orders (nan count, max err)", b11)
def b11b():
    n=64; dt=2*np.pi/n; t=np.arange(n)*dt
    out={}
    for order in [2,4]:
        d = FiniteDifference(order=order, periodic=True)._differentiate(np.sin(t)[:,None], dt)
        out[order]=(int(np.isnan(d).sum()), float(np.nanmax(np.abs(d.ravel()-np.cos(t)))))
    return out
run("B11b FD periodic scalar dt", b11b)

# B12 FD axis mutation
def b12():
    fd = FiniteDifference(axis=-1)
    fd._differentiate(rng.standard_normal((5,20)), 0.1)
    a1 = fd.axis
    try:
        fd._differentiate(rng.standard_normal((4,5,20)), 0.1)
    except Exception as e:
        return f"axis after first call={a1}; second call EXC {e}"
    return f"axis after first call={a1}; after second={fd.axis} (expected -1 i.e. 2)"
run("B12 FD negative axis mutated", b12)

# B13 FD integer input
def b13():
    t=np.arange(10.)
    return FiniteDifference()._differentiate(np.arange(10)[:,None]**2, t).ravel()
run("B13 FD int input", b13)
