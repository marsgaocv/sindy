import warnings; warnings.simplefilter("ignore")
import numpy as np, time
from sklearn.base import clone
from pysindy.feature_library import *
from pysindy.differentiation import FiniteDifference
rng = np.random.default_rng(0)
def run(name, f):
    print(f"=== {name}")
    try:
        r = f()
        if r is not None: print(r)
    except Exception as e:
        print("EXC", type(e).__name__, str(e)[:200])

# Poly: ordering and names, include_interaction False, interaction_only
def p1():
    x = rng.standard_normal((5,2))
    for kw in [dict(), dict(include_interaction=False), dict(interaction_only=True, degree=3), dict(degree=0), dict(degree=0, include_bias=False)]:
        lib = PolynomialLibrary(**kw).fit(x)
        print(kw, lib.get_feature_names(), lib.transform(x).shape)
run("P1 polynomial orderings", p1)
def p2():
    import scipy.sparse as sp
    x = rng.standard_normal((5,2)); xs = sp.csr_matrix(x)
    lib = PolynomialLibrary(degree=2).fit(x)
    a = lib.transform(x); b = lib.transform(xs)
    return f"sparse type={type(b).__name__}, max diff={np.max(np.abs(np.asarray(b.todense())-a)):.1e}"
run("P2 polynomial sparse", p2)
# Poly on PDE-shaped data
def p3():
    u = rng.standard_normal((4,6,2))
    lib = PolynomialLibrary(degree=2).fit(u); out=lib.transform(u)
    return f"shape {out.shape}"
run("P3 poly on (x,t,coord)", p3)
# PDE mixed term names vs values
def p4():
    xs = np.linspace(0, 2*np.pi, 64, endpoint=False); t = np.linspace(0,1,5)
    X = xs[:,None]*np.ones((1,5))
    u = np.stack([np.sin(X), np.cos(X)], -1)
    lib = PDELibrary(function_library=PolynomialLibrary(degree=1,include_bias=False), derivative_order=1, spatial_grid=xs, include_bias=True).fit(u)
    out = lib.transform(u); names = lib.get_feature_names()
    # check name 'x1x0_1' should be cos(x)*cos(x) (x1 * d x0/dx)
    i = names.index("x1x0_1"); j = names.index("x0x1_1")
    ok1 = np.allclose(out[10:-10, 2, i], (np.cos(X)*np.cos(X))[10:-10,2], atol=1e-2)
    ok2 = np.allclose(out[10:-10, 2, j], (np.sin(X)*-np.sin(X))[10:-10,2], atol=1e-2)
    return f"names={names}; x1x0_1 matches cos*cos: {ok1}; x0x1_1 matches sin*(-sin): {ok2}"
run("P4 PDE names/values", p4)
def p5():
    xs = np.linspace(0,1,10)
    lib = PDELibrary(derivative_order=1, spatial_grid=xs)
    c = clone(lib); return "clone ok"
run("P5 PDE clone", p5)
# Tensored names vs values
def p6():
    x = rng.standard_normal((5,2))
    lib = (PolynomialLibrary(degree=1, include_bias=False) * FourierLibrary()).fit(x)
    n = lib.get_feature_names(); v = lib.transform(x)
    k = n.index("x1 cos(1 x0)")
    return f"{n}; check={np.allclose(v[:,k], x[:,1]*np.cos(x[:,0]))}"
run("P6 tensored names/values", p6)
# Concat via +
def p7():
    x = rng.standard_normal((5,2))
    lib = (PolynomialLibrary(degree=1) + FourierLibrary()).fit(x)
    return lib.get_feature_names()
run("P7 concat names", p7)
# Custom lib: lambda with default args / numpy ufunc
def p8():
    x = rng.standard_normal((5,2))
    lib = CustomLibrary([np.sin]).fit(x)
    return lib.get_feature_names()
run("P8 CustomLibrary numpy ufunc (no __code__)", p8)
def p9():
    x = rng.standard_normal((5,3))
    lib = CustomLibrary([lambda a,b: a*b], interaction_only=False).fit(x)
    return lib.get_feature_names()
run("P9 CustomLibrary interaction_only=False", p9)
# Weak library longer trajectory than grid
def p10():
    t = np.linspace(0,1,100)
    w = WeakPDELibrary(function_library=PolynomialLibrary(degree=1, include_bias=False), spatiotemporal_grid=t, K=10).fit(np.zeros((100,1)))
    u_long = np.sin(np.linspace(0,2,200))[:,None]
    out = w.transform(u_long)
    return f"accepted trajectory of length 200 vs grid 100 silently: out shape {out.shape}"
run("P10 Weak mismatched trajectory", p10)
# Generalized inputs_per_library names
def p11():
    x = rng.standard_normal((5,3))
    lib = GeneralizedLibrary([PolynomialLibrary(degree=1, include_bias=False), FourierLibrary()], inputs_per_library=[[0],[1,2]]).fit(x)
    return lib.get_feature_names(["a","b","c"])
run("P11 generalized inputs_per_library", p11)
