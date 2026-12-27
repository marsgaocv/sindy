import warnings; warnings.simplefilter("ignore")
import numpy as np
from pysindy.feature_library import PDELibrary, PolynomialLibrary
from pysindy.differentiation import SpectralDerivative, SINDyDerivative, FiniteDifference
N=64; xs = np.arange(N)*2*np.pi/N; u = (np.sin(xs)[:,None]*np.ones((1,4)))[...,None]
for name, dm, kw in [("FD", FiniteDifference, {}), ("FD periodic", FiniteDifference, {"periodic": True}), ("FD order4", FiniteDifference, {"order": 4}), ("Spectral", SpectralDerivative, {}), ("SINDyDerivative", SINDyDerivative, {"kind":"spectral"})]:
    try:
        lib = PDELibrary(function_library=PolynomialLibrary(degree=1, include_bias=False), derivative_order=2, spatial_grid=xs, differentiation_method=dm, diff_kwargs=kw).fit(u)
        F = lib.transform(u); n = lib.get_feature_names()
        e1 = np.max(np.abs(F[:,0,n.index("x0_1")] - np.cos(xs))); e2 = np.max(np.abs(F[:,0,n.index("x0_11")] + np.sin(xs)))
        print(f"{name}: u_x max err {e1:.2e}, u_xx max err {e2:.2e}")
    except Exception as e: print(f"{name}: EXC {type(e).__name__} {str(e)[:120]}")
# nonuniform spatial grid
xs2 = np.linspace(0,1,80)**1.5; u2 = (np.sin(3*xs2)[:,None]*np.ones((1,4)))[...,None]
lib = PDELibrary(function_library=PolynomialLibrary(degree=1, include_bias=False), derivative_order=1, spatial_grid=xs2).fit(u2)
F = lib.transform(u2); print(f"nonuniform spatial grid: u_x max err {np.max(np.abs(F[:,0,1]-3*np.cos(3*xs2))):.2e}")
# 2D spatial grid, mixed derivative
nx=40; x1=np.linspace(0,1,nx); x2=np.linspace(0,2,nx+5); X1,X2=np.meshgrid(x1,x2,indexing='ij'); G=np.stack([X1,X2],-1)
U=(np.sin(2*X1)*np.cos(X2))[:,:,None,None]*np.ones((1,1,3,1))
lib = PDELibrary(function_library=PolynomialLibrary(degree=1, include_bias=False), derivative_order=2, spatial_grid=G).fit(U)
F=lib.transform(U); n=lib.get_feature_names(); print("2D names", n)
ex = -2*np.cos(2*X1)*np.sin(X2)
print(f"2D u_12 interior max err {np.max(np.abs(F[1:-1,1:-1,0,n.index('x0_12')]-ex[1:-1,1:-1])):.2e}")
