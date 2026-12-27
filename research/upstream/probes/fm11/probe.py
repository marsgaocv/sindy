import warnings; warnings.simplefilter("ignore")
import numpy as np, pysindy as ps, derivative
print("pysindy", ps.__file__)
rng=np.random.default_rng(0)
# O-6
t=np.linspace(0,1,50); u=rng.standard_normal((8,50,2))
m=ps.SINDy(feature_library=ps.PolynomialLibrary(1)).fit(u,t=t[1]-t[0])
print("O-6 predict shape", np.asarray(m.predict(u)).shape, "input", u.shape)
# O-10
x=rng.standard_normal((50,2))
try: ps.SINDy().fit(x,t=None,x_dot=x); print("O-10 t=None ok")
except Exception as e: print("O-10", type(e).__name__, e)
# O-7
print("O-7 derivative methods", sorted(derivative.methods.keys()) if hasattr(derivative,"methods") else dir(derivative))
try:
    d=ps.SINDyDerivative(kind="kernel", sigma=1, lmbd=.1, kernel="gaussian")(np.sin(t)[:,None], t); print("O-7 kernel ok", d.shape)
except Exception as e: print("O-7 kernel", type(e).__name__, e)
# O-5
try:
    lib=ps.WeakPDELibrary(spatiotemporal_grid=t,K=5)+ps.PolynomialLibrary()
    ps.SINDy(feature_library=lib).fit(np.sin(t)[:,None]*np.ones((1,2)),t=t)
    print("O-5 weak+strong ok")
except Exception as e: print("O-5", type(e).__name__, str(e)[:120])
try:
    lib=ps.PolynomialLibrary()+ps.WeakPDELibrary(spatiotemporal_grid=t,K=5)
    ps.SINDy(feature_library=lib).fit(np.sin(t)[:,None]*np.ones((1,2)),t=t)
    print("O-5 strong+weak ok")
except Exception as e: print("O-5 rev", type(e).__name__, str(e)[:120])
# E-1
try: ps.EnsembleOptimizer(ps.STLSQ())
except Exception as e: print("E-1", type(e).__name__, e)
# E-7
lib=ps.PolynomialLibrary(include_interaction=False, interaction_only=True); print("E-7 constructed ok")
try: lib.fit(x)
except Exception as e: print("E-7 fit", type(e).__name__)
