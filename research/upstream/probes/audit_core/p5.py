import warnings, time
import numpy as np
import pysindy as ps
warnings.simplefilter("ignore")
t=np.linspace(0,2*np.pi,400); dt=t[1]-t[0]
x2=np.stack([np.sin(t),np.cos(t)],axis=1)            # (400,2)
m=ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1))
print("axis before fit:", m.differentiation_method.axis)
m.fit(x2,t=dt); print("axis after 2-D fit:", m.differentiation_method.axis)
print(" coefs 2-D:\n", np.round(m.coefficients(),3))
# 3-D (n_spatial=5, n_time, n_coord) with identical copies in space
x3=np.broadcast_to(x2,(5,400,2)).copy()
m.fit(x3,t=dt); print("coefs after 3-D refit with same instance:\n", np.round(m.coefficients(),3))
m2=ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(x3,t=dt)
print("coefs 3-D fresh instance:\n", np.round(m2.coefficients(),3))
# irregular t with SpectralDerivative
rng=np.random.default_rng(0)
tn=np.sort(rng.uniform(0,2*np.pi,400)); xn=np.sin(tn)[:,None]
fd=ps.FiniteDifference()(xn,tn); sp=ps.SpectralDerivative()(xn,tn)
mask=~np.isnan(fd[:,0])
print("irregular t: FD max err", np.nanmax(np.abs(fd[:,0]-np.cos(tn))), " Spectral max err", np.max(np.abs(sp[:,0]-np.cos(tn))))
# score uses raw x for prediction even when diff method smooths
rng=np.random.default_rng(1); xnoisy=x2+0.05*rng.normal(size=x2.shape)
sf=ps.SmoothedFiniteDifference()
ms=ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1),differentiation_method=sf).fit(xnoisy,t=dt)
print("score smoothed model on training data:", ms.score(xnoisy,t=dt))
# uniform array t vs scalar t timing for FD
big=np.tile(x2,(50,1)); tb=np.arange(len(big))*dt
t0=time.perf_counter(); ps.FiniteDifference(axis=0)(big,dt); a=time.perf_counter()-t0
t0=time.perf_counter(); ps.FiniteDifference(axis=0)(big,tb); b=time.perf_counter()-t0
print(f"FD scalar dt {a*1e3:.2f} ms vs uniform array t {b*1e3:.2f} ms (n={len(big)})")
