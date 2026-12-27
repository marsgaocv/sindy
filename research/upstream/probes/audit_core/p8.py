import warnings, numpy as np, pysindy as ps
from sklearn.metrics import r2_score
warnings.simplefilter("ignore")
t=np.linspace(0,2*np.pi,400); dt=t[1]-t[0]
x2=np.stack([np.sin(t),np.cos(t)],axis=1)
rng=np.random.default_rng(1); xn=x2+0.05*rng.normal(size=x2.shape)
sf=ps.SmoothedFiniteDifference()
ms=ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1),differentiation_method=sf).fit(xn,t=dt)
xd=sf(xn,dt); xs=sf.smoothed_x_
print("model.score (predict on RAW x):", round(ms.score(xn,t=dt),4))
print("r2 with predict on SMOOTHED x :", round(r2_score(xd, ms.predict(xs)),4))
print("coefs", np.round(ms.coefficients(),3).tolist())
