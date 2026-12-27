import sys, warnings, time
sys.path.insert(0, "/tmp/claude-1038/s/872701439633/scratchpad/audit_core/master")
import numpy as np, pysindy as ps
warnings.simplefilter("ignore")
t=np.linspace(0,2*np.pi,400); dt=t[1]-t[0]
x2=np.stack([np.sin(t),np.cos(t)],axis=1)
big=np.tile(x2,(50,1))
for _ in range(2):
    t0=time.perf_counter(); ps.FiniteDifference(axis=0)(big,dt); a=time.perf_counter()-t0
print(f"master FD scalar dt n=20000: {a*1e3:.2f} ms")
m=ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)); m.fit(x2,t=dt); print("master axis after fit", m.differentiation_method.axis)
x3=np.broadcast_to(x2,(5,400,2)).copy(); m.fit(x3,t=dt); print("master refit 3-D coefs\n", np.round(m.coefficients(),3))
mb=ps.SINDy().fit(big, t=dt)
m0=ps.SINDy(optimizer=ps.STLSQ(threshold=0))
from pysindy.utils import AxesArray
import pickle
try:
    a=AxesArray(np.ones((3,2)),{"ax_time":0,"ax_coord":1}); print(pickle.loads(pickle.dumps(a)).axes)
except Exception as e: print("master pickle AxesArray", type(e).__name__, e)
from pysindy.utils import drop_nan_samples
