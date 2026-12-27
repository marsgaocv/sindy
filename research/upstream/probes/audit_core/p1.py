import warnings, pickle, traceback
import numpy as np
import pysindy as ps
from scipy.integrate import solve_ivp
from pysindy.utils import lorenz
warnings.simplefilter("ignore")
def run(name, f):
    try:
        r = f()
        print(f"[{name}] OK ->", r)
    except Exception as e:
        print(f"[{name}] {type(e).__name__}: {e}")

dt=0.002; t=np.arange(0,5,dt)
x=solve_ivp(lorenz,(t[0],t[-1]),[-8,8,27],t_eval=t,rtol=1e-10,atol=1e-10).y.T
m=ps.SINDy().fit(x,t=dt)

# P1 drop_nan_samples keeps partially-NaN rows
from pysindy.utils import AxesArray, drop_nan_samples
a=AxesArray(np.array([[1.,np.nan],[np.nan,np.nan],[3.,4.]]),{"ax_sample":0,"ax_coord":1})
b=AxesArray(np.ones((3,2)),{"ax_sample":0,"ax_coord":1})
run("P1 drop_nan partial", lambda: drop_nan_samples(a,b)[0].tolist())
xd=np.gradient(x,dt,axis=0); xd[10,0]=np.nan
run("P1b fit with partial-NaN x_dot", lambda: ps.SINDy().fit(x,t=dt,x_dot=xd).coefficients().shape)
run("P1c score with partial-NaN x_dot", lambda: m.score(x,t=dt,x_dot=xd))

# P6/P7 t types
run("P6 t=np.float32", lambda: ps.SINDy().fit(x,t=np.float32(dt)).complexity)
run("P6b t=np.float64", lambda: ps.SINDy().fit(x,t=np.float64(dt)).complexity)
run("P7 t=list", lambda: ps.SINDy().fit(x,t=list(t)).complexity)
run("P7b t=int 1", lambda: ps.SINDy().fit(x,t=1).complexity)
run("P7c t=None", lambda: ps.SINDy().fit(x,t=None).complexity)
run("P7d t=np.int64(1)", lambda: ps.SINDy().fit(x,t=np.int64(1)).complexity)
run("P7e t decreasing", lambda: ps.SINDy().fit(x,t=t[::-1]).complexity)
run("P7f t column (n,1)", lambda: ps.SINDy().fit(x,t=t[:,None]).complexity)

# P11 tuple / nested list inputs
run("P11 tuple of 2 trajs", lambda: ps.SINDy().fit((x[:1000],x[1000:]),t=dt).complexity)
run("P11b nested python list single traj", lambda: ps.SINDy().fit(x[:50].tolist(),t=dt).n_features_in_)
# P34 shared t array across ragged trajectories
run("P34 list x, single t array, equal len", lambda: ps.SINDy().fit([x[:1000],x[1000:2000]],t=t[:1000]).complexity)
run("P34b list x ragged, single t array", lambda: ps.SINDy().fit([x[:1000],x[1000:1500]],t=t[:1000]).complexity)
run("P34c list x ragged, list t", lambda: ps.SINDy().fit([x[:1000],x[1000:1500]],t=[t[:1000],t[:500]]).complexity)
run("P10 x array, t list-of-arrays", lambda: ps.SINDy().fit(x,t=[t]).complexity)
# 1-D x
run("P12 1-D x fit", lambda: ps.SINDy().fit(x[:,0],t=dt).n_features_in_)
run("P12b predict 1-D", lambda: type(ps.SINDy().fit(x[:,0],t=dt).predict(x[:5,0])).__name__)
run("P12c predict returns", lambda: type(m.predict(x[:5])).__name__)
# 3-D x for default library
run("P12d 3D x default lib", lambda: ps.SINDy().fit(np.stack([x[:500],x[500:1000]]),t=dt).complexity)
