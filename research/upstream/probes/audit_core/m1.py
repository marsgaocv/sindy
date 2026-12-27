import sys, warnings
sys.path.insert(0, "/tmp/claude-1038/s/872701439633/scratchpad/audit_core/master")
import numpy as np
import pysindy as ps
print("using", ps.__file__)
from scipy.integrate import solve_ivp
from pysindy.utils import lorenz
warnings.simplefilter("ignore")
def run(name, f):
    try: print(f"[{name}] OK ->", f())
    except Exception as e: print(f"[{name}] {type(e).__name__}: {str(e)[:160]}")
dt=0.002; t=np.arange(0,5,dt)
x=solve_ivp(lorenz,(t[0],t[-1]),[-8,8,27],t_eval=t,rtol=1e-10,atol=1e-10).y.T
run("M0 fit scalar dt", lambda: ps.SINDy().fit(x,t=dt).complexity)
run("M0b fit t array", lambda: ps.SINDy().fit(x,t=t).complexity)
# arange float length
bad=[n for n in range(2,3000) if len(np.arange(0,0.1*n,0.1))!=n]
print("M1 n where len(arange(0,0.1*n,0.1))!=n (first 10):", bad[:10], "count", len(bad))
run("M1b fit n=3 dt=0.1", lambda: ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(x[:3],t=0.1).complexity)
nb=bad[-1] if bad else None
run(f"M1c fit n={nb} dt=0.1", lambda: ps.SINDy().fit(x[:nb],t=0.1).complexity)
run("M2 multi-traj list, scalar dt", lambda: ps.SINDy().fit([x[:1000],x[1000:2000]],t=dt).complexity)
run("M2b multi-traj list, list of t", lambda: ps.SINDy().fit([x[:1000],x[1000:2000]],t=[t[:1000],t[:1000]]).complexity)
run("M2c multi-traj list, single shared t array", lambda: ps.SINDy().fit([x[:1000],x[1000:2000]],t=t[:1000]).complexity)
xm=np.zeros(100); xm[0]=0.5
for i in range(1,100): xm[i]=3.6*xm[i-1]*(1-xm[i-1])
run("M5 DiscreteSINDy.fit(x, t=1) (v2.1.0 signature)", lambda: ps.DiscreteSINDy().fit(xm,t=1).complexity)
run("M5b DiscreteSINDy.fit(x)", lambda: ps.DiscreteSINDy().fit(xm).complexity)
run("M5c DiscreteSINDy.fit(xm, 1) positional -> x_next=1", lambda: ps.DiscreteSINDy().fit(xm,1).complexity)
m=ps.SINDy().fit(x,t=dt)
run("M6 predict shape", lambda: m.predict(x[:5]).shape)
run("M6b score", lambda: m.score(x,t=dt))
run("M6c feature_names attr", lambda: (hasattr(m,"feature_names"), m.feature_names_))
w=np.ones(len(x))
run("M7 sample_weight 1-D", lambda: ps.SINDy().fit(x,t=dt,sample_weight=w).complexity)
run("M7b sample_weight (n,1)", lambda: ps.SINDy().fit(x,t=dt,sample_weight=w[:,None]).complexity)
# Weak
def weak_ode():
    st=t[:,None]
    mw=ps.WeakSINDy(n_subdomains=50).fit(x, st)
    mw.print(); return mw.coefficients().shape
run("M8 WeakSINDy ODE", weak_ode)
def weak_u():
    st=t[:,None]; u=np.sin(t)[:,None]
    mw=ps.WeakSINDy(n_subdomains=50).fit(x, st, u=u)
    return mw.n_control_features_, mw.n_features_in_, mw.coefficients().shape, mw.get_feature_names()[:5]
run("M8b WeakSINDy with u", weak_u)
def weak_sp():
    mw=ps.WeakSINDy(n_subdomains=50); mw.set_params(optimizer__threshold=0.5)
    return mw.optimizer.threshold, getattr(mw,"optimizer__threshold","<none>")
run("M8c WeakSINDy.set_params nested", weak_sp)
def weak_clone():
    from sklearn.base import clone
    mw=ps.WeakSINDy(n_subdomains=50); lib=mw.feature_library
    mw.fit(x,t[:,None]); return type(lib).__name__, type(mw.feature_library).__name__
run("M8d WeakSINDy fit mutates feature_library", weak_clone)
def weak_sim():
    mw=ps.WeakSINDy(n_subdomains=50).fit(x,t[:,None]); return mw.simulate(x[0],t[:100]).shape
run("M8e WeakSINDy simulate", weak_sim)
def pi_u():
    p=ps.ParallelImplicitSINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(x,t=dt,u=np.sin(t)[:,None]); return len(p.optimizers_)
run("M9 ParallelImplicitSINDy with u", pi_u)
def pi():
    p=ps.ParallelImplicitSINDy(feature_library=ps.PolynomialLibrary(degree=1)).fit(x,t=dt); return len(p.optimizers_), hasattr(p,"predict")
run("M9b ParallelImplicitSINDy", pi)
