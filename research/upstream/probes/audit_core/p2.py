import warnings, pickle
import numpy as np
import pysindy as ps
from scipy.integrate import solve_ivp
from pysindy.utils import lorenz, lorenz_control, lorenz_u
def run(name, f):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            r = f()
        ws=[str(x.message)[:80] for x in w if not issubclass(x.category,(DeprecationWarning,FutureWarning))]
        print(f"[{name}] OK ->", r, ("WARN:"+str(ws)) if ws else "")
    except Exception as e:
        print(f"[{name}] {type(e).__name__}: {str(e)[:200]}")
dt=0.002; t=np.arange(0,5,dt)
x=solve_ivp(lorenz,(t[0],t[-1]),[-8,8,27],t_eval=t,rtol=1e-10,atol=1e-10).y.T
m=ps.SINDy().fit(x,t=dt)

# P2 set_params on optimizer returns None
run("P2 STLSQ().set_params returns", lambda: ps.STLSQ().set_params(threshold=0.2))
run("P2b set_params bypasses max_iter validation", lambda: ps.STLSQ().set_params(max_iter=-1) or "no error raised")
run("P2c STLSQ(max_iter=-1)", lambda: ps.STLSQ(max_iter=-1))
from sklearn.base import clone
run("P2d clone(SINDy)", lambda: type(clone(m)).__name__)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
def gs():
    s=GridSearchCV(ps.SINDy(), {"optimizer__threshold":[0.01,0.1,0.5]}, cv=TimeSeriesSplit(3))
    s.fit(x, t)   # t passed as sklearn "y"
    return s.best_params_, round(s.best_score_,6)
run("P2e GridSearchCV(SINDy).fit(x, t_array)", gs)
def gs2():
    s=GridSearchCV(ps.SINDy(), {"optimizer__threshold":[0.01,0.1]}, cv=TimeSeriesSplit(3))
    s.fit(x, t=dt); return s.best_params_
run("P2f GridSearchCV fit(x, t=dt)", gs2)
def gs3():
    s=GridSearchCV(ps.STLSQ(), {"threshold":[0.01,0.1]}, cv=3)
    th=ps.PolynomialLibrary().fit_transform(x); s.fit(np.asarray(th), np.gradient(x,dt,axis=0)); return s.best_params_
run("P2g GridSearchCV(STLSQ) direct", gs3)
from sklearn.pipeline import Pipeline
run("P2h Pipeline([('sindy',SINDy())]).fit(x, t)", lambda: Pipeline([("s",ps.SINDy())]).fit(x,t).steps[0][1].complexity)

# P3 simulate blow-up
mb=ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2),optimizer=ps.STLSQ(threshold=0)).fit(x,t=dt)
mb.optimizer.coef_=np.zeros_like(mb.optimizer.coef_); mb.optimizer.coef_[0,4]=1.0  # x0' = x0^2 => finite-time blowup
def blow():
    ts=np.linspace(0,10,101); s=mb.simulate(np.array([1.0,0,0]),ts); return s.shape, bool(np.isfinite(s).all())
run("P3 simulate blowup (expect 101 rows)", blow)
def blow2():
    ts=np.linspace(0,10,101); s=mb.simulate(np.array([1.0,0,0]),ts,integrator="odeint"); return s.shape, bool(np.isfinite(s).all()), s[-1].tolist()
run("P3b odeint blowup", blow2)
# P4 simulate array u drops last point
u=lorenz_u(t)
xc=solve_ivp(lorenz_control,(t[0],t[-1]),[-8,8,27],t_eval=t,args=(lorenz_u,),rtol=1e-10,atol=1e-10).y.T
mc=ps.SINDy().fit(xc,t=dt,u=u)
run("P4 simulate u array len(t)=2500 ->", lambda: mc.simulate(xc[0],t[:2500],u=u[:2500]).shape)
run("P4b simulate u callable ->", lambda: mc.simulate(xc[0],t[:2500],u=lorenz_u).shape)
run("P4c simulate u callable returning 1-D", lambda: mc.simulate(xc[0],t[:50],u=lambda s: np.array([np.sin(2*s)**2,s**2])).shape)
run("P4d predict without u on control model", lambda: mc.predict(xc[:5]))
run("P4e simulate scalar t", lambda: m.simulate(x[0], 10))
run("P4f simulate t list", lambda: m.simulate(x[0], [0,0.1,0.2]).shape)
run("P4g fit u wrong length", lambda: ps.SINDy().fit(xc,t=dt,u=u[:-1]))
run("P4h fit u 1-D", lambda: ps.SINDy().fit(xc,t=dt,u=u[:,0]).n_control_features_)
run("P4i multi-traj fit with scalar u per traj", lambda: ps.SINDy().fit([xc[:500],xc[500:1000]],t=dt,u=[1.0,2.0]).n_control_features_)
# P13 discrete
xm=np.zeros(100); xm[0]=0.5
for i in range(1,100): xm[i]=3.6*xm[i-1]*(1-xm[i-1])
dm=ps.DiscreteSINDy().fit(xm,t=1)
run("P13 discrete simulate t=np.int64", lambda: dm.simulate(np.array([0.5]),np.int64(10)).shape)
run("P13b discrete simulate t=10", lambda: dm.simulate(np.array([0.5]),10).shape)
run("P13c discrete simulate x0 scalar", lambda: dm.simulate(0.5,10)[-1])
uu=np.random.default_rng(0).normal(size=100)*0.01
xu=np.zeros(100); xu[0]=0.5
for i in range(1,100): xu[i]=3.6*xu[i-1]*(1-xu[i-1])+uu[i-1]
dmu=ps.DiscreteSINDy().fit(xu,t=1,u=uu)
run("P13d discrete simulate u as list", lambda: dmu.simulate(np.array([0.5]),10,u=list(uu[:10])).shape)
run("P13e discrete simulate u 1-D array", lambda: dmu.simulate(np.array([0.5]),10,u=uu[:10]).shape)
run("P13f discrete stop_condition", lambda: dm.simulate(np.array([0.5]),50,stop_condition=lambda z: z[0]>0.85).shape)
run("P13g discrete fit with t ignored (t=None)", lambda: ps.DiscreteSINDy().fit(xm,t=None).complexity)
run("P13h discrete score t ignored t='abc'", lambda: dm.score(xm, t=1))
run("P13i discrete print", lambda: dm.print())

# P15 pickling
def pk():
    m2=pickle.loads(pickle.dumps(m)); return np.allclose(m2.predict(x[:5]),m.predict(x[:5])), m2.simulate(x[0],t[:10]).shape
run("P15 pickle SINDy roundtrip", pk)
from pysindy.utils import AxesArray
def pka():
    a=AxesArray(np.ones((3,2)),{"ax_time":0,"ax_coord":1}); b=pickle.loads(pickle.dumps(a)); return type(b).__name__, b.axes
run("P15b pickle AxesArray", pka)
import copy
run("P15c deepcopy AxesArray", lambda: copy.deepcopy(AxesArray(np.ones((3,2)),{"ax_time":0,"ax_coord":1})).axes)
# P17 docstring example
run("P17 docstring fit(x, u_eval, t=dt)", lambda: ps.SINDy().fit(xc, u, t=dt))
# P30 deeptime
from pysindy.deeptime import SINDyEstimator
def dt_():
    mod=SINDyEstimator().fit(x,t=dt).fetch_model(); mod.print(); return mod.predict(x[:2]).shape
run("P30 deeptime SINDyModel print", dt_)
# feature_names mismatch length
run("P31 feature_names wrong length", lambda: ps.SINDy().fit(x,t=dt,feature_names=["a","b"]).print())
run("P31b equations w/ wrong names", lambda: ps.SINDy().fit(x,t=dt,feature_names=["a","b"]).equations())
