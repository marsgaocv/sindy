import warnings, time
import numpy as np
import pysindy as ps
from scipy.integrate import solve_ivp
from pysindy.utils import lorenz, AxesArray, comprehend_axes
warnings.simplefilter("ignore")
dt=0.002; t=np.arange(0,5,dt)
x=solve_ivp(lorenz,(t[0],t[-1]),[-8,8,27],t_eval=t,rtol=1e-10,atol=1e-10).y.T
m=ps.SINDy().fit(x,t=dt)
# P3c solve_ivp silent truncation?
mb=ps.SINDy(optimizer=ps.STLSQ(threshold=0)).fit(x,t=dt)
mb.optimizer.coef_=np.zeros_like(mb.optimizer.coef_); mb.optimizer.coef_[0,4]=1.0
for meth in ["LSODA","RK45","BDF"]:
    ts=np.linspace(0,0.99999,101)
    try:
        s=mb.simulate(np.array([1.0,0,0]),ts,integrator_kws={"method":meth,"rtol":1e-12,"atol":1e-12})
        print("P3c",meth,"shape",s.shape,"last x0",s[-1,0])
    except Exception as e: print("P3c",meth,type(e).__name__,str(e)[:100])
# 1-D axes
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    print("P27 comprehend_axes 1-D:", comprehend_axes(np.ones(5)))
    a=AxesArray(np.ones(5),comprehend_axes(np.ones(5))); print("  axes",a.axes, [str(i.message) for i in w])
# performance: predict per-call and simulate
x0=x[0]
n=2000
t0=time.perf_counter()
for i in range(n): m.predict(x0[None,:])
tp=(time.perf_counter()-t0)/n
C=m.coefficients(); lib=m.feature_library
def rhs_direct(tt,z):
    a,b,c=z; th=np.array([1,a,b,c,a*a,a*b,a*c,b*b,b*c,c*c]); return C@th
t0=time.perf_counter()
for i in range(n): rhs_direct(0,x0)
td=(time.perf_counter()-t0)/n
print(f"P26 predict single-sample: {tp*1e6:.1f} us/call ; direct numpy rhs: {td*1e6:.2f} us/call ; ratio {tp/td:.0f}x")
ts=np.arange(0,10,dt)
t0=time.perf_counter(); s=m.simulate(x0,ts); tsim=time.perf_counter()-t0
nfev=[0]
def r2(tt,z): nfev[0]+=1; return rhs_direct(tt,z)
t0=time.perf_counter(); s2=solve_ivp(r2,(ts[0],ts[-1]),x0,t_eval=ts,method="LSODA",rtol=1e-12,atol=1e-12).y.T; tdir=time.perf_counter()-t0
print(f"P26b simulate Lorenz 10s (5000 pts, LSODA 1e-12): pysindy {tsim:.2f}s, direct {tdir:.3f}s, nfev={nfev[0]}, max|diff|={np.abs(s-s2).max():.2e}")
# odeint default tolerance difference
so=m.simulate(x0,ts,integrator="odeint")
print(f"P25 odeint vs solve_ivp default: max|diff| over 10s = {np.abs(so-s).max():.3e}")
# fit timing breakdown
for N in [5000, 50000]:
    tt=np.arange(N)*dt; xx=np.tile(x,(N//len(x)+1,1))[:N]
    t0=time.perf_counter(); ps.SINDy().fit(xx,t=dt); tf=time.perf_counter()-t0
    t0=time.perf_counter(); ps.PolynomialLibrary().fit_transform(xx); tl=time.perf_counter()-t0
    t0=time.perf_counter(); ps.FiniteDifference(axis=-2)._differentiate(xx,dt); tdd=time.perf_counter()-t0
    print(f"P36 fit N={N}: total {tf*1e3:.1f} ms; library {tl*1e3:.1f} ms; FD {tdd*1e3:.1f} ms")
# many trajectories overhead
trajs=[x[i*50:(i+1)*50] for i in range(50)]
t0=time.perf_counter(); ps.SINDy().fit(trajs,t=dt); tm=time.perf_counter()-t0
t0=time.perf_counter(); ps.SINDy().fit(x,t=dt); ts1=time.perf_counter()-t0
print(f"P37 50 trajs x 50 samples: {tm*1e3:.1f} ms vs 1 traj x 2500: {ts1*1e3:.1f} ms")
