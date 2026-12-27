import warnings
import numpy as np
import pysindy as ps
from scipy.integrate import solve_ivp
from pysindy.utils import lorenz
warnings.simplefilter("ignore")
dt=0.002; t=np.arange(0,5,dt)
x=solve_ivp(lorenz,(t[0],t[-1]),[-8,8,27],t_eval=t,rtol=1e-10,atol=1e-10).y.T
mb=ps.SINDy(optimizer=ps.STLSQ(threshold=0)).fit(x,t=dt)
mb.optimizer.coef_=np.zeros_like(mb.optimizer.coef_); mb.optimizer.coef_[0,4]=1.0
for meth in ["RK45","LSODA"]:
    ts=np.linspace(0,2,101)
    try:
        s=mb.simulate(np.array([1.0,0,0]),ts,integrator_kws={"method":meth,"rtol":1e-3,"atol":1e-6})
        print("P3d",meth,"returned shape",s.shape,"(requested 101) last t-row x0=",s[-1,0])
    except Exception as e: print("P3d",meth,type(e).__name__,str(e)[:90])
