import warnings, cProfile, pstats, numpy as np, pysindy as ps
from scipy.integrate import solve_ivp
from pysindy.utils import lorenz
warnings.simplefilter("ignore")
dt=0.002; t=np.arange(0,5,dt)
x=solve_ivp(lorenz,(t[0],t[-1]),[-8,8,27],t_eval=t,rtol=1e-10,atol=1e-10).y.T
m=ps.SINDy().fit(x,t=dt); x0=x[0][None,:]
pr=cProfile.Profile(); pr.enable()
for i in range(1000): m.predict(x0)
pr.disable(); st=pstats.Stats(pr); st.sort_stats("cumulative").print_stats(18)
