import warnings, numpy as np, pysindy as ps
from scipy.integrate import solve_ivp
from pysindy.utils import lorenz
warnings.simplefilter("ignore")
dt=0.002; t=np.arange(0,5,dt)
x=solve_ivp(lorenz,(t[0],t[-1]),[-8,8,27],t_eval=t,rtol=1e-10,atol=1e-10).y.T
opt=ps.EnsembleOptimizer(ps.STLSQ(),bagging=True,n_models=5)
m=ps.SINDy(optimizer=opt)
m.fit(x,t=dt); print("after fit1 len(coef_list)=",len(opt.coef_list), "n_subset=",opt.n_subset)
m.fit(x[:1000],t=dt); print("after fit2 len(coef_list)=",len(opt.coef_list), "n_subset=",opt.n_subset, "(1000 samples now)")
print("get_params n_subset now:", m.get_params()["optimizer__n_subset"])
np.random.seed(0); a=ps.SINDy(optimizer=ps.EnsembleOptimizer(ps.STLSQ(),bagging=True,n_models=3)).fit(x,t=dt).coefficients()
np.random.seed(0); b=ps.SINDy(optimizer=ps.EnsembleOptimizer(ps.STLSQ(),bagging=True,n_models=3)).fit(x,t=dt).coefficients()
print("reproducible only via global np.random.seed:", np.array_equal(a,b))
