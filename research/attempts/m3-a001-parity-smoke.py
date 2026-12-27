import sys, numpy as np
from scipy.integrate import solve_ivp
def lor(t,x): return [10*(x[1]-x[0]), x[0]*(28-x[2])-x[1], x[0]*x[1]-8/3*x[2]]
t=np.arange(0,10,0.002); X=solve_ivp(lor,(0,t[-1]),[-8,8,27],t_eval=t,rtol=1e-12,atol=1e-12).y.T
rng=np.random.default_rng(0); Xn=X+0.01*np.std(X)*rng.standard_normal(X.shape)
cases={}
if sys.argv[1]=="ref":
    import pysindy as ps
    from sklearn.linear_model import Lasso
    for name,opt,diff in [("stlsq",ps.STLSQ(threshold=0.1),ps.FiniteDifference(order=2,axis=-2)),
                          ("stlsq_norm",ps.STLSQ(threshold=0.5,normalize_columns=True),ps.FiniteDifference(order=2,axis=-2)),
                          ("sr3l0",ps.SR3(reg_weight_lam=0.05,regularizer="L0",relax_coeff_nu=1.0,max_iter=100),ps.FiniteDifference(order=2,axis=-2)),
                          ("sr3l1",ps.SR3(reg_weight_lam=0.05,regularizer="L1",relax_coeff_nu=1.0,max_iter=100),ps.FiniteDifference(order=2,axis=-2)),
                          ("lasso",ps.WrappedOptimizer(Lasso(alpha=0.1,fit_intercept=False),unbias=False),ps.FiniteDifference(order=2,axis=-2)),
                          ("sfd",ps.STLSQ(threshold=0.1),ps.SmoothedFiniteDifference(order=2,axis=-2)),
                          ("fd4",ps.STLSQ(threshold=0.1),ps.FiniteDifference(order=4,axis=-2)),
                          ("fd1drop",ps.STLSQ(threshold=0.1),ps.FiniteDifference(order=1,axis=-2,drop_endpoints=True))]:
        for nm,data in [("clean",X),("noisy",Xn)]:
            m=ps.SINDy(optimizer=opt,feature_library=ps.PolynomialLibrary(degree=2),differentiation_method=diff).fit(data,t=0.002)
            cases[f"{name}_{nm}"]=m.coefficients().T
            m2=m
    np.savez("ref.npz",**cases)
else:
    sys.path.insert(0,"/home/mars/sindy/src"); import sindy as s
    FD=s.FiniteDifference
    for name,opt,diff in [("stlsq",s.STLSQ(threshold=0.1),FD()),("stlsq_norm",s.STLSQ(threshold=0.5,normalize_columns=True),FD()),
                          ("sr3l0",s.SR3(lam=0.05,regularizer="l0",max_iter=100),FD()),("sr3l1",s.SR3(lam=0.05,regularizer="l1",max_iter=100),FD()),
                          ("lasso",s.Lasso(alpha=0.1),FD()),("sfd",s.STLSQ(threshold=0.1),s.SmoothedFiniteDifference()),
                          ("fd4",s.STLSQ(threshold=0.1),FD(order=4)),("fd1drop",s.STLSQ(threshold=0.1),FD(order=1,boundary="drop"))]:
        for nm,data in [("clean",X),("noisy",Xn)]:
            cases[f"{name}_{nm}"]=s.SINDy(s.Polynomial(2),opt,diff).fit(data,dt=0.002).coefficients
    ref=np.load("ref.npz")
    for k,v in cases.items():
        r=ref[k]; sup=np.array_equal(r!=0,v!=0)
        print(f"{k:18s} support_equal={sup} max_abs={np.max(np.abs(r-v)):.2e} rel={np.max(np.abs(r-v))/np.max(np.abs(r)):.2e}")
