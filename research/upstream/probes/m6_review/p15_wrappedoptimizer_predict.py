# M6 review M6-R12 probe (numerics sub-auditor), preserved as evidence. Run in sindy-ref
# (PySINDy 2.1.0) and in sindy-replay with PYTHONPATH=src (compat); compares coef and predict.
# Candidate upstream defect: WrappedOptimizer.predict uses the inner regressor (pre-unbias,
# with intercept, normalized coordinates). Registry entry pending (M7 item).
import numpy as np, warnings, sys, pickle
warnings.simplefilter("ignore")
try:
    import sindy.compat.pysindy as ps; who="ours"
except ImportError:
    import pysindy as ps; who="ref"
from sklearn.linear_model import Ridge, LinearRegression, ElasticNet, Lasso
from scipy.integrate import solve_ivp
def lorenz(t, x): return [10*(x[1]-x[0]), x[0]*(28-x[2])-x[1], x[0]*x[1]-8/3*x[2]]
t=np.arange(0,5,0.002); X=solve_ivp(lorenz,(0,5),[-8,8,27],t_eval=t,rtol=1e-10,atol=1e-10).y.T
X = X + 0.01*np.random.default_rng(0).normal(size=X.shape)
out={}
cases = {
 "W(STLSQ)": lambda: ps.WrappedOptimizer(ps.STLSQ(threshold=0.1)),
 "W(SR3)": lambda: ps.WrappedOptimizer(ps.SR3()),
 "W(Ridge)": lambda: ps.WrappedOptimizer(Ridge(alpha=1e-3, fit_intercept=False)),
 "W(Ridge,unbias=F)": lambda: ps.WrappedOptimizer(Ridge(alpha=1e-3, fit_intercept=False), unbias=False),
 "W(Ridge,norm)": lambda: ps.WrappedOptimizer(Ridge(alpha=1e-3, fit_intercept=False), normalize_columns=True),
 "W(Ridge,intercept)": lambda: ps.WrappedOptimizer(Ridge(alpha=1e-3)),
 "W(EN)": lambda: ps.WrappedOptimizer(ElasticNet(alpha=0.1, fit_intercept=False, max_iter=5000)),
 "raw Ridge": lambda: Ridge(alpha=1e-3, fit_intercept=False),
 "raw LR": lambda: LinearRegression(fit_intercept=False),
 "W(Lasso)": lambda: ps.WrappedOptimizer(Lasso(alpha=0.1, fit_intercept=False, max_iter=5000)),
 "W(CSR3 constrained)": lambda: ps.WrappedOptimizer(ps.ConstrainedSR3(constraint_lhs=np.eye(1,30), constraint_rhs=np.zeros(1))),
 "W(Ens)": lambda: ps.WrappedOptimizer(ps.EnsembleOptimizer(ps.STLSQ(), bagging=True, n_models=5)),
}
for k,f in cases.items():
    try:
        m=ps.SINDy(optimizer=f()); m.fit(X, t=0.002)
        out[k]=np.asarray(m.coefficients())
        out[k+"_pred"]=np.asarray(m.predict(X[:20]))
    except Exception as e:
        out[k]=f"{type(e).__name__}: {str(e)[:120]}"
pickle.dump(out, open(sys.argv[1],"wb")); print(who, ps.__file__)
