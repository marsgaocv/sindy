import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from pysindy.optimizers import STLSQ, SR3
from sklearn.linear_model import ridge_regression
import inspect, sklearn
_, Y, _ = lorenz_data(noise=0.0)
from scipy.integrate import solve_ivp
t = np.arange(5000)*0.002
X = solve_ivp(lorenz, (0, t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12).y.T
for deg in [2, 3, 4, 5]:
    lib = ps.PolynomialLibrary(degree=deg).fit(X); Th = np.asarray(lib.transform(X))
    names = lib.get_feature_names(['x','y','z'])
    T = np.zeros((3, Th.shape[1]))
    idx = {n:i for i,n in enumerate(names)}
    T[0, idx['x']], T[0, idx['y']] = -10, 10
    T[1, idx['x']], T[1, idx['y']], T[1, idx['x z']] = 28, -1, -1
    T[2, idx['z']], T[2, idx['x y']] = -8/3, 1
    kappa = np.linalg.cond(Th)
    res = []
    for alpha in [0.0, 0.05]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            o = STLSQ(threshold=0.1, alpha=alpha).fit(Th, Y)
        r, _ = np_stlsq(Th, Y, 0.1, alpha) if alpha > 0 else (None, None)
        res.append(f"alpha={alpha}: supp_ok={np.array_equal(o.coef_!=0, T!=0)} err={np.max(np.abs(o.coef_-T)):.2e} nnz={np.count_nonzero(o.coef_)} warns={len(w)}")
    on = STLSQ(threshold=0.1, alpha=0.05, normalize_columns=True).fit(Th, Y)
    # lstsq-based (SVD) direct pure LS on true support
    print(f"deg={deg} p={Th.shape[1]} cond(Theta)={kappa:.2e} cond(Theta^T Theta)~{kappa**2:.1e} | " + " | ".join(res) + f" | normalize nnz={np.count_nonzero(on.coef_)}")
# ridge_regression solver chosen
src = inspect.getsource(sklearn.linear_model._ridge._ridge_regression)
i = src.find('if solver == "auto"'); print(src[i:i+600])
