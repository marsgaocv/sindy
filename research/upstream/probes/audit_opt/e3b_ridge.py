import sys; sys.path.insert(0, '/tmp/claude-1038/s/872701439633/scratchpad/audit_opt')
from common import *
from sklearn.linear_model import ridge_regression
from scipy.integrate import solve_ivp
from pysindy.optimizers import STLSQ
t = np.arange(5000)*0.002
X = solve_ivp(lorenz, (0, t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12).y.T
_, Y, _ = lorenz_data(noise=0.05)
for deg in [2,3,4,5,6]:
    Th = np.asarray(ps.PolynomialLibrary(degree=deg).fit(X).transform(X))
    p = Th.shape[1]
    for alpha in [1e-8, 0.05]:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            c_sk = ridge_regression(Th, Y[:,1], alpha)
        A = np.vstack([Th, np.sqrt(alpha)*np.eye(p)]); b = np.concatenate([Y[:,1], np.zeros(p)])
        c_qr = np.linalg.lstsq(A, b, rcond=None)[0]
        rel = np.linalg.norm(c_sk-c_qr)/np.linalg.norm(c_qr)
        r_sk = np.linalg.norm(Th@c_sk - Y[:,1])**2 + alpha*np.sum(c_sk**2)
        r_qr = np.linalg.norm(Th@c_qr - Y[:,1])**2 + alpha*np.sum(c_qr**2)
        print(f"deg={deg} p={p} alpha={alpha}: rel coef diff sklearn(cholesky) vs augmented-lstsq={rel:.2e}, objective sk/qr={r_sk/r_qr:.6f}, warns={[x.category.__name__ for x in w][:2]}")
    # STLSQ unbias=False noisy, deg 5: compare support with reimpl using augmented lstsq
