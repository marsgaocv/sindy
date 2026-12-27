"""STLSQ(sparse_ind=...) crashes with the default unbias=True once a term is removed, and on ndarray input (OP-B-5)."""
import numpy as np
from scipy.integrate import solve_ivp
from _common import header, call, fmt_exc, result

ps = header("BUG-0068", "STLSQ sparse_ind breaks with unbias=True / ndarray value")
def lorenz(t, u, s=10.0, r=28.0, b=8.0 / 3.0):
    x, y, z = u
    return [s * (y - x), x * (r - z) - y, x * y - b * z]
t = np.linspace(0, 5, 1001)
X = solve_ivp(lorenz, (0, 5), [-8, 8, 27], t_eval=t, rtol=1e-10, atol=1e-10).y.T
dX = np.array([lorenz(0, u) for u in X])
x, y, z = X.T
Th = np.c_[np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z]
sparse = [1, 2, 3]
# Independent: sequential thresholding by hand, thresholding only columns 1..3 (others always kept).
C = np.zeros((3, 10))
for k in range(3):
    act = np.ones(10, bool)
    for _ in range(10):
        c = np.zeros(10); c[act] = np.linalg.lstsq(Th[:, act], dX[:, k], rcond=None)[0]
        new = act.copy(); new[sparse] = np.abs(c[sparse]) >= 0.1
        if np.array_equal(new, act):
            break
        act = new
    C[k] = c
print("independent: sparse-column coefficients\n", np.round(C[:, sparse], 4),
      "\nterms removed among sparse_ind:", int(np.sum(C[:, sparse] == 0)))
_, e_list, _ = call(ps.STLSQ(threshold=0.1, sparse_ind=sparse).fit, Th, dX)
_, e_arr, _ = call(ps.STLSQ(threshold=0.1, sparse_ind=np.array(sparse)).fit, Th, dX)
o_nb, e_nb, _ = call(ps.STLSQ(threshold=0.1, sparse_ind=sparse, unbias=False).fit, Th, dX)
print("sparse_ind=list, unbias=True:", fmt_exc(e_list))
print("sparse_ind=ndarray:", fmt_exc(e_arr))
print("sparse_ind=list, unbias=False:", fmt_exc(e_nb))
result(e_list is not None or e_arr is not None)
