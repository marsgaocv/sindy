"""Re-review: Gram-form Lasso CD (a005 adopted in a0d66c9) vs sklearn on edge cases:
P > N, an all-zero column, near-collinear columns, many iterations (drift of q). Run in sindy-ref."""
import sys, warnings
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
warnings.filterwarnings("ignore")
from sklearn.linear_model import Lasso as SkLasso
import sindy
rng = np.random.default_rng(5)
def case(name, th, y, alpha, max_iter=100000, tol=1e-10):
    sk = SkLasso(alpha=alpha, fit_intercept=False, max_iter=max_iter, tol=tol).fit(th, y)
    me = sindy.Lasso(alpha=alpha, max_iter=max_iter, tol=tol).fit(th, y)
    print(f"{name:34s} max|Δ| = {np.max(np.abs(sk.coef_.T.reshape(me.coef.shape) - me.coef)):.2e} "
          f"state={me.status.state} iters={me.status.iterations} sk n_iter={np.max(sk.n_iter_)}")
th = rng.standard_normal((30, 80)); y = th[:, :3] @ [1.0, -2.0, 0.5] + 0.01 * rng.standard_normal(30)
case("P>N (30x80)", th, y[:, None], 0.01)
th2 = rng.standard_normal((200, 6)); th2[:, 3] = 0.0
case("zero column", th2, (th2 @ np.arange(6.0))[:, None], 0.05)
b = rng.standard_normal((500, 1)); th3 = np.hstack([b, b + 1e-6 * rng.standard_normal((500, 1)), rng.standard_normal((500, 4))])
case("near-collinear pair (cond~1e6)", th3, (th3 @ np.ones(6))[:, None], 1e-4)
th4 = rng.standard_normal((2000, 30)) * np.logspace(0, 3, 30)
case("scaled columns, tight tol", th4, th4 @ rng.standard_normal((30, 3)), 1e-3, tol=1e-12)
