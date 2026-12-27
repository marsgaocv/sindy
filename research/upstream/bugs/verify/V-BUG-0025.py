"""V-BUG-0025: prox guard rejects numpy scalars. Independent: soft threshold by hand."""
import numpy as np, pysindy as ps
from pysindy.utils import get_prox, get_regularization
print("pysindy", ps.__file__)
x = np.array([0.3, -2.0, 0.05]); lam = 0.1
hand = np.sign(x) * np.maximum(np.abs(x) - lam, 0)
out = {}
for w in (0.1, np.float64(0.1), np.float32(0.1), np.int64(1)):
    try:
        r = get_prox("l1")(x, w); out[type(w).__name__] = "ok" + (" match" if w == 0.1 and np.allclose(r, hand) else "")
    except Exception as e:
        out[type(w).__name__] = type(e).__name__
try:
    get_regularization("l1")(x, np.float32(0.1)); reg = "ok"
except Exception as e:
    reg = type(e).__name__
# reachability: does a user-facing optimizer hit it?
X = np.random.default_rng(0).standard_normal((50, 3)); y = X[:, :1]
try:
    ps.SR3(reg_weight_lam=np.float32(0.1)).fit(X, y); sr3 = "ok"
except Exception as e:
    sr3 = type(e).__name__
print("prox:", out, "| reg float32:", reg, "| SR3(reg_weight_lam=float32):", sr3)
print("VERDICT-CHECK:", "CONFIRMS" if out["float32"] != "ok" and out["float"].startswith("ok") else "REFUTES")
