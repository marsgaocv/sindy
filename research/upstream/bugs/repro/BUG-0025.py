"""Prox/regularization guard rejects NumPy scalar weights such as np.float32 (TH 5.4)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0025", "prox / regularization reject np.float32 and NumPy integer weights")
from pysindy.utils import get_prox, get_regularization
x = np.array([[0.3, -2.0, 0.05]])
lam = 0.1
# Independent: soft threshold, prox_{lam*||.||_1}(x) = sign(x) max(|x|-lam, 0)
soft = np.sign(x) * np.maximum(np.abs(x) - lam, 0)
print("independent soft threshold:", soft.ravel())
bad = False
for w in (np.float32(lam), np.int64(1), np.float64(lam)):
    out, exc, _ = call(get_prox("l1"), x, w)
    r, exc_r, _ = call(get_regularization("l1"), x, w)
    print(f"weight {w!r}: prox {fmt_exc(exc) if exc else np.round(out.ravel(), 6)}; "
          f"regularization {fmt_exc(exc_r) if exc_r else r}")
    if not isinstance(w, np.float64):
        bad |= exc is not None
result(bad)
