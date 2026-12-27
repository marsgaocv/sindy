"""main: SINDy.fit on a list of trajectories with a scalar dt fails (CA-7.3.1)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0018", "multiple trajectories with scalar dt broken (main regression)")
t = np.arange(300) * 0.01
x1 = np.c_[np.sin(t), np.cos(t)]
x2 = np.c_[2 * np.sin(t + 1), 2 * np.cos(t + 1)]
truth = np.array([[0, 0, 1], [0, -1, 0]])  # independent: x0' = x1, x1' = -x0
bad = False
for label, tt in (("scalar dt", 0.01), ("one shared t array", t), ("list of t arrays", [t, t])):
    m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1))
    _, exc, _ = call(m.fit, [x1, x2], t=tt)
    err = np.max(np.abs(m.coefficients() - truth)) if exc is None else np.nan
    print(f"{label}: {fmt_exc(exc)}; max coef error {err:.1e}")
    if label == "scalar dt":
        bad = exc is not None or err > 1e-2
result(bad)
