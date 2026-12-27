"""normalize_columns=True with an all-zero library column gives NaN / LinAlgError (OP-B-18)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0010", "normalize_columns=True with a zero column fails")
rng = np.random.default_rng(0)
Th = rng.standard_normal((100, 4))
Th[:, 2] = 0.0  # e.g. a feature identically zero on this trajectory
xi = np.array([1.0, -2.0, 0.0, 0.5])
y = (Th @ xi)[:, None]
# Independent: least squares on the nonzero columns recovers xi exactly; the zero column gets 0.
keep = [0, 1, 3]
ref = np.zeros(4)
ref[keep] = np.linalg.lstsq(Th[:, keep], y[:, 0], rcond=None)[0]
print("independent solution:", np.round(ref, 6))
bad = False
for name, opt in [("STLSQ", ps.STLSQ(threshold=0.1, normalize_columns=True)),
                  ("SR3", ps.SR3(normalize_columns=True))]:
    out, exc, warns = call(opt.fit, Th, y)
    coef = None if exc else out.coef_.ravel()
    finite = coef is not None and np.all(np.isfinite(coef))
    print(f"{name}: {fmt_exc(exc)}; coef={None if coef is None else np.round(coef, 6)}")
    bad |= (exc is not None) or not finite
result(bad)
