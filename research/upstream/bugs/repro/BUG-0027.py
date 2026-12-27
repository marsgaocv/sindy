"""Refitting a composite library on data with more inputs silently drops the new inputs (LD-C15)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0027", "composite library refit keeps stale inputs_per_library")
rng = np.random.default_rng(0)
x2, x3 = rng.standard_normal((30, 2)), rng.standard_normal((30, 3))
P = lambda: ps.PolynomialLibrary(degree=1, include_bias=False)  # noqa: E731
F = lambda: ps.FourierLibrary(n_frequencies=1)  # noqa: E731
# Independent counts for 3 inputs: P gives 3, F gives 6 (sin, cos per input).
cases = {"TensoredLibrary(P*F)": (lambda: P() * F(), 3 * 6),
         "ConcatLibrary(P+F)": (lambda: P() + F(), 3 + 6)}
bad = False
for name, (make, expected) in cases.items():
    lib = make()
    lib.fit(x2)
    _, exc, _ = call(lib.fit, x3)
    n_refit = lib.transform(x3).shape[1] if exc is None else None
    n_fresh = make().fit(x3).transform(x3).shape[1]
    print(f"{name}: expected {expected}; fresh fit {n_fresh}; refit after 2-input fit "
          f"{n_refit if exc is None else fmt_exc(exc)}")
    bad |= (exc is None and n_refit != expected)
result(bad)
