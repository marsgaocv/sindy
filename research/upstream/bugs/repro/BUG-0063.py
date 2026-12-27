"""WeakPDELibrary silently transforms trajectories whose length differs from spatiotemporal_grid (LD-C14)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0063", "weak library accepts data that does not match its grid")
np.random.seed(0)
t = np.linspace(0, 1, 100)
lib = ps.WeakPDELibrary(function_library=ps.PolynomialLibrary(degree=1, include_bias=False),
                        spatiotemporal_grid=t, K=10)
x_ok = np.sin(t)[:, None]
lib.fit(x_ok)
t2 = np.linspace(0, 1, 200)
x_bad = np.sin(t2)[:, None]
out, exc, _ = call(lib.transform, x_bad)
print(f"grid has {len(t)} points; transform of a {len(t2)}-point trajectory: "
      f"{fmt_exc(exc)}{'' if exc else ' -> shape ' + str(np.asarray(out).shape)}")
print("independent expectation: 200 samples cannot be integrated on a 100-point grid; must raise")
result(exc is None)
