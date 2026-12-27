"""SINDyDerivative inside PDELibrary ignores the derivative order d (LD-C13)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0061", "PDELibrary + SINDyDerivative: 'x0_11' is a first derivative")
N = 64
xs = np.arange(N) * 2 * np.pi / N
u = np.repeat(np.sin(xs)[:, None], 4, axis=1)[..., None]  # (n_x, n_t, 1), constant in time
lib = ps.PDELibrary(derivative_order=2, spatial_grid=xs, differentiation_method=ps.SINDyDerivative,
                    diff_kwargs={"kind": "spectral"})
out, exc, _ = call(lambda: (lib.fit(u), np.asarray(lib.transform(u)))[1])
if exc is not None:
    print("fit/transform:", fmt_exc(exc)); result(False, "could not run")
names = lib.get_feature_names()
print("names:", names)
col = np.asarray(out).reshape(N, 4, -1)[:, 0, names.index("x0_11")]
e2 = np.max(np.abs(col - (-np.sin(xs))))  # independent: analytic u_xx = -sin x
e1 = np.max(np.abs(col - np.cos(xs)))     # analytic u_x = cos x
print(f"column x0_11: max|col - u_xx| = {e2:.3g}; max|col - u_x| = {e1:.3g}")
result(e2 > 0.5 and e1 < 1e-6)
