"""SINDyPILibrary pairs x_dot function names in reverse order (LD-C7)."""
import numpy as np
from _common import header, result, not_applicable

ps = header("BUG-0058", "SINDyPILibrary x_dot names reversed relative to columns")
if not hasattr(ps, "SINDyPILibrary"):
    not_applicable("SINDyPILibrary absent")
t = np.linspace(0, 1, 50)
x = np.c_[np.exp(t)]  # x_dot = exp(t) as well, so column values are known analytically
lib = ps.SINDyPILibrary(library_functions=[lambda a: a],
                        x_dot_library_functions=[lambda a: a, lambda a: a**2],
                        function_names=[lambda s: s, lambda s: s, lambda s: s + "^2"], t=t).fit(x)
names = lib.get_feature_names()
cols = np.asarray(lib.transform(x))
xd = np.gradient(x[:, 0], t, edge_order=2)  # independent derivative estimate
mid = slice(5, -5)
print("names:", names)
for j, nm in enumerate(names[:3]):
    print(f"  column {j} '{nm}': corr with x_dot {np.corrcoef(cols[mid, j], xd[mid])[0, 1]:.4f}, "
          f"max|col - x_dot| {np.max(np.abs(cols[mid, j] - xd[mid])):.3g}, "
          f"max|col - x_dot^2| {np.max(np.abs(cols[mid, j] - xd[mid] ** 2)):.3g}")
i_lin = names.index("x0_dot") if "x0_dot" in names else None
ok_lin = i_lin is not None and np.max(np.abs(cols[mid, i_lin] - xd[mid])) < 1e-2
result(not ok_lin, f"column labelled 'x0_dot' equals x_dot: {ok_lin}")
