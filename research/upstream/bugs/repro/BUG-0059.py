"""SINDyPILibrary crashes when only one function family is given (LD-C8)."""
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0059", "SINDyPILibrary crashes with a single function family")
if not hasattr(ps, "SINDyPILibrary"):
    not_applicable("SINDyPILibrary absent")
t = np.linspace(0, 1, 50)
x = np.c_[np.sin(t), np.cos(t)]
print("independent expectation: the docstring requires 'at least one' family, so each alone is valid")
_, e1, _ = call(lambda: ps.SINDyPILibrary(library_functions=[lambda a: a]).fit(x).get_feature_names())
print("library_functions only (no names):", fmt_exc(e1))
_, e2, _ = call(lambda: ps.SINDyPILibrary(x_dot_library_functions=[lambda a: a], t=t).fit(x).transform(x))
print("x_dot_library_functions only:", fmt_exc(e2))
result(e1 is not None or e2 is not None)
