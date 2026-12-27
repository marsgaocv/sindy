"""sklearn get_params/clone fail for CustomLibrary (and PDELibrary, ParameterizedLibrary, SINDyPILibrary) (LD-C9)."""
import numpy as np
from sklearn.base import clone
from _common import header, call, fmt_exc, result

ps = header("BUG-0026", "clone()/get_params() fail for CustomLibrary and other libraries")
print("independent expectation: sklearn's estimator contract requires clone(est) to succeed "
      "when every __init__ argument is stored under its own name")
libs = {
    "CustomLibrary": lambda: ps.CustomLibrary(library_functions=[lambda a: a]),
    "PDELibrary": lambda: ps.PDELibrary(derivative_order=1, spatial_grid=np.linspace(0, 1, 10)),
    "ParameterizedLibrary": lambda: ps.ParameterizedLibrary(),
    "SINDyPILibrary": lambda: ps.SINDyPILibrary(library_functions=[lambda a: a],
                                                function_names=[lambda s: s],
                                                t=np.linspace(0, 1, 10)),
}
failed = {}
for name, make in libs.items():
    lib, e0, _ = call(make)
    if e0 is not None:
        print(f"{name}: construction {fmt_exc(e0)}"); continue
    _, exc, _ = call(clone, lib)
    failed[name] = exc is not None
    print(f"clone({name}): {fmt_exc(exc)}")
result(failed.get("CustomLibrary", False), f"failing: {[k for k, v in failed.items() if v]}")
