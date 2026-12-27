"""V-BUG-0026: sklearn estimator contract -- get_params()/clone() on four feature libraries.
Independent check: the sklearn contract (every __init__ parameter must be readable as an
attribute of the same name, and clone(est).get_params() must equal est.get_params())."""
import inspect, numpy as np, pysindy as ps, sklearn
from sklearn.base import clone
print("pysindy", ps.__version__, ps.__file__, "sklearn", sklearn.__version__)
f = [lambda a: a, lambda a, b: a * b]
names = [lambda a: a, lambda a, b: a + b]
libs = {
    "CustomLibrary": lambda: ps.CustomLibrary(library_functions=f, function_names=names),
    "PDELibrary": lambda: ps.PDELibrary(derivative_order=1, spatial_grid=np.linspace(0, 1, 10)),
    "ParameterizedLibrary": lambda: ps.ParameterizedLibrary(),
    "SINDyPILibrary": lambda: ps.SINDyPILibrary(library_functions=f, x_dot_library_functions=[lambda a: a], t=np.linspace(0, 1, 20), function_names=names + [lambda a: a]),
    "PolynomialLibrary(control)": lambda: ps.PolynomialLibrary(degree=2),
}
fails = {}
for k, mk in libs.items():
    try:
        lib = mk()
    except Exception as e:
        print(f"{k}: construction failed {type(e).__name__}: {e}"); continue
    params = inspect.signature(type(lib).__init__).parameters
    missing = [p for p in params if p not in ("self", "args", "kwargs") and not hasattr(lib, p)]
    try:
        clone(lib); ok = "clone OK"
    except Exception as e:
        ok = f"clone FAILS {type(e).__name__}: {' '.join(str(e).split())[:300]}"
    print(f"{k}: init params not stored as attributes: {missing}; {ok}")
    if missing or "FAILS" in ok:
        fails[k] = missing
expected = {"CustomLibrary", "ParameterizedLibrary", "SINDyPILibrary"}  # PDELibrary checked separately per version
print("failing:", sorted(fails))
print("VERDICT-CHECK:", "CONFIRMS" if expected <= set(fails) and "PolynomialLibrary(control)" not in fails else "PARTIAL")
