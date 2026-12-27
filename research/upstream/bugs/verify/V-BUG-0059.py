"""Independent check for BUG-0059. Contract: constructor raises only if BOTH families are None
("At least one function library ... is required"), so a single family is valid input. Own check:
build each single-family library (with and without function_names), fit+transform, and compare the
x-only transform with a hand-built NumPy feature matrix [x0, x1]."""
import numpy as np, pysindy as ps, sys, warnings
warnings.simplefilter("ignore")
print("numpy", np.__version__, "pysindy", ps.__file__)
t = np.linspace(0, 1, 40); x = np.c_[t**2, np.exp(t)]
def run(name, mk):
    try:
        lib = mk(); lib.fit(x); out = lib.transform(x); nm = lib.get_feature_names()
        print(f"{name}: OK shape={np.shape(out)} names={nm}"); return np.asarray(out), None
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {e}"); return None, e
o1, e1 = run("x-only, no names", lambda: ps.SINDyPILibrary(library_functions=[lambda a: a]))
o2, e2 = run("x-only, names", lambda: ps.SINDyPILibrary(library_functions=[lambda a: a], function_names=[lambda s: s]))
o3, e3 = run("xdot-only, no names", lambda: ps.SINDyPILibrary(x_dot_library_functions=[lambda a: a], t=t))
o4, e4 = run("xdot-only, names", lambda: ps.SINDyPILibrary(x_dot_library_functions=[lambda a: a], t=t, function_names=[lambda s: s]))
if o2 is not None:
    print("x-only-with-names matches hand-built [x0,x1]:", np.allclose(o2, x))
crash = [e is not None for e in (e1, e2, e3, e4)]
print("crash pattern (x/no-names, x/names, xdot/no-names, xdot/names):", crash)
print("VERDICT-CHECK:", "CONFIRMS" if all(crash) else ("PARTIAL" if any(crash) else "REFUTES"))
