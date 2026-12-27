"""V-BUG-0015: CustomLibrary arity from __code__.co_argcount."""
import numpy as np, inspect, pysindy as ps
print("pysindy", ps.__file__)
x = np.random.default_rng(0).standard_normal((20, 2))
try:
    ps.CustomLibrary([np.sin]).fit(x); ufunc = "ok"
except Exception as e:
    ufunc = type(e).__name__
f = lambda a, b=2: a * b
req = sum(p.default is p.empty for p in inspect.signature(f).parameters.values())
lib = ps.CustomLibrary([f]).fit(x)
print("ufunc:", ufunc, "| required params:", req, "| features:", lib.get_feature_names(), "n_out", lib.n_output_features_)
ok = ufunc != "ok" and lib.n_output_features_ == 1 and req == 1
print("VERDICT-CHECK:", "CONFIRMS" if ok else "REFUTES")
