"""CustomLibrary infers arity from __code__.co_argcount: ufuncs crash, defaulted args count (LD-C17)."""
import inspect
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0015", "CustomLibrary arity wrong for ufuncs and default arguments")
x = np.random.default_rng(0).standard_normal((20, 2))
f = lambda a, b=2: a * b  # noqa: E731
req = sum(p.default is p.empty for p in inspect.signature(f).parameters.values())
print(f"independent: np.sin.nin = {np.sin.nin}; required params of lambda a, b=2 = {req}")
_, e1, _ = call(lambda: ps.CustomLibrary(library_functions=[np.sin]).fit(x))
print("CustomLibrary([np.sin]).fit:", fmt_exc(e1))
lib = ps.CustomLibrary(library_functions=[f]).fit(x)
names = lib.get_feature_names()
print(f"CustomLibrary([lambda a, b=2: a*b]) features: {names} (unary would give 2 features)")
result(e1 is not None or len(names) != 2)
