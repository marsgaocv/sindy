"""SINDyDerivative() without kind raises KeyError; set_params(save_smooth=...) raises KeyError('kwargs') (LD-C13)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0062", "SINDyDerivative KeyError without kind / on set_params")
t = np.linspace(0, 1, 50)
x = np.sin(t)[:, None]
_, e1, _ = call(ps.SINDyDerivative(), x, t)
print("SINDyDerivative()(x, t):", fmt_exc(e1))
_, e2, _ = call(ps.SINDyDerivative(kind="finite_difference", k=1).set_params, save_smooth=False)
print("SINDyDerivative(kind=...).set_params(save_smooth=False):", fmt_exc(e2))
print("independent expectation: a default-constructible estimator works or raises a clear "
      "parameter error; sklearn set_params of a constructor argument returns self")
result(isinstance(e1, KeyError) or isinstance(e2, KeyError))
