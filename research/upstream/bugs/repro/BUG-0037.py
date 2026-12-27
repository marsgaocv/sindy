"""utils.lorenz uses beta=2.66667 instead of 8/3 (CA-5.18)."""
import inspect
import numpy as np
from _common import header, result

ps = header("BUG-0037", "pysindy.utils.lorenz default beta is 2.66667, not 8/3")
from pysindy.utils import lorenz
beta = inspect.signature(lorenz).parameters["beta"].default
x = np.array([1.0, 2.0, 3.0])
dz = lorenz(0, x)[2]
exact = x[0] * x[1] - 8.0 / 3.0 * x[2]  # independent: canonical Lorenz (1963)
print(f"default beta {beta!r}; relative error vs 8/3 = {abs(beta - 8/3)/(8/3):.2e}; "
      f"z' = {dz!r} vs exact {exact!r}")
result(beta != 8 / 3)
