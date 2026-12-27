"""GeneralizedLibrary tensored feature names contain the literal 'x{k}' (LD-C2)."""
import numpy as np
from _common import header, result

ps = header("BUG-0053", "GeneralizedLibrary tensored names are literal 'x{k}'")
x = np.random.default_rng(0).standard_normal((50, 3))
lib = ps.GeneralizedLibrary([ps.PolynomialLibrary(degree=1, include_bias=False), ps.FourierLibrary()],
                            tensor_array=[[1, 1]]).fit(x)
names = lib.get_feature_names()
print("last names:", names[-2:])
print("independent expectation: names use input names x0..x2 (an f-string), never '{k}'")
result(any("{k}" in s for s in names))
