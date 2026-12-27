"""SINDy.coefficients() docstring states the shape transposed (MOD-04)."""
import numpy as np
from _common import header, result

ps = header("BUG-0031", "coefficients() docstring gives the transposed shape")
t = np.arange(100) * 0.01
x = np.c_[np.sin(t), np.cos(t), t]  # 3 states
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=2)).fit(x, t=0.01)
n_targets, n_lib = 3, len(m.get_feature_names())  # independent: 3 states, 10 library terms
doc = [l.strip() for l in ps.SINDy.coefficients.__doc__.splitlines() if "shape" in l]
print("docstring:", doc)
print(f"actual shape {m.coefficients().shape}; (n_targets, n_library_terms) = ({n_targets}, {n_lib})")
result(m.coefficients().shape == (n_targets, n_lib) and any("n_input_features, n_output_features" in l for l in doc))
