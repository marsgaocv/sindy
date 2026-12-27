"""GeneralizedLibrary ignores exclude_libraries in n_output_features_; weak/strong guard is dead (LD-C3)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0054", "exclude_libraries not applied to n_output_features_")
x = np.random.default_rng(0).standard_normal((50, 3))  # 2 features + 1 parameter
lib = ps.ParameterizedLibrary(num_features=2, num_parameters=1).fit(x)
n_cols = lib.transform(x).shape[1]
print(f"ParameterizedLibrary: n_output_features_ = {lib.n_output_features_}; transform columns = {n_cols}")
print("independent expectation: n_output_features_ equals the number of transform columns")
_, exc, _ = call(ps.GeneralizedLibrary, [ps.WeakPDELibrary(spatiotemporal_grid=np.linspace(0, 1, 50), K=10),
                                         ps.PolynomialLibrary()])
print("GeneralizedLibrary([WeakPDELibrary, PolynomialLibrary]) construction:", fmt_exc(exc))
result(lib.n_output_features_ != n_cols)
