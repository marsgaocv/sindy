import warnings; warnings.simplefilter("ignore")
import numpy as np
from pysindy.feature_library import PolynomialLibrary, FourierLibrary, GeneralizedLibrary
r = np.random.default_rng(0)
lib = PolynomialLibrary(degree=1, include_bias=False) * FourierLibrary()
lib.fit(r.standard_normal((5,2))); lib.fit(r.standard_normal((5,3)))
print("Tensored refit on 3 features: n_features_in_", lib.n_features_in_, "names", lib.get_feature_names()[:3], "n_out", lib.n_output_features_, "(fresh would be", 3*6, ")")
g = GeneralizedLibrary([PolynomialLibrary(degree=1, include_bias=False)])
g.fit(r.standard_normal((5,2))); g.fit(r.standard_normal((5,3)))
print("Generalized refit on 3 features: n_out", g.n_output_features_, "names", g.get_feature_names())
