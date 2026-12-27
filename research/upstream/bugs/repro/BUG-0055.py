"""PDELibrary(implicit_terms=True) names every derivative axis 't' (LD-C4)."""
import inspect
import numpy as np
from _common import header, result, not_applicable

ps = header("BUG-0055", "PDELibrary implicit_terms names spatial derivatives as time derivatives")
if "implicit_terms" not in inspect.signature(ps.PDELibrary).parameters:
    not_applicable("PDELibrary has no implicit_terms argument in this version")
lib = ps.PDELibrary(function_library=ps.PolynomialLibrary(degree=1, include_bias=False), derivative_order=1,
                    spatial_grid=np.linspace(0, 1, 10), temporal_grid=np.linspace(0, 1, 20),
                    implicit_terms=True)
lib.fit(np.random.default_rng(0).standard_normal((10, 20, 1)))
names = lib.get_feature_names()
print("feature names:", names)
print("independent expectation: one spatial derivative x0_1 and one time derivative x0_t "
      "(the condition `(axis == ax_time,)` is a non-empty tuple, hence always truthy)")
result("x0_1" not in names and names.count("x0_t") > 1)
