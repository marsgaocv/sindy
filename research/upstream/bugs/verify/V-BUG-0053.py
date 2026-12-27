"""Independent check BUG-0053: GeneralizedLibrary tensored names; direct call vs SINDy.print path."""
import numpy as np
import pysindy as ps
print("pysindy", ps.__file__)
t = np.linspace(0, 5, 501); x = np.c_[np.sin(t), np.cos(t), t]
lib = ps.GeneralizedLibrary([ps.PolynomialLibrary(degree=1, include_bias=False), ps.FourierLibrary()],
                            tensor_array=[[1, 1]])
lib.fit(x)
direct = lib.get_feature_names()
bad_direct = any("{k}" in s for s in direct)
print("direct names (tail):", direct[-3:], "literal {k}:", bad_direct)
m = ps.SINDy(feature_library=lib).fit(x, t=t)
via = m.get_feature_names()
bad_via = any("{k}" in s for s in via)
print("SINDy.get_feature_names (tail):", via[-3:], "literal {k}:", bad_via)
# ParameterizedLibrary path
try:
    pl = ps.ParameterizedLibrary(feature_library=ps.PolynomialLibrary(degree=1), parameter_library=ps.PolynomialLibrary(degree=1),
                                 num_features=2, num_parameters=1)
    xu = np.c_[x[:, :2], np.ones(len(t))]
    pl.fit(xu); pn = pl.get_feature_names()
    mp = ps.SINDy(feature_library=pl).fit(x[:, :2], u=np.ones((len(t), 1)), t=t)
    print("ParameterizedLibrary direct {k}:", any("{k}" in s for s in pn), "| via SINDy {k}:", any("{k}" in s for s in mp.get_feature_names()))
except Exception as e:
    print("ParameterizedLibrary", type(e).__name__, e)
print("VERDICT-CHECK:", "CONFIRMS" if bad_direct and not bad_via else ("CONFIRMS" if bad_direct else "REFUTES"),
      "(direct call only)" if bad_direct and not bad_via else "")
