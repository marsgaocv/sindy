import warnings; warnings.simplefilter("ignore")
import numpy as np
from pysindy.feature_library import CustomLibrary, PolynomialLibrary, FourierLibrary
x = np.random.default_rng(0).standard_normal((5,2))
try:
    CustomLibrary([[lambda a: a, lambda a: a**2],[lambda a: a, lambda a: a**3]]).fit(x)
    print("2D per-variable functions accepted")
except Exception as e: print("2D per-variable functions: EXC", type(e).__name__, e)
lib = CustomLibrary([lambda a, b=2: a*b]).fit(x); print("lambda with default arg ->", lib.get_feature_names())
from sklearn.base import clone
try: clone(CustomLibrary([lambda a: a])); print("clone ok")
except Exception as e: print("CustomLibrary clone EXC", type(e).__name__, e)
# Fourier on large x: sin(k x) via repeated np.sin (no recurrence) fine; check n_frequencies naming
print(FourierLibrary(n_frequencies=2, include_cos=False).fit(x).get_feature_names())
# Polynomial dtype float32 preserved?
print("poly float32 out dtype:", PolynomialLibrary().fit(x.astype(np.float32)).transform(x.astype(np.float32)).dtype)
# Polynomial on int input
print("poly int out dtype:", PolynomialLibrary().fit(np.arange(6).reshape(3,2)).transform(np.arange(6).reshape(3,2)).dtype)
from pysindy.feature_library import SINDyPILibrary, GeneralizedLibrary, ConcatLibrary, TensoredLibrary, ParameterizedLibrary, WeakPDELibrary, PDELibrary
for L in [lambda: PolynomialLibrary(), lambda: FourierLibrary(), lambda: ConcatLibrary([PolynomialLibrary()]), lambda: TensoredLibrary([PolynomialLibrary(), FourierLibrary()]), lambda: GeneralizedLibrary([PolynomialLibrary()]), lambda: ParameterizedLibrary(), lambda: SINDyPILibrary(library_functions=[lambda a:a], function_names=[lambda s:s])]:
    o = L()
    try: clone(o); print(type(o).__name__, "clone ok")
    except Exception as e: print(type(o).__name__, "clone EXC", type(e).__name__, str(e)[:90])
