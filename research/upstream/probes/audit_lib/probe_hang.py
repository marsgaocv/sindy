import warnings; warnings.simplefilter("ignore")
import numpy as np
from pysindy.feature_library import WeakPDELibrary
t = np.linspace(0,1,10)  # spacing 0.111
w = WeakPDELibrary(spatiotemporal_grid=t, K=5, H_xt=0.05)
print("returned")
