import warnings; warnings.simplefilter("ignore")
import numpy as np, sklearn, scipy
from pysindy.feature_library import WeakPDELibrary
print("numpy", np.__version__, "scipy", scipy.__version__, "sklearn", sklearn.__version__)
for N in [10, 15, 20, 25, 30, 40]:
    fails=0
    for seed in range(20):
        np.random.seed(seed)
        try: WeakPDELibrary(spatiotemporal_grid=np.linspace(0,1,N), K=100)
        except ValueError: fails+=1
    print(f"N={N} default H_xt=L/20: {fails}/20 constructions raised ValueError")
