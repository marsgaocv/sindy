import warnings; warnings.simplefilter("ignore")
import numpy as np
from pysindy.differentiation import FiniteDifference
f = lambda t: np.sin(3*t)
for N in [101, 1001, 10001, 100001]:
    t = np.linspace(0, 1.7, N); x = f(t)[:,None]
    for order, d in [(2,1),(4,1),(8,1),(4,2),(8,2)]:
        a = FiniteDifference(order=order,d=d)._differentiate(x, t[1]-t[0])
        b = FiniteDifference(order=order,d=d)._differentiate(x, t)
        ex = 3**d*np.sin(3*t+d*np.pi/2)
        print(f"N={N} order={order} d={d}: err scalar {np.max(np.abs(a.ravel()-ex)):.2e} err array {np.max(np.abs(b.ravel()-ex)):.2e} |diff| {np.max(np.abs(a-b)):.1e}")
