import warnings; warnings.simplefilter("ignore")
import numpy as np
from pysindy.differentiation import FiniteDifference
import pysindy.differentiation.finite_difference as m
t = np.linspace(0,2,1025); x = np.sin(3*t)[:,None]
fd = FiniteDifference(order=8)
called = {}
orig = fd._coefficients
def wrap(tt): called['c']=True; return orig(tt)
fd._coefficients = wrap
b = fd._differentiate(x, t)
print("nonuniform path used:", called.get('c', False))
a = FiniteDifference(order=8)._differentiate(x, t[1]-t[0])
print("max diff", np.nanmax(np.abs(a-b)), "argmax", np.nanargmax(np.abs(a-b)))
c = fd._coefficients.__self__ if hasattr(fd._coefficients,'__self__') else None
fd = FiniteDifference(order=8)
C = np.asarray(fd._coefficients(__import__('pysindy').utils.AxesArray(t, {"ax_time":0})))
C0 = FiniteDifference(order=8)._constant_coefficients(t[1]-t[0])
print(C.shape, np.max(np.abs(C - C0[None,:])), np.max(np.abs(C0)))
