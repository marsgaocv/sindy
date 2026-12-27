"""Independent check BUG-0039: pickle round trip of AxesArray vs deepcopy."""
import copy, pickle
import numpy as np
import pysindy as ps
from pysindy.utils import AxesArray
print("pysindy", ps.__file__)
a = AxesArray(np.arange(6.0).reshape(3, 2), {"ax_time": 0, "ax_coord": 1})
print("orig axes", a.axes)
print("deepcopy axes", copy.deepcopy(a).axes)
b = pickle.loads(pickle.dumps(a))
print("type after pickle", type(b).__name__, "values equal", np.array_equal(np.asarray(a), np.asarray(b)))
try:
    ax = b.axes; lost = ax != a.axes; print("pickled axes", ax)
except AttributeError as e:
    lost = True; print("AttributeError:", e)
# Also: does a fitted SINDy model pickle and predict identically? (impact claim: models unaffected)
t = np.linspace(0, 2, 201); x = np.c_[np.cos(t), -np.sin(t)]
m = ps.SINDy().fit(x, t=t)
m2 = pickle.loads(pickle.dumps(m))
print("fitted model round trip predict equal:", np.allclose(m.predict(x), m2.predict(x)))
print("VERDICT-CHECK:", "CONFIRMS" if lost else "REFUTES")
