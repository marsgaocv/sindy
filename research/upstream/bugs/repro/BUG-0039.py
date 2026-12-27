"""AxesArray loses its axis metadata through pickle (CA-5.9)."""
import pickle
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0039", "AxesArray does not survive pickling")
from pysindy.utils import AxesArray
a = AxesArray(np.ones((3, 2)), {"ax_time": 0, "ax_coord": 1})
print("independent expectation: pickle round-trip preserves the object (pickle contract); "
      "copy.deepcopy keeps axes:", __import__("copy").deepcopy(a).axes if hasattr(a, "axes") else None)
b, exc, _ = call(lambda: pickle.loads(pickle.dumps(a)))
ax, exc2, _ = call(lambda: b.axes)
print("pickle.loads(pickle.dumps(a)):", fmt_exc(exc), "| .axes:", fmt_exc(exc2) if exc2 else ax)
result(exc is not None or exc2 is not None or ax != a.axes)
