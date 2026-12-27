"""V-BUG-0009: mutable default smoother_kws shared across instances; user dict mutated."""
import pysindy as ps
a = ps.SmoothedFiniteDifference(); b = ps.SmoothedFiniteDifference()
shared = a.smoother_kws is b.smoother_kws
a.set_params(smoother_kws=a.smoother_kws) if False else None
a.smoother_kws["polyorder"] = 2
c = ps.SmoothedFiniteDifference()
print("shared default dict:", shared, "; fresh instance polyorder after editing a:", c.smoother_kws["polyorder"])
d = {"window_length": 9}; ps.SmoothedFiniteDifference(smoother_kws=d); print("user dict after:", d)
print("default arg object:", ps.SmoothedFiniteDifference.__init__.__defaults__[1])
print("VERDICT-CHECK:", "CONFIRMS" if shared and c.smoother_kws["polyorder"] == 2 and "axis" in d else "REFUTES")
