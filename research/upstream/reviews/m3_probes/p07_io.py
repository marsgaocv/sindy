"""save/load: silent differentiation fallback; multi-trajectory dt round trip; shape checks."""
import sys, json, tempfile, os
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
import sindy
t = np.arange(0, 5, 0.01)
X = np.column_stack([np.cos(t), -np.sin(t)])
d = tempfile.mkdtemp()
# (a) custom smoother -> reload silently substitutes FiniteDifference()
sfd = sindy.SmoothedFiniteDifference(smoother=lambda x: x)
m = sindy.SINDy(differentiation=sfd).fit(X, dt=0.01)
p = sindy.save(m, os.path.join(d, "a.json"))
m2 = sindy.load(p)
print("(a) saved differentiation:", m.differentiation.params(), "-> loaded:", m2.differentiation.params())
# (a') unknown differentiation type in doc (e.g. future version) -> also silently replaced
doc = json.loads(p.read_text()); doc["differentiation"] = {"type": "spectral"}
m3 = sindy.io.from_dict(doc)
print("(a') 'spectral' loaded as:", m3.differentiation.params())
# (b) multi-trajectory scalar dt round trip, forecast(steps)
mm = sindy.SINDy().fit([X, X[::-1].copy()], dt=0.01)
p = sindy.save(mm, os.path.join(d, "b.json")); mb = sindy.load(p)
print("(b) dt", mm.dt, "->", mb.dt, "forecast equal:",
      np.array_equal(mm.forecast(X[0], steps=5).states, mb.forecast(X[0], steps=5).states))
# (c) coefficient shape not validated on load
doc = json.loads(p.read_text()); doc["coefficients"] = doc["coefficients"][:-1]
try:
    mc = sindy.io.from_dict(doc); print("(c) truncated coefficients accepted; coef shape", mc.coefficients.shape,
                                        "terms", len(mc.terms))
    mc.predict_derivative(X)
except Exception as e:
    print("(c) error at use:", type(e).__name__, str(e)[:90])
