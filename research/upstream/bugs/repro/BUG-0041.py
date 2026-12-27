"""DiscreteSINDy.simulate rejects a list u although the docstring allows it (CA-5.12)."""
import inspect
import numpy as np
from _common import header, call, fmt_exc, result, not_applicable

ps = header("BUG-0041", "DiscreteSINDy.simulate(u=list) raises TypeError")
if not hasattr(ps, "DiscreteSINDy"):
    not_applicable("DiscreteSINDy absent")
n = 50
u = 0.5 * np.sin(np.arange(n))
x = np.zeros(n); x[0] = 1.0
for k in range(1, n):  # independent system: x_{k+1} = 0.5 x_k + u_k
    x[k] = 0.5 * x[k - 1] + u[k - 1]
fit_kw = {"t": 1} if "t" in inspect.signature(ps.DiscreteSINDy.fit).parameters else {}
m = ps.DiscreteSINDy(feature_library=ps.PolynomialLibrary(degree=1, include_bias=False))
m.fit(x[:, None], u=u[:, None], **fit_kw)
doc = [l.strip() for l in ps.DiscreteSINDy.simulate.__doc__.splitlines() if "A list" in l]
print("docstring:", doc)
steps = 10
ref = np.zeros(steps); ref[0] = 1.0
for k in range(1, steps):
    ref[k] = 0.5 * ref[k - 1] + u[k - 1]
arr, e_arr, _ = call(m.simulate, np.array([1.0]), steps, u=u[:steps, None])
lst, e_lst, _ = call(m.simulate, np.array([1.0]), steps, u=[float(v) for v in u[:steps]])
print("array u:", fmt_exc(e_arr), "max err vs independent recursion",
      None if e_arr else f"{np.max(np.abs(np.asarray(arr)[:, 0] - ref)):.1e}")
print("list u:", fmt_exc(e_lst))
result(bool(doc) and e_lst is not None)
