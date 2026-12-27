"""FiniteDifference docs: drop_endpoints docstring inverted; order error message inequality reversed (LD-C18, DIF-07)."""
import numpy as np
from _common import header, call, result

ps = header("BUG-0029", "FiniteDifference drop_endpoints docstring and d/order error message inverted")
doc = ps.FiniteDifference.__doc__
line = [l.strip() for l in doc.splitlines() if "If False, endpoints" in l]
print("docstring:", line)
t = np.linspace(0, 1, 11); x = t[:, None] ** 2
d_true = np.asarray(ps.FiniteDifference(drop_endpoints=True)(x, t))
d_false = np.asarray(ps.FiniteDifference(drop_endpoints=False)(x, t))
print(f"NaNs with drop_endpoints=True: {int(np.isnan(d_true).sum())}; with False: {int(np.isnan(d_false).sum())}")
msg = ""
_, exc, _ = call(ps.FiniteDifference, d=4, order=1)  # stencil 2*((4+1)//2)-1+1 = 4 <= d
if exc is not None:
    msg = str(exc)
print("error for d=4, order=1:", msg[:160])
n_st = 2 * ((4 + 1) // 2) - 1 + 1
print(f"independent: stencil_size = {n_st}, d = 4; the requirement is d < stencil_size")
doc_inverted = bool(line) and np.isnan(d_true).sum() > 0 and np.isnan(d_false).sum() == 0
msg_inverted = "d >= stencil_size" in msg
result(doc_inverted or msg_inverted, f"docstring inverted: {doc_inverted}; message inverted: {msg_inverted}")
