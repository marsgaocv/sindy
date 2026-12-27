"""V-BUG-0029: FiniteDifference drop_endpoints docstring and d/order error text.
Independent check: count NaN rows produced for each flag value; compare with docstring text;
compute the stencil size by the code's own formula and test which inequality raises."""
import inspect, numpy as np, pysindy as ps
print("pysindy", ps.__version__, ps.__file__)
t = np.linspace(0, 1, 11); x = np.sin(t).reshape(-1, 1)
nan = {f: int(np.isnan(np.asarray(ps.FiniteDifference(drop_endpoints=f)(x, t))).sum()) for f in (False, True)}
doc = inspect.getdoc(ps.FiniteDifference)
doc_says_false_nan = "If False, endpoints will be set to np.nan" in doc
print("NaN rows:", nan, "| docstring 'If False, endpoints will be set to np.nan':", doc_says_false_nan)
doc_wrong = doc_says_false_nan and nan[False] == 0 and nan[True] > 0
msg = None
try:
    ps.FiniteDifference(d=4, order=1)
except ValueError as e:
    msg = str(e)
n_st = 2 * ((4 + 1) // 2) - 1 + 1
print("d=4, order=1: stencil", n_st, "raises:", msg is not None, "| msg:", msg)
msg_wrong = msg is not None and "d >= stencil_size" in msg  # it raises exactly when d >= stencil
# can d=1, order=1 (stencil 2) be constructed? i.e. requirement really is d < stencil
ok11 = ps.FiniteDifference(d=1, order=1) is not None
print("d=1 order=1 constructs:", ok11)
print("VERDICT-CHECK:", "CONFIRMS" if doc_wrong and msg_wrong else "PARTIAL")
