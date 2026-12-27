"""drop_nan_samples keeps partially-NaN rows, contradicting its docstring (CA-5.7)."""
import numpy as np
from _common import header, call, fmt_exc, result

ps = header("BUG-0013", "drop_nan_samples docstring says 'either has a nan' but drops only all-NaN rows")
from pysindy.utils import AxesArray
from pysindy.utils.base import drop_nan_samples

ax = {"ax_sample": 0, "ax_coord": 1}
xr = np.array([[1.0, np.nan], [np.nan, np.nan], [3.0, 4.0]])
yr = np.ones((3, 2))
print("docstring:", drop_nan_samples.__doc__.strip().splitlines()[0])
# Independent: rows where neither x nor y has any NaN.
expected_rows = [i for i in range(3) if not (np.isnan(xr[i]).any() or np.isnan(yr[i]).any())]
out = drop_nan_samples(AxesArray(xr, ax), AxesArray(yr, ax))
kept = np.asarray(out[0])
print(f"expected rows kept per docstring: {expected_rows}; pysindy kept x =", kept.tolist())
t = np.arange(50) * 0.1
x = np.c_[np.sin(t), np.cos(t)]
xd = np.c_[np.cos(t), -np.sin(t)]
xd[10, 0] = np.nan
_, exc, _ = call(ps.SINDy().fit, x, t=0.1, x_dot=xd)
print("SINDy.fit with one NaN entry in x_dot:", fmt_exc(exc))
result(len(kept) != len(expected_rows))
