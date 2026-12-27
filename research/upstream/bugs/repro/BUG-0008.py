"""SmoothedFiniteDifference always smooths along axis 0, whatever its differentiation axis (LD-C11)."""
import numpy as np
from scipy.signal import savgol_filter
from _common import header, result

ps = header("BUG-0008", "SmoothedFiniteDifference smooths along axis 0 (space for PDE data)")
xs = np.linspace(0, 1, 41)
t = np.linspace(0, 1, 101)
dt = t[1] - t[0]
u = (np.sin(8 * xs)[:, None] * t[None, :] ** 3)[..., None]  # (n_x, n_t, 1)
exact = np.sin(8 * xs)[:, None] * 3 * t[None, :] ** 2  # independent: analytic u_t
sfd = ps.SmoothedFiniteDifference(axis=1)
d = np.asarray(sfd(u, t))[..., 0]  # public call, array t
# Independent pipeline: savgol along time (exact for a cubic in t), then 2nd-order FD in time.
ref = np.gradient(savgol_filter(u, 11, 3, axis=1)[..., 0], dt, axis=1, edge_order=2)
inner = (slice(None), slice(5, -5))
e_ps = np.max(np.abs(d[inner] - exact[inner]))
e_ref = np.max(np.abs(ref[inner] - exact[inner]))
print(f"SmoothedFiniteDifference(axis=1).smoother_kws = {sfd.smoother_kws}")
print(f"max interior error vs analytic u_t: pysindy {e_ps:.3e}; time-axis smoothing {e_ref:.3e}")
result(sfd.smoother_kws.get("axis") == 0 and e_ps > 100 * e_ref)
