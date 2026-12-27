"""FROLS never returns a model with all selected terms; drops the last term on exact data (OP-B-3)."""
import numpy as np
from _common import header, result

ps = header("BUG-0066", "FROLS silently drops the last selected term")
rng = np.random.default_rng(0)
X = rng.standard_normal((200, 3))
xi = np.array([1.0, 2.0, 3.0])
y = (X @ xi)[:, None]  # noise-free, well posed
ref = np.linalg.lstsq(X, y[:, 0], rcond=None)[0]  # independent: exact least squares
opt = ps.FROLS(max_iter=10).fit(X, y)
nnz_hist = [int(np.count_nonzero(h)) for h in opt.history_]
print("independent lstsq:", np.round(ref, 6))
print("FROLS coef_:", np.round(opt.coef_.ravel(), 4), "| history nnz:", nnz_hist)
result(max(nnz_hist) < 3 and np.max(np.abs(opt.coef_.ravel() - ref)) > 1e-3)
