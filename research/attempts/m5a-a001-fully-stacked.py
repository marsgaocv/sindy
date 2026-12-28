"""M5a attempt a001 (failed, kept): fully stacked certified STLSQ solve, not bitwise equal.

First implementation of the batched path (development only, never measured): Θ and Y stacked
as C-ordered (B, N, P)/(B, N, D) arrays, Gram matrices as one stacked matmul, the gate, a stacked
`numpy.linalg.cholesky`, `dpotrs` per member, and the refinement and SVD solve as stacked
products. Its per-iteration traces differed from the scalar loop by 1-2 ulp in Cholesky-path
coefficients (and by more in SVD-path coefficients of exactly rank-deficient members, which
amplify ulp differences), which the preregistered criterion (research/m5/M5A_PROTOCOL.md §5:
identical supports at every iteration, threshold-boundary cases within ulps) cannot tolerate.

Two independent causes, both reproduced below (env sindy-dev, NumPy 2.4.6 with OpenBLAS
0.3.31, SciPy 1.17.1 with OpenBLAS 0.3.30, 1 thread):
  (1) layout: NumPy returns the boolean column gather `theta[:, cols]` of the scalar path as an
      F-contiguous array (Θ itself is C-ordered), so `ts.T @ r` reaches BLAS with other
      transpose flags than a C-ordered stacked gather -> different rounding of the refinement
      residual product;
  (2) LAPACK: `numpy.linalg.cholesky` (NumPy's OpenBLAS) is not bitwise SciPy's `dpotrf`
      (`cho_factor`) on normalized Gram matrices (an earlier random-data check had matched).
Resolution (a002, the committed implementation): stack only the layout-independent gate
(eigvalsh of gathered Gram blocks, radius, margins); factor with SciPy's `dpotrf` and run the
refinement and SVD per member on the scalar path's own arrays.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ~/anaconda3/envs/sindy-dev/bin/python \
     research/attempts/m5a-a001-fully-stacked.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import sindy  # noqa: E402

rng = np.random.default_rng(0)
x = np.cumsum(rng.standard_normal((1000, 3)), axis=0) * 0.1
theta = sindy.Polynomial(2).transform(x)                     # (1000, 10), C-ordered
cols = np.zeros(10, bool)
cols[[0, 2, 5, 7]] = True
r = rng.standard_normal((1000, 3))

ts_scalar = theta[:, cols]                                    # F-contiguous, as _solve_block
ts_stacked = np.ascontiguousarray(theta[:, cols])[None]       # C items, as a001
print("(1) layout: theta[:, cols] F-contiguous:", ts_scalar.flags.f_contiguous,
      "| ts.T @ r bitwise equal:",
      np.array_equal(ts_scalar.T @ r, (ts_stacked.transpose(0, 2, 1) @ r[None])[0]))

n_diff = 0
for seed in range(16):
    xx = np.cumsum(np.random.default_rng(seed).standard_normal((1000, 3)), axis=0) * 0.1
    th = sindy.Polynomial(2).transform(xx)
    th = th / np.linalg.norm(th, axis=0)
    g = th.T @ th
    n_diff += not np.array_equal(np.linalg.cholesky(g), np.tril(cho_factor(g, lower=True)[0]))
print(f"(2) LAPACK: numpy.linalg.cholesky != scipy cho_factor on {n_diff}/16 normalized Grams")
