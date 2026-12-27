"""Probe the STLSQ Gram/Cholesky gate (optimizers._solve_block, GRAM_COND_MAX, D-0011)."""
import sys
import numpy as np
sys.path.insert(0, "/home/mars/sindy/src")
from sindy import optimizers as O

rng = np.random.default_rng(0)
N = 200
x = rng.standard_normal((N, 3))
# (a) exactly duplicated column, ridge alpha > 0 (STLSQ default alpha=0.05)
theta = np.column_stack([x, x[:, 0]])          # rank 3 of 4 columns
y = x @ np.array([[1.0], [2.0], [3.0]])
gram = O._gram(theta, y)
cols = np.ones(4, bool)
lam = np.linalg.eigvalsh(gram[0])
print("(a) eigenvalues of G:", lam)
for alpha in (0.0, 0.05, 1e-3):
    xs, r, c, m = O._solve_block(theta, y, gram, cols, [0], alpha)
    print(f"  alpha={alpha}: method={m} rank={r} of 4 cond={c:.3g}  (true rank "
          f"{np.linalg.matrix_rank(theta)})")
res = O.STLSQ(threshold=0.0, unbias=False).fit(theta, y)
print("  STLSQ(threshold=0, unbias=False) status rank", res.status.rank, "n_columns",
      res.status.n_columns, "cond", res.status.cond, "method", res.status.solve_method,
      "rank_deficient", res.status.rank_deficient)

# (b) many random draws: how often does a truly rank-deficient block get 'gram-cholesky'?
hits = 0; neg = 0
for s in range(500):
    r_ = np.random.default_rng(s)
    x = r_.standard_normal((100, 4))
    th = np.column_stack([x, x[:, :2] @ r_.standard_normal(2)])   # exact linear dependence
    g = O._gram(th, x[:, :1])
    lam = np.linalg.eigvalsh(g[0])
    _, r, c, m = O._solve_block(th, x[:, :1], g, np.ones(5, bool), [0], 0.05)
    hits += m == "gram-cholesky"
    neg += lam[0] <= 0
print(f"(b) 500 rank-deficient 5-col blocks, alpha=0.05: gram-cholesky chosen {hits} times "
      f"(lam_min<=0 in {neg}); each reports rank 5 when chosen")

# (c) reported cond: gram path reports sqrt(lmax/lmin) = cond(Theta_S), gate tests cond(G+aI).
th = np.column_stack([x[:, 0], x[:, 0] + 1e-5 * x[:, 1]])
g = O._gram(th, x[:, :1])
_, r, c, m = O._solve_block(th, x[:, :1], g, np.ones(2, bool), [0], 0.05)
_, r2, c2, m2 = O._solve_block(th, x[:, :1], None, np.ones(2, bool), [0], 0.05)
print(f"(c) nearly collinear pair, alpha=0.05: gram path {m} rank {r} cond {c:.4g}; "
      f"svd path rank {r2} cond {c2:.4g}; true cond(Theta_S)={np.linalg.cond(th):.4g}")
# (d) accuracy of gram path at the gate edge (alpha=0): cond(G)=1e6 -> cond(Theta)=1e3
for target in (1e2, 1e3, 1.2e3):
    u, _ = np.linalg.qr(rng.standard_normal((500, 6)))
    v, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    s = np.logspace(0, -np.log10(target), 6)
    A = (u * s) @ v.T
    b = A @ rng.standard_normal(6) + 1e-3 * rng.standard_normal(500)
    g = O._gram(A, b[:, None])
    xg, _, cg, mg = O._solve_block(A, b[:, None], g, np.ones(6, bool), [0], 0.0)
    xs_, _, _, _ = O._solve_block(A, b[:, None], None, np.ones(6, bool), [0], 0.0)
    print(f"(d) cond(Theta)={target:g}: method={mg} reported cond={cg:.4g} rel diff vs svd "
          f"{np.linalg.norm(xg-xs_)/np.linalg.norm(xs_):.2e}")
