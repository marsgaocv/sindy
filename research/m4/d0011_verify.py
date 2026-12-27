"""m4-d0011: verify the certified Gram/Cholesky fast path of STLSQ (`_solve_block`, D-0011)
against the acceptance criterion fixed in research/m4/D0011_CRITERION.md (D-0013 condition 2).

Every quantity called "exact" is computed from the stored float64 data without rounding:
  * G* = Θ_SᵀΘ_S and b* = Θ_Sᵀy via TwoProduct splitting and iterated math.fsum (each fsum is the
    correctly rounded exact sum; iterating on the remainder until it is 0 gives an exact
    expansion), converted to integers over a common power-of-two denominator;
  * exact rank by fraction-free elimination; eigenvalue brackets by Sylvester inertia of
    G* − μI (signs of the leading principal minors, Bareiss, exact integers) and bisection;
  * x* = exact rational solve of (G* + αI) x = b*.
No mpmath is needed (the sindy-dev env has none); exact rationals are stronger anyway.

Run:  /home/mars/anaconda3/envs/sindy-dev/bin/python research/m4/d0011_verify.py [--quick]
Writes results/reports/m4_d0011_verify.json (the .md summary is written by hand from it).
Does not modify src/.  BLAS threads are pinned to 1 (determinism across worker processes).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from fractions import Fraction  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import sindy  # noqa: E402
from sindy import optimizers as O  # noqa: E402

EPS = float(np.finfo(np.float64).eps)
RANK_CERT, GRAM_COND_MAX = O.RANK_CERT, O.GRAM_COND_MAX
QUICK = "--quick" in sys.argv

# =========================================================================== exact arithmetic
_SPLIT = 134217729.0  # 2**27 + 1


def _two_prod(a, b):
    p = a * b
    c = _SPLIT * a
    ah = c - (c - a)
    al = a - ah
    c = _SPLIT * b
    bh = c - (c - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _exact_sum(terms):
    """Exact sum of a float array as a Fraction (iterated correctly rounded fsum)."""
    parts = []
    arr = terms
    for _ in range(40):
        s = math.fsum(arr)
        if s == 0.0:
            break
        parts.append(s)
        arr = np.concatenate([terms, -np.asarray(parts)])
    else:
        raise RuntimeError("exact sum did not terminate")
    return sum((Fraction(s) for s in parts), Fraction(0))


def _exact_dot(a, b):
    p, e = _two_prod(a, b)
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(e))):
        raise OverflowError("TwoProduct overflow")
    # TwoProduct is exact only without underflow: |e| must stay far above the subnormal range
    small = np.abs(np.concatenate([a, b]))
    small = small[small > 0]
    if small.size and small.min() < 1e-140:
        raise ValueError("entries too small for exact TwoProduct")
    return _exact_sum(np.concatenate([p, e]))


class Exact:
    """Exact Gram data of one block and the derived exact quantities."""

    def __init__(self, a, y):
        n, k = a.shape
        self.k = k
        G = [[None] * k for _ in range(k)]
        for i in range(k):
            for j in range(i, k):
                G[i][j] = G[j][i] = _exact_dot(a[:, i], a[:, j])
        b = [_exact_dot(a[:, i], y) for i in range(k)]
        den = 1
        for v in [x for row in G for x in row] + b:
            den = max(den, v.denominator)          # all denominators are powers of two
        self.D = den
        self.Gi = [[int(x * den) for x in row] for row in G]
        self.bi = [int(x * den) for x in b]
        self.G, self.b = G, b
        self.rank = _int_rank([row[:] for row in self.Gi])
        self._ncount = 0

    # ---- inertia: number of eigenvalues of G* strictly below mu
    def count_below(self, mu: Fraction):
        a, bb = mu.numerator, mu.denominator
        k = self.k
        M = [[bb * self.Gi[i][j] - (a * self.D if i == j else 0) for j in range(k)] for i in range(k)]
        self._ncount += 1
        minors = _bareiss_minors(M)
        if minors is None:
            return None
        neg, prev = 0, 1
        for d in minors:
            if (d > 0) != (prev > 0):
                neg += 1
            prev = d
        return neg

    def _cnt(self, mu, lo, hi):
        c = self.count_below(mu)
        while c is None:                            # mu is (a minor-) root: nudge inside bracket
            mu = mu + (hi - lo) / (1 << 24) if hi > lo else mu * (1 + Fraction(1, 1 << 30))
            c = self.count_below(mu)
        return mu, c

    def brackets(self, lam_hat_min, lam_hat_max, e_rad):
        """Brackets [l1,u1] ∋ λ*_min and [lk,uk] ∋ λ*_max (λ*_min = 0 exactly if rank < k)."""
        k = self.k
        if self.rank < k:
            self.l1 = self.u1 = Fraction(0)
        else:
            u = Fraction(max(abs(lam_hat_min) + 2 * e_rad, 1e-300))
            mu, c = self._cnt(u, Fraction(0), u)
            while c < 1:
                u *= 4
                u, c = self._cnt(u, Fraction(0), u)
            while True:                              # geometric phase
                m = u / 4
                m, c = self._cnt(m, Fraction(0), u)
                if c >= 1:
                    u = m
                else:
                    break
            self.l1, self.u1 = m, u
        lk = Fraction(max(lam_hat_max * (1 - 1e-6) - 2 * e_rad, 0.0))
        uk = Fraction(lam_hat_max * (1 + 1e-6) + 2 * e_rad + 1e-300)
        lk, c = self._cnt(lk, lk, uk)
        while c >= k and lk > 0:
            lk /= 2
            lk, c = self._cnt(lk, Fraction(0), uk)
        uk, c = self._cnt(uk, lk, uk)
        while c < k:
            uk *= 2
            uk, c = self._cnt(uk, lk, uk)
        self.lk, self.uk = lk, uk
        self.refine(1e-14)

    def _refine_min(self):
        if self.rank < self.k:
            return
        m = (self.l1 + self.u1) / 2
        m, c = self._cnt(m, self.l1, self.u1)
        if c >= 1:
            self.u1 = m
        else:
            self.l1 = m

    def _refine_max(self):
        m = (self.lk + self.uk) / 2
        m, c = self._cnt(m, self.lk, self.uk)
        if c >= self.k:
            self.uk = m
        else:
            self.lk = m

    def refine(self, rel):
        while self.rank == self.k and (self.u1 - self.l1) > rel * self.u1:
            self._refine_min()
        while (self.uk - self.lk) > rel * self.uk:
            self._refine_max()

    def lam_min(self):
        return float((self.l1 + self.u1) / 2)

    def lam_max(self):
        return float((self.lk + self.uk) / 2)

    def gate_exact(self, alpha):
        """Exact truth of the gate: λmin ≥ RANK_CERT·λmax and λmax+α ≤ GRAM_COND_MAX(λmin+α)."""
        c, C, a = Fraction(RANK_CERT), Fraction(GRAM_COND_MAX), Fraction(alpha)
        r1 = r2 = None
        for _ in range(400):
            if r1 is None:
                if self.l1 >= c * self.uk and self.uk > 0:
                    r1 = True
                elif self.u1 < c * self.lk or self.uk == 0:
                    r1 = False
            if r2 is None:
                if self.uk + a <= C * (self.l1 + a):
                    r2 = True
                elif self.lk + a > C * (self.u1 + a):
                    r2 = False
            if r1 is not None and r2 is not None:
                return r1, r2
            if r1 is False:                          # gate already false
                return r1, r2 if r2 is not None else None
            self._refine_min()
            self._refine_max()
        return r1, r2

    def eps_rank(self, tau):
        """(r*_tau, band_occupied) with r*_tau = #{σ*_i > τ σ*_1} (via λ = σ²)."""
        lmax = self.lk
        t2 = Fraction(tau) ** 2
        mu, c = self._cnt(t2 * lmax, Fraction(0), lmax)
        _, c_lo = self._cnt(t2 * lmax / 10000, Fraction(0), lmax)
        _, c_hi = self._cnt(t2 * lmax * 10000, Fraction(0), lmax)
        return self.k - c, c_lo != c_hi

    def solve(self, alpha):
        """x* of (G* + αI) x = b* (None if singular)."""
        k = self.k
        a = Fraction(alpha)
        A = [[self.G[i][j] + (a if i == j else 0) for j in range(k)] + [self.b[i]] for i in range(k)]
        for c in range(k):
            p = next((r for r in range(c, k) if A[r][c] != 0), None)
            if p is None:
                return None
            A[c], A[p] = A[p], A[c]
            piv = A[c][c]
            for r in range(c + 1, k):
                if A[r][c] != 0:
                    f = A[r][c] / piv
                    A[r] = [x - f * y for x, y in zip(A[r], A[c])]
        x = [Fraction(0)] * k
        for c in range(k - 1, -1, -1):
            s = A[c][k] - sum(A[c][j] * x[j] for j in range(c + 1, k))
            x[c] = s / A[c][c]
        return np.array([float(v) for v in x])


def _bareiss_minors(M):
    """Leading principal minors of an integer matrix by Bareiss (no pivoting); None if a zero
    pivot occurs before the end (then the minor sequence cannot give the inertia directly)."""
    n = len(M)
    prev = 1
    minors = []
    for kk in range(n):
        piv = M[kk][kk]
        minors.append(piv)
        if piv == 0:
            return None
        if kk == n - 1:
            break
        rk = M[kk]
        for i in range(kk + 1, n):
            ri = M[i]
            mik = ri[kk]
            for j in range(kk + 1, n):
                ri[j] = (ri[j] * piv - mik * rk[j]) // prev
        prev = piv
    return minors


def _int_rank(M):
    n = len(M)
    m = len(M[0]) if n else 0
    rank, prev, row = 0, 1, 0
    for col in range(m):
        p = next((r for r in range(row, n) if M[r][col] != 0), None)
        if p is None:
            continue
        M[row], M[p] = M[p], M[row]
        piv = M[row][col]
        for i in range(row + 1, n):
            mic = M[i][col]
            for j in range(col, m):
                M[i][j] = (M[i][j] * piv - mic * M[row][j]) // prev
        prev = piv
        row += 1
        rank += 1
        if row == n:
            break
    return rank


# =========================================================================== block evaluation
def unc_radius(g, n):
    k = g.shape[0]
    lam = np.linalg.eigvalsh(g)
    gam = n * EPS / (1 - n * EPS)
    return gam * float(np.trace(g)) + 4 * k * EPS * float(abs(lam[-1])), lam


def in_uncertain(lam, e, alpha):
    l1, lk = float(lam[0]), float(lam[-1])
    rank_und = (l1 - e) < RANK_CERT * (lk + e) and (l1 + e) >= RANK_CERT * (lk - e)
    cond_und = (lk + e + alpha) > GRAM_COND_MAX * (l1 - e + alpha) and \
        (lk - e + alpha) <= GRAM_COND_MAX * (l1 + e + alpha)
    return bool(rank_und or cond_und)


def rel(x, ref):
    if x is None or ref is None:
        return None
    nr = np.linalg.norm(ref)
    return float(np.linalg.norm(np.ravel(x) - ref) / nr) if nr > 0 else None


def eval_block(theta, y, alpha, cols=None, gram=None, exact=True, solve_block=None):
    """All per-block measurements. theta: full design (cols selects S); y: (N,) target."""
    sb = solve_block or O._solve_block
    n = theta.shape[0]
    y2 = y[:, None]
    if cols is None:
        cols = np.ones(theta.shape[1], bool)
    if gram is None:
        gram = O._gram(theta, y2)
    k = int(cols.sum())
    a = np.ascontiguousarray(theta[:, cols])
    x_p, r_p, c_p, m_p = sb(theta, y2, gram, cols, [0], alpha)
    x_s, r_s, c_s, _ = O._solve_block(theta, y2, None, cols, [0], alpha)
    _, r_p0, c_p0, m_p0 = sb(theta, y2, gram, cols, [0], 0.0)
    g = gram[0][np.ix_(cols, cols)]
    e_rad, lam = unc_radius(g, n)
    rec = {"N": n, "k": k, "alpha": alpha, "path": m_p, "rank_rep": int(r_p),
           "cond_rep": float(c_p), "path_alpha0": m_p0, "rank_rep_alpha0": int(r_p0),
           "cond_rep_alpha0": float(c_p0), "rank_svd": int(r_s), "cond_svd": float(c_s),
           "lam_hat_min": float(lam[0]), "lam_hat_max": float(lam[-1]),
           "E_over_lammax": float(e_rad / lam[-1]) if lam[-1] > 0 else None,
           "rank_margin": float(lam[0] / (RANK_CERT * lam[-1]) - 1) if lam[-1] > 0 else None,
           "cond_margin": float(GRAM_COND_MAX * (lam[0] + alpha) / (lam[-1] + alpha) - 1)
           if lam[-1] + alpha > 0 else None,
           "in_U": in_uncertain(lam, e_rad, alpha)}
    old_gate = bool(lam[0] > 0 and (lam[-1] + alpha) <= GRAM_COND_MAX * (lam[0] + alpha))
    rec["old_gate_pre_M3M1"] = old_gate and n >= k
    x_c = None
    try:
        cf = cho_factor(g + alpha * np.eye(k), lower=True, check_finite=False)
        x_c = cho_solve(cf, gram[1][np.ix_(cols, [0])], check_finite=False)[:, 0]
        if not np.all(np.isfinite(x_c)):
            x_c = None
    except np.linalg.LinAlgError:
        x_c = None
    if not exact:
        return rec
    ex = Exact(a, y)
    ex.brackets(float(lam[0]), float(lam[-1]), e_rad)
    lmin, lmax = ex.lam_min(), ex.lam_max()
    kap_t = math.sqrt(lmax / lmin) if lmin > 0 else float("inf")
    kap_r = (lmax + alpha) / (lmin + alpha) if (lmin + alpha) > 0 else float("inf")
    g_rank, g_cond = ex.gate_exact(alpha)
    tau = EPS * max(n, k)
    r_tau, band = ex.eps_rank(tau)
    xstar = ex.solve(alpha) if (alpha > 0 or ex.rank == k) else None
    rec.update({"rank_exact": ex.rank, "rank_eps_exact": r_tau, "eps_rank_band": band,
                "lam_exact_min": lmin, "lam_exact_max": lmax, "kappa_theta_exact": kap_t,
                "kappa_reg_exact": kap_r, "gate_exact_rank": g_rank, "gate_exact_cond": g_cond,
                "e_svd": rel(x_s[:, 0], xstar),
                "e_chol": rel(x_p[:, 0], xstar) if m_p == "gram-cholesky" else None,
                "e_chol_hypothetical": rel(x_c, xstar),
                "lam_err_over_E": (max(abs(lam[0] - lmin), abs(lam[-1] - lmax)) / e_rad)
                if e_rad > 0 else None,
                "n_inertia_evals": ex._ncount})
    return rec


def judge(rec):
    """Criterion flags for one block record (list of violated criterion IDs, excused list)."""
    v, exc = [], []
    if "rank_exact" not in rec:
        return v, exc
    k, alpha = rec["k"], rec["alpha"]
    kt = rec["kappa_theta_exact"]
    chol = rec["path"] == "gram-cholesky"
    if chol:
        if rec["rank_exact"] != k:
            v.append("A1")
        if not kt <= 1.01e4:
            v.append("A2")
        ec, es = rec["e_chol"], rec["e_svd"]
        if ec is not None:
            bound = max(10 * (es or 0.0), 10 * (k + math.sqrt(rec["N"])) * EPS * rec["kappa_reg_exact"])
            if not ec <= bound:
                v.append("B1")
            if not ec <= 1e-8:
                v.append("B2")
        if rec["rank_rep"] != k or not abs(rec["cond_rep"] / kt - 1) <= 0.01:
            v.append("C1")
        if not (rec["gate_exact_rank"] is True and rec["gate_exact_cond"] is True):
            v.append("D1")
        if rec["in_U"]:
            v.append("D2")
    else:
        if rec["rank_rep"] != rec["rank_eps_exact"]:
            (exc if rec["eps_rank_band"] else v).append("C2")
        c = rec["cond_rep"]
        if kt <= 1e8:
            if not abs(c / kt - 1) <= 0.01:
                v.append("C3")
        elif not c >= 1e6:
            v.append("C3")
    # C4: alpha-independence of the diagnostics
    if rec["path_alpha0"] == rec["path"]:
        if rec["rank_rep_alpha0"] != rec["rank_rep"] or not (
                rec["cond_rep_alpha0"] == rec["cond_rep"]
                or (math.isinf(rec["cond_rep"]) and math.isinf(rec["cond_rep_alpha0"]))):
            v.append("C4")
    else:                                            # other path: check it against κ*_Θ as well
        c0 = rec["cond_rep_alpha0"]
        if rec["path_alpha0"] == "gram-cholesky":
            if rec["rank_rep_alpha0"] != k or not abs(c0 / kt - 1) <= 0.01:
                v.append("C4")
        else:
            if kt <= 1e8 and not abs(c0 / kt - 1) <= 0.01:
                v.append("C4")
            if kt > 1e8 and not c0 >= 1e6:
                v.append("C4")
    return v, exc


# =========================================================================== case generators
def design(n, k, cond, rng, s=None):
    u, _ = np.linalg.qr(rng.standard_normal((n, k)))
    v, _ = np.linalg.qr(rng.standard_normal((k, k)))
    if s is None:
        s = np.logspace(0, -np.log10(cond), k)
    return (u * s) @ v.T


def target(a, rng, noise=1e-3):
    xi = rng.standard_normal(a.shape[1])
    y = a @ xi
    return y + noise * np.linalg.norm(y) / math.sqrt(len(y)) * rng.standard_normal(len(y))


def make_case(spec):
    fam, kind, p = spec
    rng = np.random.default_rng(p.get("seed", 0))
    cols = None
    if fam == "F1":                                  # p01 (b), verbatim generator
        r_ = np.random.default_rng(p["seed"])
        x = r_.standard_normal((100, 4))
        th = np.column_stack([x, x[:, :2] @ r_.standard_normal(2)])
        return th, x[:, 0].copy(), p["alpha"], None
    if fam == "F2":
        n = p["N"]
        if kind == "int_comb":
            x = rng.integers(-50, 51, (n, 4)).astype(float)
            w = rng.integers(-5, 6, 2).astype(float)
            th = np.column_stack([x, x[:, :2] @ w])
        elif kind == "duplicate":
            x = rng.standard_normal((n, 4))
            th = np.column_stack([x, x[:, 1]])
        else:                                        # power-of-two multiples (exact in float)
            x = rng.standard_normal((n, 4))
            th = np.column_stack([x, 2.0 ** -20 * x[:, 0], 8.0 * x[:, 0] + 0.0])
        return th, target(x, rng), p["alpha"], None
    if fam == "F3":
        n, k = 300, 6
        if kind == "sweep":
            a = design(n, k, p["cond"], rng)
        elif kind == "edge_rank":                    # cond(Θ) = 1e4 (1+δ): rank certificate edge
            a = design(n, k, None, rng, s=np.r_[np.logspace(0, -3, k - 1), 1e-4 / (1 + p["delta"])])
        elif kind == "edge_cond0":                   # α=0: cond(G) = 1e6 ⇔ cond(Θ) = 1e3 (1+δ)
            a = design(n, k, None, rng, s=np.r_[np.logspace(0, -2, k - 1), 1e-3 / (1 + p["delta"])])
        else:                                        # α>0 small: cond(G+αI) = 1e6 (1+δ)
            al = p["alpha"]
            lmin = (1 + al) / (1e6 * (1 + p["delta"])) - al
            a = design(n, k, None, rng, s=np.r_[np.logspace(0, -2, k - 1), math.sqrt(lmin)])
        return a, target(a, rng), p["alpha"], None
    if fam == "F4":
        t = np.arange(0, 10, 0.01)
        if kind == "poly_identity_2d":
            x = np.column_stack([np.cos(t), -np.sin(t)]) + 1e-3 * rng.standard_normal((t.size, 2))
            lib = sindy.Polynomial(2) + sindy.Polynomial(1, include_bias=False)
        else:
            x = rng.standard_normal((t.size, 3))
            lib = sindy.Polynomial(3) + sindy.Polynomial(1, include_bias=False)
        th = lib.transform(x)
        y = sindy.finite_difference(x, 0.01)[:, 0]
        P = th.shape[1]
        if p["sub"] == "full":
            cols = np.ones(P, bool)
        else:
            sr = np.random.default_rng(1000 + p["sub"])
            cols = sr.random(P) < 0.6
            cols[sr.integers(P)] = True
        return th, y, p["alpha"], cols
    if fam == "F5":
        n, k = 500, 6
        x = rng.standard_normal((n, k))
        sc = 10.0 ** np.linspace(-p["span"], p["span"], k)
        rng.shuffle(sc)
        a = x * sc
        return a, target(a, rng), p["alpha"], None
    if fam == "F6":
        lo, w = p["range"]
        n = p["N"]
        if kind == "vander1d":
            x = lo + w * rng.random(n)
            a = np.vander(x, p["deg"] + 1, increasing=True)
        else:
            x = lo + w * rng.random((n, 2))
            a = sindy.Polynomial(p["deg"]).transform(x)
        return a, target(a, rng), p["alpha"], None
    if fam == "F7":
        n = p["N"]
        if kind == "design":
            k = p["k"]
            a = design(n, k, None, rng, s=np.r_[np.logspace(0, -1, k - 1), p["smin"]])
        elif kind == "offset_poly":
            x = 1000.0 + rng.random(n)
            a = np.column_stack([np.ones(n), x, x * x])
        elif kind == "lorenz_poly2":
            x = rng.standard_normal((n, 3)) * [8, 9, 8] + [0, 0, 25]
            a = sindy.Polynomial(2).transform(x)
        elif kind == "offset_gauss":                 # mean ≫ spread: tr(G) ≫ λ_min
            x = rng.standard_normal((n, 3))
            a = np.column_stack([np.ones(n), x[:, 0] + p["off"], x[:, 1], x[:, 2]])
        else:
            a = rng.standard_normal((n, p["k"]))
        return a, target(a, rng), p["alpha"], None
    if fam == "F12":                                 # N = 1e7: formation error at the accuracy edge
        a = design(p["N"], 5, None, rng, s=np.r_[np.logspace(0, -1, 4), p["smin"]])
        return a, target(a, rng), p["alpha"], None
    if fam == "F8":
        a = design(300, 6, p["cond"], rng)
        return a, target(a, rng), p["alpha"], None
    if fam == "F9":
        n = p["N"]
        x = rng.standard_normal(n)
        z = rng.standard_normal(n)
        a = np.column_stack([np.ones(n), 1 + p["e"] * z, x, x * x])
        return a, target(a, rng), p["alpha"], None
    if fam == "F10":
        n, k = p["N"], p["k"]
        a = rng.standard_normal((n, k)) if p["cond"] is None else \
            (design(max(n, k), k, p["cond"], rng)[:n] if n >= k else
             rng.standard_normal((n, k)) * np.logspace(0, -np.log10(p["cond"]), k))
        return a, target(a, rng), p["alpha"], None
    if fam == "F11":
        a = rng.standard_normal((p["N"], p["k"]))
        return a, target(a, rng), p["alpha"], None
    raise ValueError(fam)


def specs():
    S = []
    for alpha in (0.05, 0.0):
        S += [("F1", "p01b", {"seed": s, "alpha": alpha}) for s in range(500)]
    seeds = range(4 if QUICK else 10)
    for kind in ("int_comb", "duplicate", "pow2"):
        for n in (20, 100, 1000):
            for alpha in (0.0, 1e-6, 0.05, 1.0):
                S += [("F2", kind, {"N": n, "alpha": alpha, "seed": s}) for s in seeds]
    for c in np.logspace(2, 10, 33):
        for alpha in (0.0, 0.05, 1e-6):
            S.append(("F3", "sweep", {"cond": float(c), "alpha": alpha, "seed": 7}))
    deltas = [s * d for d in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9) for s in (1, -1)] + [0.0]
    for d in deltas:
        for s in range(3):
            S.append(("F3", "edge_rank", {"delta": d, "alpha": 0.05, "seed": 100 + s}))
            S.append(("F3", "edge_cond0", {"delta": d, "alpha": 0.0, "seed": 200 + s}))
            S.append(("F3", "edge_condA", {"delta": d, "alpha": 1e-7, "seed": 300 + s}))
    for kind in ("poly_identity_2d", "poly_identity_3d"):
        for s in range(3 if QUICK else 6):
            for sub in ["full"] + list(range(10)):
                for alpha in (0.0, 0.05):
                    S.append(("F4", kind, {"seed": s, "sub": sub, "alpha": alpha}))
    for span in (0.5, 1.0, 1.5, 1.75, 2.0, 2.25, 2.5, 4.0, 8.0):
        for s in range(5):
            for alpha in (0.0, 0.05):
                S.append(("F5", "scaled", {"span": span, "alpha": alpha, "seed": s}))
    for rg in ((1.0, 1e-3), (1.0, 1e-2), (0.0, 1.0), (10.0, 0.1), (-1.0, 2.0)):
        for deg in (3, 4, 5):
            for n in (200, 2000):
                for alpha in (0.0, 0.05, 1e-8):
                    S.append(("F6", "vander1d", {"range": rg, "deg": deg, "N": n, "alpha": alpha, "seed": deg}))
        for alpha in (0.0, 0.05):
            S.append(("F6", "poly2d", {"range": rg, "deg": 3, "N": 500, "alpha": alpha, "seed": 3}))
    big = (100_000,) if QUICK else (100_000, 1_000_000)
    for n in big:
        for smin in (1e-3 * 1.002, 1e-3 * 0.998, 1e-3 * 1.0002, 0.9e-3):
            S.append(("F7", "design", {"N": n, "k": 5, "smin": smin, "alpha": 0.0, "seed": 1}))
        for smin in (1e-4 * 1.002, 1e-4 * 0.998, 1.1e-4):
            S.append(("F7", "design", {"N": n, "k": 5, "smin": smin, "alpha": 0.05, "seed": 2}))
        S.append(("F7", "offset_poly", {"N": n, "alpha": 0.0, "seed": 3}))
        S.append(("F7", "offset_poly", {"N": n, "alpha": 0.05, "seed": 3}))
        S.append(("F7", "lorenz_poly2", {"N": n, "alpha": 0.05, "seed": 4}))
        S.append(("F7", "lorenz_poly2", {"N": n, "alpha": 0.0, "seed": 4}))
        for off in (10.0, 100.0, 1000.0):
            S.append(("F7", "offset_gauss", {"N": n, "off": off, "alpha": 0.0, "seed": 5}))
        S.append(("F7", "gauss", {"N": n, "k": 6, "alpha": 0.05, "seed": 6}))
    if not QUICK:
        for smin, alpha in ((1e-3 * 1.002, 0.0), (1e-3 * 1.0002, 0.0), (1.1e-4, 0.05), (3e-3, 0.0)):
            S.append(("F12", "design_1e7", {"N": 10_000_000, "smin": smin, "alpha": alpha, "seed": 8}))
    for c in (1e2, 1e3, 3e3, 9.9e3, 1.01e4, 1e5):
        for alpha in (1e-12, 1e-10, 1e-8, 1e-7, 1e-6):
            for s in range(2):
                S.append(("F8", "tiny_alpha", {"cond": c, "alpha": alpha, "seed": s}))
    for e in np.logspace(-1, -10, 10):
        for n in (200, 5000):
            for alpha in (0.0, 0.05):
                for s in range(2):
                    S.append(("F9", "const_nearconst", {"e": float(e), "N": n, "alpha": alpha, "seed": s}))
    for k in (3, 5, 8):
        for n in (k - 1, k, k + 1, k + 2):
            for cond in (None, 1e3, 1e5):
                for alpha in (0.0, 0.05):
                    for s in range(3):
                        S.append(("F10", "n_near_k", {"N": n, "k": k, "cond": cond, "alpha": alpha, "seed": s}))
    for n in (100, 1000, 10000):
        for k in (3, 6, 10, 15):
            for alpha in (0.0, 0.05):
                for s in range(5):
                    S.append(("F11", "gauss", {"N": n, "k": k, "alpha": alpha, "seed": s}))
    return S


def run_spec(spec):
    t0 = time.perf_counter()
    try:
        th, y, alpha, cols = make_case(spec)
        rec = eval_block(th, y, alpha, cols)
        rec["violations"], rec["excused"] = judge(rec)
    except Exception as e:  # noqa: BLE001  (recorded, never hidden)
        rec = {"error": f"{type(e).__name__}: {e}"}
    rec.update({"family": spec[0], "kind": spec[1], "params": spec[2],
                "seconds": time.perf_counter() - t0})
    return rec


# =========================================================================== end to end (E)
class Spy:
    """Records every _solve_grouped call (support, raw) and every _solve_block call."""

    def __init__(self):
        self.calls, self.blocks = [], []

    def __enter__(self):
        self.og, self.ob = O._solve_grouped, O._solve_block
        spy = self

        def grouped(theta, y, support, alpha, gram=None):
            out = spy.og(theta, y, support, alpha, gram)
            spy.calls.append((support.copy(), out[0].copy(), alpha))
            return out

        def block(theta, y, gram, cols, idx, alpha):
            out = spy.ob(theta, y, gram, cols, idx, alpha)
            spy.blocks.append((cols.copy(), list(idx), alpha, out[3]))
            return out
        O._solve_grouped, O._solve_block = grouped, block
        return self

    def __exit__(self, *a):
        O._solve_grouped, O._solve_block = self.og, self.ob


def fit_pair(theta, y, opt):
    with Spy() as s1:
        r1 = opt.fit(theta, y)
    g = O._gram
    O._gram = lambda t, yy: None
    try:
        with Spy() as s2:
            r2 = opt.fit(theta, y)
    finally:
        O._gram = g
    return r1, r2, s1, s2


def e2e_cases():
    C = []
    t = np.arange(0, 10, 0.01)
    lib = sindy.Polynomial(2) + sindy.Polynomial(1, include_bias=False)
    for seed in range(40):
        x = np.column_stack([np.cos(t), -np.sin(t)]) + 1e-3 * np.random.default_rng(seed).standard_normal((t.size, 2))
        th, y = lib.transform(x), sindy.finite_difference(x, 0.01)
        for opt in (O.STLSQ(threshold=0.0, unbias=False), O.STLSQ(), O.STLSQ(threshold=0.05)):
            C.append(("E1_poly_identity", seed, th, y, opt))
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = 1.0 + 1e-2 * rng.random((2000, 1))
        th = sindy.Polynomial(5).transform(x)
        xi = np.zeros((6, 1)); xi[1, 0], xi[2, 0] = 1.0, -1.0
        y = th @ xi + 1e-6 * rng.standard_normal((2000, 1))
        for opt in (O.STLSQ(threshold=0.1), O.STLSQ(threshold=0.5, alpha=1e-8, unbias=False)):
            C.append(("E2_vander_narrow", seed, th, y, opt))
    for seed in range(10):
        rng = np.random.default_rng(seed)
        th = rng.standard_normal((500, 8)) * 10.0 ** np.linspace(-4, 4, 8)
        xi = np.where(rng.random((8, 2)) < 0.4, rng.standard_normal((8, 2)) / 10.0 ** np.linspace(-4, 4, 8)[:, None], 0)
        y = th @ xi + 1e-3 * rng.standard_normal((500, 2))
        for opt in (O.STLSQ(threshold=0.05), O.STLSQ(threshold=0.05, normalize_columns=True),
                    O.STLSQ(threshold=0.05, normalize_columns=True, unbias=False)):
            C.append(("E3_scaled", seed, th, y, opt))

    def lorenz(tt, s):
        return [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]]
    from scipy.integrate import solve_ivp
    for n in ((20_000,) if QUICK else (20_000, 100_000)):
        tt = np.arange(n) * 0.002
        X = solve_ivp(lorenz, (0, tt[-1]), [-8, 8, 27], t_eval=tt, rtol=1e-10, atol=1e-10).y.T
        X = X + 0.01 * np.random.default_rng(0).standard_normal(X.shape)
        y = sindy.finite_difference(X, 0.002)
        for deg in (2, 3, 4):
            th = sindy.Polynomial(deg).transform(X)
            for opt in (O.STLSQ(threshold=0.1), O.STLSQ(threshold=0.1, alpha=1e-10),
                        O.STLSQ(threshold=0.1, unbias=False), O.STLSQ(threshold=0.5, normalize_columns=True)):
                C.append((f"E4_lorenz_N{n}", deg, th, y, opt))
    for seed in range(10):
        rng = np.random.default_rng(seed)
        th = rng.standard_normal((12, 10))
        y = th[:, :3] @ np.array([[1.0], [-0.5], [0.3]]) + 1e-3 * rng.standard_normal((12, 1))
        C.append(("E6_N_near_P", seed, th, y, O.STLSQ(threshold=0.1)))
        C.append(("E6_N_near_P", seed, th, y, O.STLSQ(threshold=0.1, alpha=0.0, unbias=False)))
    for seed in range(20):                           # knife-edge certificate blocks inside STLSQ
        rng = np.random.default_rng(seed)
        a = design(400, 6, None, rng, s=np.r_[np.logspace(0, -3, 5), 1e-4 * (1 + rng.choice([-1, 1]) * 10.0 ** -rng.integers(2, 9))])
        th = np.column_stack([a, rng.standard_normal((400, 2)) * 0.3])
        xi = np.r_[rng.standard_normal(6), 0.01, 0.0][:, None]
        y = th @ xi + 1e-4 * rng.standard_normal((400, 1))
        C.append(("E7_knife_edge", seed, th, y, O.STLSQ(threshold=0.05, unbias=False)))
        C.append(("E7_knife_edge", seed, th, y, O.STLSQ(threshold=0.05)))
    return C


def analyse_e2e(name, seed, th, y, opt, exact_limit=3e6):
    r1, r2, s1, s2 = fit_pair(th, y, opt)
    same = bool(np.array_equal(r1.support, r2.support))
    rec = {"case": name, "seed": seed, "opt": opt.params(), "N": th.shape[0], "P": th.shape[1],
           "support_equal": same,
           "methods": sorted(set(r1.status.solve_method)),
           "n_blocks": len(s1.blocks),
           "n_chol_blocks": sum(b[3] == "gram-cholesky" for b in s1.blocks),
           "rank_deficient_consistent": bool(r1.status.rank_deficient ==
                                             any(r < c for r, c in zip(r1.status.rank, r1.status.n_columns))),
           "coef_rel_diff": float(np.max(np.abs(r1.coef - r2.coef)) / max(np.max(np.abs(r2.coef)), 1e-300))}
    if not same:
        # first diverging solve: compare raw coefficients of the first call whose support differs next
        expl, det = True, []
        for (sa, ra, _), (sb_, rb, _) in zip(s1.calls, s2.calls):
            if not np.array_equal(sa, sb_):
                break
            thr = opt.threshold
            na, nb = sa & (np.abs(ra) >= thr), sb_ & (np.abs(rb) >= thr)
            if not np.array_equal(na, nb):
                diff = np.argwhere(na != nb)
                dmax = float(np.max(np.abs(ra - rb)))
                for i, j in diff:
                    gap = abs(abs(rb[i, j]) - thr)
                    det.append({"term": int(i), "target": int(j), "raw_ref": float(rb[i, j]),
                                "raw_gram": float(ra[i, j]), "gap": gap, "max_raw_diff": dmax})
                    expl &= gap <= 10 * dmax
                break
        rec["explained"] = bool(expl and det)
        rec["divergence"] = det
    # exact checks of every distinct Cholesky block (and computed-gate stats of all blocks)
    xs = th / np.linalg.norm(th, axis=0) if opt.normalize_columns else th
    yy = np.asarray(y, float).reshape(th.shape[0], -1)
    gram = O._gram(xs, yy)
    seen, viol, nU, nchk = set(), [], 0, 0
    for cols, idx, alpha, meth in s1.blocks:
        key = (cols.tobytes(), idx[0], alpha)
        if key in seen:
            continue
        seen.add(key)
        if xs.shape[0] >= cols.sum():
            e_rad, lam = unc_radius(gram[0][np.ix_(cols, cols)], xs.shape[0])
            u = in_uncertain(lam, e_rad, alpha)
            nU += bool(u and meth == "gram-cholesky")
        if meth == "gram-cholesky" and xs.shape[0] * cols.sum() ** 2 <= exact_limit:
            nchk += 1
            br = eval_block(xs, yy[:, idx[0]], alpha, cols, (gram[0], gram[1][:, idx[0]:idx[0] + 1]))
            v, _ = judge(br)
            v = [c for c in v if c not in ("C2", "C3", "C4")]   # SVD-path diagnostics judged elsewhere
            if v:
                viol.append({"cols": np.flatnonzero(cols).tolist(), "alpha": alpha, "violations": v,
                             "kappa_theta_exact": br["kappa_theta_exact"], "e_chol": br["e_chol"]})
    rec["chol_blocks_in_U"] = nU
    rec["n_distinct_chol_blocks_exact_checked"] = nchk
    rec["exact_block_violations"] = viol
    return rec


# =========================================================================== main
def git_commit():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def main():
    t0 = time.time()
    S = specs()
    print(f"{len(S)} block cases", file=sys.stderr)
    with Pool(min(48, os.cpu_count() or 1)) as pool:
        recs = []
        for i, r in enumerate(pool.imap_unordered(run_spec, S, chunksize=4)):
            recs.append(r)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1}/{len(S)} ({time.time() - t0:.0f}s)", file=sys.stderr)
    recs.sort(key=lambda r: (r["family"], r["kind"], json.dumps(r["params"], sort_keys=True)))
    print(f"blocks done in {time.time() - t0:.0f}s; end-to-end ...", file=sys.stderr)
    e2e = [analyse_e2e(*c) for c in e2e_cases()]
    fam = {}
    for r in recs:
        f = fam.setdefault(r["family"], {"n": 0, "errors": 0, "chol": 0, "svd": 0, "in_U_chol": 0,
                                         "in_U_svd": 0, "violations": {}, "excused": {},
                                         "old_gate_chol": 0, "max_e_chol": 0.0,
                                         "max_e_chol_over_eps_kappaR": 0.0, "max_e_chol_over_e_svd": 0.0,
                                         "max_lam_err_over_E": 0.0})
        f["n"] += 1
        if "error" in r:
            f["errors"] += 1
            continue
        ch = r["path"] == "gram-cholesky"
        f["chol" if ch else "svd"] += 1
        f["in_U_chol" if ch else "in_U_svd"] += r["in_U"]
        f["old_gate_chol"] += r["old_gate_pre_M3M1"]
        for c in r["violations"]:
            f["violations"][c] = f["violations"].get(c, 0) + 1
        for c in r["excused"]:
            f["excused"][c] = f["excused"].get(c, 0) + 1
        if r.get("lam_err_over_E") is not None:
            f["max_lam_err_over_E"] = max(f["max_lam_err_over_E"], r["lam_err_over_E"])
        if ch and r.get("e_chol") is not None:
            f["max_e_chol"] = max(f["max_e_chol"], r["e_chol"])
            f["max_e_chol_over_eps_kappaR"] = max(f["max_e_chol_over_eps_kappaR"],
                                                  r["e_chol"] / (EPS * r["kappa_reg_exact"]))
            if r["e_svd"]:
                f["max_e_chol_over_e_svd"] = max(f["max_e_chol_over_e_svd"], r["e_chol"] / r["e_svd"])
    f1 = [r for r in recs if r["family"] == "F1" and r["params"]["alpha"] == 0.05]
    summary = {
        "families": fam,
        "p01b_reproduction": {
            "n": len(f1), "chol_now": sum(r["path"] == "gram-cholesky" for r in f1),
            "chol_pre_fix_gate": sum(r["old_gate_pre_M3M1"] for r in f1),
            "exact_rank_hist": {str(k): sum(r["rank_exact"] == k for r in f1) for k in (4, 5)},
            "min_kappa_theta_exact": min(r["kappa_theta_exact"] for r in f1),
            "svd_rank_reported_hist": {str(k): sum(r["rank_rep"] == k for r in f1) for k in (4, 5)}},
        "e2e": {"n": len(e2e), "support_unequal": sum(not e["support_equal"] for e in e2e),
                "unexplained": sum((not e["support_equal"]) and not e.get("explained") for e in e2e),
                "chol_blocks_in_U": sum(e["chol_blocks_in_U"] for e in e2e),
                "exact_block_violations": sum(len(e["exact_block_violations"]) for e in e2e),
                "chol_blocks_total": sum(e["n_chol_blocks"] for e in e2e),
                "distinct_chol_blocks_exact_checked": sum(e["n_distinct_chol_blocks_exact_checked"] for e in e2e),
                "rank_deficient_inconsistent": sum(not e["rank_deficient_consistent"] for e in e2e),
                "max_coef_rel_diff_support_equal": max([e["coef_rel_diff"] for e in e2e if e["support_equal"]] or [0])},
    }
    allv = {}
    for f in fam.values():
        for c, n in f["violations"].items():
            allv[c] = allv.get(c, 0) + n
    summary["violations_total"] = allv
    summary["errors_total"] = sum(f["errors"] for f in fam.values())
    out = {"experiment": "m4-d0011", "criterion": "research/m4/D0011_CRITERION.md",
           "commit": git_commit(), "quick": QUICK, "numpy": np.__version__,
           "python": platform.python_version(), "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
           "RANK_CERT": RANK_CERT, "GRAM_COND_MAX": GRAM_COND_MAX, "seconds": time.time() - t0,
           "summary": summary, "blocks": recs, "e2e": e2e}
    path = ROOT / "results" / "reports" / ("m4_d0011_verify_quick.json" if QUICK else "m4_d0011_verify.json")
    path.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
