"""Sparse regression: fit(Θ, Y) -> Result(coef P×D, support, status)  (CONTRACTS C2, C4, C5).

Every least-squares and ridge solve goes through `lstsq_svd`, the SVD of the actual design
(sub)matrix with an explicit rank cutoff. Normal equations are never formed, so the condition
number is not squared (plan §6.4 class 2; M2 finding on float32; H-0003). The status of each fit
reports the numerical rank and condition number of the final design submatrices.

Algorithms follow PySINDy 2.1.0 so results agree with the reference to round-off on
well-conditioned problems:
  STLSQ  Brunton et al. 2016 with ridge (alpha), `>=` keeps a term, stop when the support is
         unchanged, optional unbiasing least-squares refit on the support.
  SR3    Zheng et al. 2019 / Champion et al. 2020 relax-and-split, prox on w, stop when
         ||w_k - w_{k-1}||_F / nu < tol.
  Lasso  scikit-learn objective (1/(2N))||y - Θw||² + alpha||w||₁ by cyclic coordinate descent
         with the scikit-learn duality-gap stopping rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


class ConvergenceWarning(UserWarning):
    """A solver stopped before its convergence criterion was met (status.state != "converged").
    Raised by SINDy.fit; the details are in the fitted model's status (CONTRACTS C5)."""


def warn_if_not_converged(name, status, stacklevel=3):
    if status.state != "converged":
        import warnings
        warnings.warn(f"{name} did not converge after {status.iterations} iterations "
                      f"({status.message}); see model.status", ConvergenceWarning,
                      stacklevel=stacklevel)


@dataclass(frozen=True)
class SolverStatus:
    state: str                      # "converged" | "max_iter" | "failed"
    iterations: int
    message: str = ""
    rank: tuple = ()                # numerical rank of the final design submatrix, per target
    n_columns: tuple = ()           # columns in that submatrix, per target
    cond: tuple = ()                # cond(Θ_S) of the final design submatrix (not of G_S + αI);
                                    # inf if singular
    near_threshold: tuple = ()      # (term index, target, value) within 10% of the threshold
    column_scale: tuple | None = None   # column norms when normalize_columns=True
    objective: tuple = ()           # per-iteration objective (SR3, Lasso duality gap)
    solve_method: tuple = ()        # final LS solve per target: "gram-cholesky" | "svd" (STLSQ)

    @property
    def ok(self) -> bool:
        return self.state == "converged"

    @property
    def rank_deficient(self) -> bool:
        return any(r < n for r, n in zip(self.rank, self.n_columns))

    def as_dict(self) -> dict:
        return {"state": self.state, "iterations": self.iterations, "message": self.message,
                "rank": list(self.rank), "n_columns": list(self.n_columns),
                "cond": [float(c) for c in self.cond],
                "near_threshold": [list(v) for v in self.near_threshold],
                "column_scale": None if self.column_scale is None else list(self.column_scale),
                "objective": [float(v) for v in self.objective],
                "solve_method": list(self.solve_method),
                "rank_deficient": self.rank_deficient}


@dataclass(frozen=True)
class Result:
    coef: np.ndarray        # (P, D)
    support: np.ndarray     # (P, D) bool, explicit (not inferred from coef != 0 tolerance)
    status: SolverStatus


def lstsq_svd(a: np.ndarray, b: np.ndarray, alpha: float = 0.0, rcond: float | None = None):
    """Minimum-norm least squares (alpha=0) or ridge min ||a x - b||² + alpha ||x||² via SVD.

    Returns (x, rank, cond). Singular values below rcond * s_max count as zero for the rank and
    for the alpha=0 solve; with alpha > 0 the exact ridge solution s/(s²+alpha) is used."""
    n, k = a.shape
    if k == 0:
        return np.zeros((0,) + b.shape[1:]), 0, float("nan")
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    if rcond is None:
        rcond = np.finfo(np.float64).eps * max(n, k)
    tol = rcond * (s[0] if s.size else 0.0)
    rank = int(np.sum(s > tol))
    cond = float(s[0] / s[-1]) if s.size and s[-1] > 0 and s.size == k else float("inf")
    ub = u.T @ b
    if alpha > 0:
        f = s / (s * s + alpha)
    else:
        f = np.where(s > tol, 1.0 / np.where(s > tol, s, 1.0), 0.0)
    x = vt.T @ (f[:, None] * ub if ub.ndim == 2 else f * ub)
    return x, rank, cond


def _check_inputs(theta, y, sample_weight=None):
    """Validated float64 (Θ, Y). With per-sample weights w ≥ 0 the rows are scaled by sqrt(w)
    (OPT-07), so every objective's squared residual becomes Σ w_i r_i² (duplicating a sample
    equals weight 2). Returns (Θ, Y, n_eff) with n_eff = Σ w (the N in Lasso's 1/(2N))."""
    theta = np.asarray(theta, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    if theta.ndim != 2 or y.ndim != 2 or theta.shape[0] != y.shape[0]:
        raise ValueError(f"expected Θ (N, P) and Y (N, D); got {theta.shape} and {y.shape}")
    if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(y))):
        raise ValueError("Θ and Y must be finite")
    if sample_weight is None:
        return theta, y, float(theta.shape[0])
    w = np.asarray(sample_weight, dtype=np.float64)
    if w.shape != (theta.shape[0],):
        raise ValueError(f"sample_weight must have shape ({theta.shape[0]},), got {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("sample_weight must be finite, non-negative and not all zero")
    r = np.sqrt(w)[:, None]
    return theta * r, y * r, float(np.sum(w))


def _normalize(theta, on: bool):
    if not on:
        return theta, None
    norms = np.linalg.norm(theta, axis=0)
    zero = np.flatnonzero(norms == 0)
    if zero.size:
        # PySINDy divides by zero here and fails later with LinAlgError (upstream OP-B-18).
        raise ValueError(f"normalize_columns: library column(s) {zero.tolist()} are identically "
                         "zero on the training data; remove them or disable normalization")
    return theta / norms, norms


# A Gram block G_S = Θ_SᵀΘ_S is solved by Cholesky only when its eigenvalues certify
#   (1) full rank: λmin >= RANK_CERT·λmax, i.e. cond(Θ_S) <= 1e4.  The computed eigenvalues
#       carry absolute error ~(γ_N + k·eps)·λmax <= ~1e-10·λmax for N <= 1e6 (forming G plus
#       eigvalsh), so λmin and cond(Θ_S) = sqrt(λmax/λmin) are known to <= ~1e-2 relative and a
#       rank-deficient block can never pass (review M3-M-1); and
#   (2) accuracy: cond(G_S + αI) <= GRAM_COND_MAX, so the ridge/LS solution error is
#       ~ c·eps·cond(G_S + αI), c of order N (formation) in the worst case, typically O(1).
# Every other block, and every underdetermined one, uses the SVD of Θ_S (explicit rcond).
# M4 (D-0013 condition 4, evidence results/reports/m4_d0011_verify.md): both tests are decided
# on the eigenvalues widened by an error radius E = γ_N·tr(G_S) + 8(k+2)·eps·λmax (forming G
# plus eigvalsh); a block whose decision is not certain under ±E goes to the SVD.  Diagnostics
# (rank, cond) are those of the unregularized block, never of G_S + αI.
RANK_CERT = 1e-8
GRAM_COND_MAX = 1e6
_EPS = float(np.finfo(np.float64).eps)


def _gram_radius(g, n, lam):
    """Error radius of the computed eigenvalues of G_S = Θ_SᵀΘ_S (N rows)."""
    k = g.shape[0]
    return n * _EPS / (1 - n * _EPS) * float(np.trace(g)) + 8 * (k + 2) * _EPS * float(abs(lam[-1]))


def _gram(theta, y):
    return theta.T @ theta, theta.T @ y


def _solve_block(theta, y, gram, cols, idx, alpha):
    """(x, rank, cond, method) for the targets idx on columns cols."""
    n, k = theta.shape[0], int(cols.sum())
    if gram is not None and n >= k and n * _EPS < 0.5:
        g = gram[0][np.ix_(cols, cols)]
        lam = np.linalg.eigvalsh(g)
        e = _gram_radius(g, n, lam)
        lo, hi = lam[0] - e, lam[-1] + e
        if lo > 0 and lo >= RANK_CERT * hi and (hi + alpha) <= GRAM_COND_MAX * (lo + alpha):
            from scipy.linalg import cho_factor, cho_solve
            c = cho_factor(g + alpha * np.eye(g.shape[0]), lower=True, check_finite=False)
            x = cho_solve(c, gram[1][np.ix_(cols, idx)], check_finite=False)
            # One step of corrected semi-normal equations (Björck): the residual is formed
            # from Θ_S, not from G_S, which recovers ~SVD accuracy for cond(Θ_S)²·eps << 1
            # (finding CI-5: the plain Gram solve lost ~3 digits and broke a chaotic rollout).
            ts = theta[:, cols]
            x = x + cho_solve(c, ts.T @ (y[:, idx] - ts @ x) - alpha * x, check_finite=False)
            return x, k, float(np.sqrt(lam[-1] / lam[0])), "gram-cholesky"
    x, r, c = lstsq_svd(theta[:, cols], y[:, idx], alpha)
    return x, r, c, "svd"


def _solve_grouped(theta, y, support, alpha, gram=None):
    """Ridge/LS per target on its support; targets with identical supports share one solve.
    With gram=(ΘᵀΘ, ΘᵀY) the well-conditioned blocks use it (see GRAM_COND_MAX)."""
    p, d = support.shape
    coef = np.zeros((p, d))
    rank, ncol, cond, meth = [0] * d, [0] * d, [float("nan")] * d, [""] * d
    groups: dict[bytes, list[int]] = {}
    for i in range(d):
        if support[:, i].any():
            groups.setdefault(support[:, i].tobytes(), []).append(i)
    for idx in groups.values():
        cols = support[:, idx[0]]
        x, r, c, m = _solve_block(theta, y, gram, cols, idx, alpha)
        coef[np.ix_(cols, idx)] = x
        for i in idx:
            rank[i], ncol[i], cond[i], meth[i] = r, int(cols.sum()), c, m
    return coef, rank, ncol, cond, meth


def _unbias(theta, y, support, gram=None):
    return _solve_grouped(theta, y, support, 0.0, gram)


# M5a (class 1 implementation change, research/m5/M5A_PROTOCOL.md): for equal-shape problems
# the D-0016 gate (eigvalsh, radius, margins) of all members that share a block pattern is
# computed as one stack. The rest stays per member with the scalar path's own LAPACK (SciPy's
# potrf/potrs; NumPy's cholesky links a different OpenBLAS and differs in the last bits) and
# arrays (BLAS rounding depends on their memory layout, and theta[:, cols] is F-ordered), so
# results are bitwise those of _solve_grouped (research/attempts/m5a-a001-fully-stacked.py).
_BATCHED = False        # private switch; False = the scalar M4 path (correctness baseline)
_TRACE = None           # test hook: a list receiving every STLSQ solve (phase, member, ...)


def _batchable(thetas, ys=None) -> bool:
    return (_BATCHED and len(thetas) > 1 and len({np.shape(t) for t in thetas}) == 1
            and (ys is None or len({np.shape(v) for v in ys}) == 1))


def _solve_stacked(xs, ys, grams, gstack, members, supports, alpha):
    """[_solve_grouped(xs[k], ys[k], s, alpha, grams[k]) for k, s in zip(members, supports)]
    for equal-shape problems; gstack is the (B, P, P) stack of the grams[k][0]."""
    from scipy.linalg.lapack import dpotrf, dpotrs
    n, p = xs[0].shape
    d = ys[0].shape[1]
    out = [(np.zeros((p, d)), [0] * d, [0] * d, [float("nan")] * d, [""] * d) for _ in members]
    blocks: dict[tuple, list[int]] = {}         # (columns, targets) -> positions in members
    for j, sup in enumerate(supports):
        groups: dict[bytes, list[int]] = {}
        for i in range(d):
            if sup[:, i].any():
                groups.setdefault(sup[:, i].tobytes(), []).append(i)
        for key, idx in groups.items():
            blocks.setdefault((key, tuple(idx)), []).append(j)
    for (key, idx), js in blocks.items():
        cols, idx = np.frombuffer(key, dtype=bool), list(idx)
        c_ix, k = np.flatnonzero(cols), int(cols.sum())
        chol, ai = np.zeros(len(js), dtype=bool), alpha * np.eye(k)
        if n >= k and n * _EPS < 0.5:            # the gate of _solve_block, per member
            g = gstack[np.ix_([members[j] for j in js], c_ix, c_ix)]
            lam = np.linalg.eigvalsh(g)
            e = (n * _EPS / (1 - n * _EPS) * np.trace(g, axis1=1, axis2=2)
                 + 8 * (k + 2) * _EPS * np.abs(lam[:, -1]))
            lo, hi = lam[:, 0] - e, lam[:, -1] + e
            chol = (lo > 0) & (lo >= RANK_CERT * hi) & ((hi + alpha) <= GRAM_COND_MAX * (lo + alpha))
        for t, j in enumerate(js):
            m = members[j]
            a = xs[m][:, cols]
            if chol[t]:                          # cho_solve + refinement, as _solve_block
                fac, info = dpotrf(g[t] + ai, lower=1, clean=0)
                if info:                         # as cho_factor (scipy.linalg._cholesky)
                    raise np.linalg.LinAlgError(f"{info}-th leading minor of the array is not "
                                                "positive definite")
                x = dpotrs(fac, grams[m][1][c_ix[:, None], idx], lower=1)[0]
                x = x + dpotrs(fac, a.T @ (ys[m][:, idx] - a @ x) - alpha * x, lower=1)[0]
                r, c, meth = k, float(np.sqrt(lam[t, -1] / lam[t, 0])), "gram-cholesky"
            else:
                (x, r, c), meth = lstsq_svd(a, ys[m][:, idx], alpha), "svd"
            coef, rk, nc, cd, me = out[j]
            coef[c_ix[:, None], idx] = x
            for i in idx:
                rk[i], nc[i], cd[i], me[i] = r, k, c, meth
    return out


def _initial(theta, y, initial_guess, norms=None):
    """Initial coefficients in the units of `theta` (normalized if norms is given). A user
    initial_guess is always in physical units (PySINDy reads it in normalized units, BUG-0023)."""
    if initial_guess is None:
        return lstsq_svd(theta, y)[0]
    g = np.asarray(initial_guess, dtype=np.float64)
    if g.shape != (theta.shape[1], y.shape[1]):
        raise ValueError(f"initial_guess must have shape (P, D) = {(theta.shape[1], y.shape[1])}"
                         f", got {g.shape}")
    return g if norms is None else g * norms[:, None]


class _Config:
    replace = replace

    def params(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        if d.get("initial_guess") is not None:
            d["initial_guess"] = np.asarray(d["initial_guess"]).tolist()
        return {"type": type(self).__name__.lower(), **d}


def _check_common(max_iter):
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError(f"max_iter must be a positive integer, got {max_iter!r}")


# --------------------------------------------------------------------------- STLSQ
THRESHOLD_UNITS = ("normalized", "physical")


@dataclass(frozen=True)
class STLSQ(_Config):
    """Sequentially thresholded least squares (OPT-08).

    threshold_units (Q-08, D-0014) only matters with normalize_columns=True:
      "normalized" (default, PySINDy semantics): the threshold acts on the coefficients of the
                   unit-norm columns;
      "physical":  it acts on the coefficients in the units of the original columns, so the
                   selected terms do not depend on the column scaling (ridge alpha still acts on
                   the normalized coefficients).
    The default stays "normalized" until the Q-08 study (experiments/m4-q08-*) concludes."""
    threshold: float = 0.1
    alpha: float = 0.05
    max_iter: int = 20
    normalize_columns: bool = False
    unbias: bool = True
    initial_guess: np.ndarray | None = field(default=None, compare=False)
    threshold_units: str = "normalized"

    def __post_init__(self):
        _check_common(self.max_iter)
        if not self.threshold >= 0:
            raise ValueError("threshold must be non-negative")
        if not self.alpha >= 0:
            raise ValueError("alpha must be non-negative")
        if self.threshold_units not in THRESHOLD_UNITS:
            raise ValueError(f"threshold_units must be one of {THRESHOLD_UNITS}, "
                             f"got {self.threshold_units!r}")

    def fit(self, theta, y, sample_weight=None) -> Result:
        theta, y, _ = _check_inputs(theta, y, sample_weight)
        return _stlsq(self, [theta], [y], group=False)[0][0]

    def _fit_batch(self, thetas, ys, sample_weights=None):
        """[self.fit(Θ_b, Y_b, w_b) for each b] in lockstep (mode="independent"); equal-shape
        problems use the stacked solves when optimizers._BATCHED is on (M5a)."""
        sw = [None] * len(thetas) if sample_weights is None else list(sample_weights)
        pairs = []
        for t, v, w in zip(thetas, ys, sw):     # the loop's error order: member b, then b + 1
            pairs.append(_check_inputs(t, v, w)[:2])
            _normalize(pairs[-1][0], self.normalize_columns)
        return _stlsq(self, [t for t, _ in pairs], [v for _, v in pairs], group=False)[0]

    def fit_group(self, thetas, ys, sample_weights=None):
        """Shared-support STLSQ over B problems (plan §6.2 `shared_support`, PR-02).

        One support per (term, target), common to all problems, selected by a group threshold:
        a term is kept while the root-mean-square over problems of its ridge coefficient, in
        threshold units, is >= threshold. Coefficients are then refitted per problem on the common
        support (unbias=True) or kept from the last ridge solve. With B identical problems this
        is exactly STLSQ on one of them. Returns (list of B Results, group info dict).

        Cross-problem scaling (review M4 m-7): every problem has equal weight in the RMS,
        whatever its number of rows. Units are each problem's own: physical coefficients without
        normalization or with threshold_units="physical"; with normalize_columns and
        threshold_units="normalized", coefficient × that problem's column norm, and the norm
        grows like sqrt(rows), so longer trajectories dominate the group magnitude. Use physical
        units when trajectories differ in length or amplitude."""
        if not len(thetas) or len(thetas) != len(ys):
            raise ValueError("fit_group needs equally many (≥ 1) design matrices and targets")
        sw = [None] * len(thetas) if sample_weights is None else list(sample_weights)
        pairs = [_check_inputs(t, v, w)[:2] for t, v, w in zip(thetas, ys, sw)]
        if len({(t.shape[1], v.shape[1]) for t, v in pairs}) != 1:
            raise ValueError("all problems must have the same terms and targets")
        return _stlsq(self, [t for t, _ in pairs], [v for _, v in pairs], group=True)


def _stlsq(cfg: STLSQ, thetas, ys, group: bool):
    """STLSQ iterations for B problems in lockstep. group=False: B independent problems (B = 1
    for STLSQ.fit, arithmetic identical to a single fit). group=True: one shared support."""
    b = len(thetas)
    p, d = thetas[0].shape[1], ys[0].shape[1]
    stacked = _batchable(thetas, ys)
    xs, norms, units = [], [], []
    for th in thetas:
        x, nm = _normalize(th, cfg.normalize_columns)
        xs.append(x)
        norms.append(nm)
        # coefficients in threshold units = coefficients in solve units / unit
        units.append(nm[:, None] if (nm is not None and cfg.threshold_units == "physical")
                     else np.ones((1, 1)))
    grams = [_gram(x, y) for x, y in zip(xs, ys)]   # every iteration solves a block of it
    gstack = np.stack([g for g, _ in grams]) if stacked else None

    def solve(phase, members, alpha):
        sups = [supports[k] for k in members]
        out = (_solve_stacked(xs, ys, grams, gstack, members, sups, alpha) if stacked else
               [_solve_grouped(xs[k], ys[k], s, alpha, grams[k]) for k, s in zip(members, sups)])
        if _TRACE is not None:
            _TRACE.extend((phase, k, s.copy(), o[0].copy(), *map(tuple, o[1:]))
                          for k, s, o in zip(members, sups, out))
        return out

    supports = [np.ones((p, d), dtype=bool) for _ in range(b)]
    # The initial guess only seeds the first support comparison (as upstream, OP-B-6).
    if cfg.initial_guess is None:
        prevs = [o[0] != 0 for o in solve("init", list(range(b)), 0.0)]
    else:
        prevs = [_initial(xs[k], ys[k], cfg.initial_guess, norms[k]) != 0 for k in range(b)]
    if group:
        prevs = [np.logical_or.reduce(prevs)] * b
    coefs = [np.zeros((p, d)) for _ in range(b)]
    raws = [np.zeros((p, d)) for _ in range(b)]
    diag = [([0] * d, [0] * d, [float("nan")] * d, [""] * d) for _ in range(b)]
    state = ["max_iter"] * b
    msg = [f"support still changing after max_iter={cfg.max_iter}"] * b
    iters = [0] * b
    active = list(range(b))
    for it in range(1, cfg.max_iter + 1):
        if not active:
            break
        done = []
        for k in active:
            if not supports[k].any():
                coefs[k] = np.zeros((p, d))
                state[k], msg[k] = "converged", f"threshold {cfg.threshold} eliminated every term"
                iters[k] = it - 1
                done.append(k)
        active = [k for k in active if k not in done]
        if not active:
            break
        for k, o in zip(active, solve(it, active, cfg.alpha)):
            raws[k], *diag[k] = o
            iters[k] = it
        if group:
            mag = np.sqrt(np.mean([(raws[k] / units[k]) ** 2 for k in active], axis=0))
            new = supports[active[0]] & (mag >= cfg.threshold)
            news = {k: new for k in active}
        else:
            news = {k: supports[k] & (np.abs(raws[k] / units[k]) >= cfg.threshold)
                    for k in active}
        done = []
        for k in active:
            coefs[k] = np.where(news[k], raws[k], 0.0)
            if np.array_equal(news[k], supports[k]) or np.array_equal(news[k], prevs[k]):
                supports[k] = news[k]
                state[k], msg[k] = "converged", "support unchanged"
                done.append(k)
            else:
                prevs[k], supports[k] = supports[k], news[k]
        active = [k for k in active if k not in done]
    ub = [k for k in range(b) if cfg.unbias and supports[k].any()]
    ub = dict(zip(ub, solve("unbias", ub, 0.0)))
    results = []
    for k in range(b):
        rank, ncol, cond, meth = diag[k]
        near = ()
        if cfg.threshold > 0 and supports[k].size:
            r = np.abs(raws[k] / units[k]) / cfg.threshold
            hit = np.argwhere((r > 0.9) & (r < 1.1))
            near = tuple((int(a), int(c), float(raws[k][a, c])) for a, c in hit)
        coef = coefs[k]
        if k in ub:
            coef, rank, ncol, cond, meth = ub[k]
        if norms[k] is not None:
            coef = coef / norms[k][:, None]
        status = SolverStatus(state[k], iters[k], msg[k], tuple(rank), tuple(ncol), tuple(cond),
                              near, None if norms[k] is None else tuple(map(float, norms[k])),
                              solve_method=tuple(meth))
        results.append(Result(coef, supports[k], status))
    info = None
    if group:
        # Group membership vs individual magnitude: for each selected (term, target), the
        # fraction of problems whose own final coefficient is below the threshold (in threshold
        # units). Nonzero fractions flag heterogeneous or violated shared-support assumptions.
        sup = supports[0]
        mags = np.array([np.abs(r.coef * (norms[k][:, None] if norms[k] is not None else 1.0)
                                / units[k]) for k, r in enumerate(results)])
        frac = np.mean(mags < cfg.threshold, axis=0)
        info = {"support": sup.copy(),
                "weak_members": tuple((int(a), int(c), float(frac[a, c]))
                                      for a, c in np.argwhere(sup & (frac > 0)))}
    return results, info


# --------------------------------------------------------------------------- prox / penalties
def prox(name: str, x: np.ndarray, weight: float) -> np.ndarray:
    """Proximal operator of weight·R at x (UTL-09): l0 hard threshold at sqrt(2·weight),
    l1 soft threshold, l2 shrinkage x/(1+2·weight)."""
    n = name.lower()
    if n == "l0":
        return x * (np.abs(x) > np.sqrt(2.0 * weight))
    if n == "l1":
        return np.sign(x) * np.maximum(np.abs(x) - weight, 0.0)
    if n == "l2":
        return x / (1.0 + 2.0 * weight)
    raise ValueError(f"unknown regularizer {name!r} (l0, l1, l2)")


def penalty(name: str, x: np.ndarray, weight: float) -> float:
    n = name.lower()
    if n == "l0":                                    # weight: scalar or elementwise array
        return float(np.sum(weight * (x != 0)))
    if n == "l1":
        return float(np.sum(weight * np.abs(x)))
    if n == "l2":
        return float(np.sum(weight * x * x))
    raise ValueError(f"unknown regularizer {name!r} (l0, l1, l2)")


# --------------------------------------------------------------------------- SR3
@dataclass(frozen=True)
class SR3(_Config):
    """Sparse relaxed regularized regression (OPT-12):
    min_{ξ,w} ½||Y - Θξ||² + lam·R(w) + 1/(2nu)||ξ - w||².  Returns w (the sparse iterate)."""
    lam: float = 0.005
    regularizer: str = "l0"
    nu: float = 1.0
    tol: float = 1e-5
    max_iter: int = 30
    normalize_columns: bool = False
    unbias: bool = False
    initial_guess: np.ndarray | None = field(default=None, compare=False)

    def __post_init__(self):
        _check_common(self.max_iter)
        if self.regularizer.lower() not in ("l0", "l1", "l2"):
            if self.regularizer.lower().startswith("weighted"):
                raise NotImplementedError("weighted SR3 regularizers are not supported "
                                          "(FEATURE_MATRIX OPT-13, planned for M5).")
            raise ValueError(f"unknown regularizer {self.regularizer!r} (l0, l1, l2)")
        if not self.nu > 0:
            raise ValueError("nu must be positive")
        if not self.tol > 0:
            raise ValueError("tol must be positive")
        if not self.lam >= 0:
            raise ValueError("lam must be non-negative")

    @staticmethod
    def l0_weight(threshold: float, nu: float = 1.0) -> float:
        """lam giving an L0 hard threshold equal to `threshold` (OPT-15): threshold²/(2nu)."""
        return threshold ** 2 / (2.0 * nu)

    def fit(self, theta, y, sample_weight=None) -> Result:
        theta, y, _ = _check_inputs(theta, y, sample_weight)
        xs, norms = _normalize(theta, self.normalize_columns)
        n, p = xs.shape
        w = _initial(xs, y, self.initial_guess, norms)
        u, s, vt = np.linalg.svd(xs, full_matrices=False)
        inv = 1.0 / (s * s + 1.0 / self.nu)
        v = vt.T
        xty = xs.T @ y

        def solve(b):  # (Θᵀ Θ + I/nu)^{-1} b, exactly, from the SVD of Θ
            out = v @ (inv[:, None] * (vt @ b))
            if v.shape[1] < p:          # underdetermined: add the null-space component
                out += self.nu * (b - v @ (vt @ b))
            return out

        obj, state, it = [], "max_iter", 0
        msg = f"not converged after max_iter={self.max_iter}"
        xi = w.copy()
        for it in range(1, self.max_iter + 1):
            xi = solve(xty + w / self.nu)
            w_new = prox(self.regularizer, xi, self.lam * self.nu)
            r = y - xs @ xi
            obj.append(0.5 * float(np.sum(r * r)) + penalty(self.regularizer, w_new, self.lam)
                       + 0.5 / self.nu * float(np.sum((xi - w_new) ** 2)))
            err = np.sqrt(np.sum((w_new - w) ** 2)) / self.nu
            w = w_new
            if err < self.tol:
                state, msg = "converged", f"||Δw||/nu = {err:.3g} < tol"
                break
        support = w != 0
        tol_s = np.finfo(np.float64).eps * max(n, p) * (s[0] if s.size else 0)
        full_rank = int(np.sum(s > tol_s))
        cond = float(s[0] / s[-1]) if s.size == p and s[-1] > 0 else float("inf")
        rank, ncol, conds = (full_rank,) * y.shape[1], (p,) * y.shape[1], (cond,) * y.shape[1]
        coef = w
        if self.unbias and support.any():
            coef, rank, ncol, conds, _ = _unbias(xs, y, support)
            rank, ncol, conds = tuple(rank), tuple(ncol), tuple(conds)
        if norms is not None:
            coef = coef / norms[:, None]
        status = SolverStatus(state, it, msg, rank, ncol, conds, (),
                              None if norms is None else tuple(map(float, norms)), tuple(obj))
        return Result(coef, support, status)


# --------------------------------------------------------------------------- Lasso
@dataclass(frozen=True)
class Lasso(_Config):
    """L1-penalized least squares with the scikit-learn scaling (OPT-28):
    min_w (1/(2N))||y - Θw||² + alpha||w||₁, one problem per target. No intercept."""
    alpha: float = 1.0
    max_iter: int = 1000
    tol: float = 1e-4
    normalize_columns: bool = False
    unbias: bool = False
    initial_guess: np.ndarray | None = field(default=None, compare=False)

    def __post_init__(self):
        _check_common(self.max_iter)
        if not self.alpha >= 0:
            raise ValueError("alpha must be non-negative")

    def fit(self, theta, y, sample_weight=None) -> Result:
        """With sample_weight, N in 1/(2N) is Σw (scikit-learn rescales weights to sum to N),
        so duplicating a sample equals giving it weight 2."""
        theta, y, n_eff = _check_inputs(theta, y, sample_weight)
        xs, norms = _normalize(theta, self.normalize_columns)
        n, p = xs.shape
        coef = np.zeros((p, y.shape[1])) if self.initial_guess is None else \
            _initial(xs, y, self.initial_guess, norms).copy()
        iters, states, gaps = [], [], []
        for i in range(y.shape[1]):
            w, k, conv, gap = _lasso_cd(xs, y[:, i], self.alpha * n_eff, coef[:, i], self.max_iter,
                                        self.tol)
            coef[:, i] = w
            iters.append(k)
            states.append(conv)
            gaps.append(gap)
        support = coef != 0
        state = "converged" if all(states) else "max_iter"
        msg = "duality gap below tol" if all(states) else \
            f"duality gap above tol after max_iter for target(s) {[i for i, c in enumerate(states) if not c]}"
        rank, ncol, cond = _support_conditioning(xs, support)
        if self.unbias and support.any():
            coef, rank, ncol, cond, _ = _unbias(xs, y, support)
        if norms is not None:
            coef = coef / norms[:, None]
        status = SolverStatus(state, max(iters), msg, tuple(rank), tuple(ncol), tuple(cond), (),
                              None if norms is None else tuple(map(float, norms)), tuple(gaps))
        return Result(coef, support, status)


def _support_conditioning(x, support):
    rank, ncol, cond = [], [], []
    for i in range(support.shape[1]):
        cols = support[:, i]
        if not cols.any():
            rank.append(0); ncol.append(0); cond.append(float("nan"))
            continue
        _, r, c = lstsq_svd(x[:, cols], np.zeros(x.shape[0]))
        rank.append(r); ncol.append(int(cols.sum())); cond.append(c)
    return rank, ncol, cond


def _lasso_cd(x, y, l1, w, max_iter, tol):
    """Cyclic coordinate descent for ½||y - xw||² + l1||w||₁ (scikit-learn's cyclic
    enet_coordinate_descent with l2 = 0, in its Gram form: q = xᵀr is updated in O(P) per
    coordinate; attempt a005). The duality gap is evaluated on an exactly recomputed residual
    with sklearn's stopping rule. Returns (w, iterations, converged, final duality gap)."""
    w = w.astype(np.float64).copy()
    g = x.T @ x
    col_sq = np.diag(g).copy()
    q = x.T @ (y - x @ w)
    d_w_tol, tol = tol, tol * float(y @ y)
    gap = float("inf")
    for k in range(max_iter):
        w_max = d_w_max = 0.0
        for j in range(x.shape[1]):
            if col_sq[j] == 0.0:
                continue
            wj = w[j]
            tmp = q[j] + col_sq[j] * wj
            nj = np.sign(tmp) * max(abs(tmp) - l1, 0.0) / col_sq[j]
            if nj != wj:
                q -= (nj - wj) * g[:, j]
                w[j] = nj
            d_w_max = max(d_w_max, abs(nj - wj))
            w_max = max(w_max, abs(nj))
        if w_max == 0.0 or d_w_max / w_max < d_w_tol or k == max_iter - 1:
            r = y - x @ w
            q = x.T @ r                                  # re-synchronize with the exact residual
            dual = float(np.max(np.abs(q))) if q.size else 0.0
            r2 = float(r @ r)
            if dual > l1:
                const = l1 / dual
                gap = 0.5 * (r2 + r2 * const * const)
            else:
                const, gap = 1.0, r2
            gap += l1 * float(np.sum(np.abs(w))) - const * float(r @ y)
            if gap < tol:
                return w, k + 1, True, gap
    return w, max_iter, False, gap


def from_params(p: dict):
    p = dict(p)
    kind = p.pop("type")
    if p.get("initial_guess") is not None:
        p["initial_guess"] = np.asarray(p["initial_guess"])
    cls = {"stlsq": STLSQ, "sr3": SR3, "lasso": Lasso}.get(kind)
    if cls is None:
        raise ValueError(f"unknown optimizer type {kind!r}")
    return cls(**p)
