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
    constraint_residual: float | None = None   # ConstrainedSR3: max |C·vec(Ξ) - d| of the
                                               # returned coefficients (physical units)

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
                "rank_deficient": self.rank_deficient,
                **({} if self.constraint_residual is None else
                   {"constraint_residual": float(self.constraint_residual)})}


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
    _omit_if_none = ("sparse_ind", "weights")   # M5 fields: absent from earlier saved documents

    def params(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__
             if not (k in self._omit_if_none and getattr(self, k) is None)}
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                d[k] = v.tolist()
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
    The default stays "normalized" until the Q-08 study (experiments/m4-q08-*) concludes.

    sparse_ind (OPT-10): library columns (term indices) that are thresholded and ridge-penalized;
    every other column is unpenalized: never thresholded and without ridge (as PySINDy).
    Coefficients keep their full (P, D) shape (PySINDy's coef_ holds only the sparse_ind
    columns). In fit_group the unpenalized columns are kept for every problem and the group
    threshold acts on the sparse_ind columns only."""
    threshold: float = 0.1
    alpha: float = 0.05
    max_iter: int = 20
    normalize_columns: bool = False
    unbias: bool = True
    initial_guess: np.ndarray | None = field(default=None, compare=False)
    threshold_units: str = "normalized"
    sparse_ind: tuple | None = None

    def __post_init__(self):
        _check_common(self.max_iter)
        if not self.threshold >= 0:
            raise ValueError("threshold must be non-negative")
        if not self.alpha >= 0:
            raise ValueError("alpha must be non-negative")
        if self.threshold_units not in THRESHOLD_UNITS:
            raise ValueError(f"threshold_units must be one of {THRESHOLD_UNITS}, "
                             f"got {self.threshold_units!r}")
        if self.sparse_ind is not None:
            ind = tuple(np.atleast_1d(np.asarray(self.sparse_ind)).tolist())
            if not ind or any(isinstance(i, bool) or not isinstance(i, int) or i < 0
                              for i in ind) or len(set(ind)) != len(ind):
                raise ValueError("sparse_ind must be a non-empty list of distinct non-negative "
                                 f"column indices, got {self.sparse_ind!r} (OPT-10)")
            object.__setattr__(self, "sparse_ind", ind)

    def _keep(self, p, d):
        """(P, D) mask of the columns that are never thresholded, or None."""
        if self.sparse_ind is None:
            return None
        if max(self.sparse_ind) >= p:
            raise ValueError(f"sparse_ind {list(self.sparse_ind)} out of range for {p} library "
                             "columns")
        keep = np.ones((p, d), dtype=bool)
        keep[list(self.sparse_ind)] = False
        return keep

    def fit(self, theta, y, sample_weight=None) -> Result:
        theta, y, _ = _check_inputs(theta, y, sample_weight)
        return _stlsq(self, [theta], [y], group=False)[0][0]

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
    keep = cfg._keep(p, d)
    xs, norms, grams, units = [], [], [], []
    for th, y in zip(thetas, ys):
        x, nm = _normalize(th, cfg.normalize_columns)
        xs.append(x)
        norms.append(nm)
        grams.append(_gram(x, y))                # every iteration solves a block of it
        # coefficients in threshold units = coefficients in solve units / unit
        units.append(nm[:, None] if (nm is not None and cfg.threshold_units == "physical")
                     else np.ones((1, 1)))
    ridge = [(xs[k], ys[k], grams[k], cfg.alpha) for k in range(b)]
    if keep is not None and cfg.alpha > 0:
        # sparse_ind (OPT-10): the kept columns are unpenalized. The ridge on the thresholded
        # columns only is least squares on the design augmented by sqrt(alpha) rows for those
        # columns, solved by the same _solve_block (gate unchanged) with alpha = 0.
        aug = np.sqrt(cfg.alpha) * np.eye(p)[list(cfg.sparse_ind)]
        for k in range(b):
            xa, ya = np.vstack([xs[k], aug]), np.vstack([ys[k], np.zeros((aug.shape[0], d))])
            ridge[k] = (xa, ya, _gram(xa, ya), 0.0)
    supports = [np.ones((p, d), dtype=bool) for _ in range(b)]
    # The initial guess only seeds the first support comparison (as upstream, OP-B-6).
    prevs = [(_solve_grouped(xs[k], ys[k], supports[k], 0.0, grams[k])[0]
              if cfg.initial_guess is None else
              _initial(xs[k], ys[k], cfg.initial_guess, norms[k])) != 0 for k in range(b)]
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
        for k in active:
            xr, yr, gr, ar = ridge[k]
            raws[k], *diag[k] = _solve_grouped(xr, yr, supports[k], ar, gr)
            iters[k] = it
        if group:
            mag = np.sqrt(np.mean([(raws[k] / units[k]) ** 2 for k in active], axis=0))
            big = mag >= cfg.threshold
            new = supports[active[0]] & (big if keep is None else big | keep)
            news = {k: new for k in active}
        else:
            news = {}
            for k in active:
                big = np.abs(raws[k] / units[k]) >= cfg.threshold
                news[k] = supports[k] & (big if keep is None else big | keep)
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
    results = []
    for k in range(b):
        rank, ncol, cond, meth = diag[k]
        near = ()
        if cfg.threshold > 0 and supports[k].size:
            r = np.abs(raws[k] / units[k]) / cfg.threshold
            hit = (r > 0.9) & (r < 1.1)
            hit = np.argwhere(hit if keep is None else hit & ~keep)
            near = tuple((int(a), int(c), float(raws[k][a, c])) for a, c in hit)
        coef = coefs[k]
        if ridge[k][0] is not xs[k] and not cfg.unbias:    # diagnostics of the unaugmented Θ_S
            rank, ncol, cond = _support_conditioning(xs[k], supports[k])
        if cfg.unbias and supports[k].any():
            coef, rank, ncol, cond, meth = _unbias(xs[k], ys[k], supports[k], grams[k])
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
def _reg(name: str) -> str:
    """"l0" | "l1" | "l2" for a regularizer name; "weighted_*" names share the plain operator
    (the weight is then an array of the coefficients' shape)."""
    n = name.lower()
    return n[len("weighted_"):] if n.startswith("weighted_") else n


def prox(name: str, x: np.ndarray, weight) -> np.ndarray:
    """Proximal operator of weight·R at x (UTL-09): l0 hard threshold at sqrt(2·weight),
    l1 soft threshold, l2 shrinkage x/(1+2·weight). `weight` is a scalar or an array of x's
    shape (weighted regularizers, OPT-13), applied elementwise."""
    n = _reg(name)
    if n == "l0":
        return x * (np.abs(x) > np.sqrt(2.0 * weight))
    if n == "l1":
        return np.sign(x) * np.maximum(np.abs(x) - weight, 0.0)
    if n == "l2":
        return x / (1.0 + 2.0 * weight)
    raise ValueError(f"unknown regularizer {name!r} (l0, l1, l2)")


def penalty(name: str, x: np.ndarray, weight) -> float:
    n = _reg(name)
    if n == "l0":                                    # weight: scalar or elementwise array
        return float(np.sum(weight * (x != 0)))
    if n == "l1":
        return float(np.sum(weight * np.abs(x)))
    if n == "l2":
        return float(np.sum(weight * x * x))
    raise ValueError(f"unknown regularizer {name!r} (l0, l1, l2)")


# --------------------------------------------------------------------------- SR3
REGULARIZERS = ("l0", "l1", "l2", "weighted_l0", "weighted_l1", "weighted_l2")


@dataclass(frozen=True)
class SR3(_Config):
    """Sparse relaxed regularized regression (OPT-12):
    min_{ξ,w} ½||Y - Θξ||² + lam·R(w) + 1/(2nu)||ξ - w||².  Returns w (the sparse iterate).

    Weighted regularizers (OPT-13): regularizer "weighted_l0" | "weighted_l1" | "weighted_l2"
    with `weights`, a non-negative (P, D) array shaped like Ξ (rows: library terms, columns:
    targets). The penalty is lam·Σ_ij weights_ij·R(w_ij): each coefficient gets its own l0
    threshold sqrt(2·lam·nu·weights_ij), l1 shrinkage lam·nu·weights_ij or l2 factor; a zero
    weight leaves that coefficient unpenalized. Like lam, the weights act on the coefficients in
    solve units (the normalized ones when normalize_columns=True). PySINDy's array
    reg_weight_lam (D, P) is lam=1, weights=reg_weight_lam.T."""
    lam: float = 0.005
    regularizer: str = "l0"
    nu: float = 1.0
    tol: float = 1e-5
    max_iter: int = 30
    normalize_columns: bool = False
    unbias: bool = False
    initial_guess: np.ndarray | None = field(default=None, compare=False)
    weights: np.ndarray | None = field(default=None, compare=False)

    def __post_init__(self):
        _check_common(self.max_iter)
        reg = self.regularizer.lower()
        if reg not in REGULARIZERS:
            raise ValueError(f"unknown regularizer {self.regularizer!r} "
                             f"({', '.join(REGULARIZERS)})")
        if reg.startswith("weighted") and self.weights is None:
            raise NotImplementedError(
                f"regularizer {self.regularizer!r} needs per-coefficient weights: pass "
                "weights= (a non-negative (P, D) array shaped like the coefficients) "
                "(FEATURE_MATRIX OPT-13)")
        if self.weights is not None:
            if not reg.startswith("weighted"):
                raise ValueError(f"weights= needs a weighted regularizer ('weighted_{reg}'), "
                                 f"got {self.regularizer!r} (OPT-13)")
            w = np.array(self.weights, dtype=np.float64)       # a copy: configs are immutable
            if w.ndim != 2 or not np.all(np.isfinite(w)) or np.any(w < 0):
                raise ValueError("weights must be a finite, non-negative 2-D array of shape "
                                 f"(P, D) (OPT-13), got shape {w.shape}")
            object.__setattr__(self, "weights", w)
        if not self.nu > 0:
            raise ValueError("nu must be positive")
        if not self.tol > 0:
            raise ValueError("tol must be positive")
        if not self.lam >= 0:
            raise ValueError("lam must be non-negative")

    @staticmethod
    def l0_weight(threshold, nu: float = 1.0):
        """lam giving an L0 hard threshold equal to `threshold` (OPT-15): threshold²/(2nu).
        An array of per-coefficient thresholds gives the matching weights (lam = 1)."""
        return threshold ** 2 / (2.0 * nu)

    def _lam(self, shape):
        """lam (scalar) or lam·weights (weighted regularizers, shape-checked)."""
        if self.weights is None:
            return self.lam
        if self.weights.shape != shape:
            raise ValueError(f"weights must have the coefficient shape (P, D) = {shape}, got "
                             f"{self.weights.shape} (OPT-13)")
        return self.lam * self.weights

    def _constraints(self, p, d, norms):
        """Equality constraints in solve units (ConstrainedSR3); None for SR3."""
        return None

    def fit(self, theta, y, sample_weight=None) -> Result:
        theta, y, _ = _check_inputs(theta, y, sample_weight)
        xs, norms = _normalize(theta, self.normalize_columns)
        n, p = xs.shape
        lam = self._lam((p, y.shape[1]))
        cons = self._constraints(p, y.shape[1], norms)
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

        floor = 1.0 / ((s[0] * s[0] if s.size else 0.0) + 1.0 / self.nu)   # λmin(H⁻¹)
        kkt = None if cons is None else _EqualityKKT(solve, *cons[:2], p, y.shape[1], floor)
        step = solve if kkt is None else kkt.solve
        obj, state, it = [], "max_iter", 0
        msg = f"not converged after max_iter={self.max_iter}"
        xi = w.copy()
        for it in range(1, self.max_iter + 1):
            xi = step(xty + w / self.nu)
            w_new = prox(self.regularizer, xi, lam * self.nu)
            r = y - xs @ xi
            obj.append(0.5 * float(np.sum(r * r)) + penalty(self.regularizer, w_new, lam)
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
        if kkt is not None:
            coef, support, note, violated = self._output(solve, kkt, cons, xty + w / self.nu, w,
                                                          support)
            msg += note
        if self.unbias and support.any():
            coef, rank, ncol, conds, _ = _unbias(xs, y, support)
            rank, ncol, conds = tuple(rank), tuple(ncol), tuple(conds)
        if norms is not None:
            coef = coef / norms[:, None]
        res = None if cons is None else self._residual(coef)
        if res is not None and self.project_output and violated:
            state = "failed"            # M5-R3: projected output must satisfy the constraints
            msg += (f"; FAILED: projected coefficients violate the constraints (max residual "
                    f"{res:.3g}); C is nearly rank-deficient or inconsistent in floating point")
        elif res is not None and self.project_output:
            # R2-3 / M6-R5 / M6.5c / M7-R5: nearly dependent rows. Decided in column-normalized
            # units (those of normalize_columns=True, whatever the setting), so the decision
            # does not depend on the scale of a library column, of Θ or of y. Only the state
            # and the message can change; the coefficients are never touched.
            found = _blown_up_check(xs, y, u, s, vt, full_rank, norms is not None, cons[3],
                                    self.constraint_rhs)
            if found:
                state = "failed"
                msg += _blown_up_message(found, res)
        status = SolverStatus(state, it, msg, rank, ncol, conds, (),
                              None if norms is None else tuple(map(float, norms)), tuple(obj),
                              constraint_residual=res)
        return Result(coef, support, status)


# --------------------------------------------------------------------------- equality constraints
def reorder_constraints(c, n_features: int, output_order: str = "feature") -> np.ndarray:
    """Switch the columns of a constraint matrix between the two vectorizations of Ξ (UTL-11):
      "feature": column p·D + d is coefficient (term p, target d), i.e. Ξ (P, D) flattened
                 row-major (the native vec(Ξ));
      "target":  column d·P + p, i.e. PySINDy's coef_ (D, P) flattened (its default order).
    `output_order` is the order of the result; the input is in the other one."""
    c = np.asarray(c, dtype=np.float64)
    c2 = np.atleast_2d(c)
    if c2.ndim != 2 or n_features < 1 or c2.shape[1] % n_features:
        raise ValueError(f"constraint matrix with {c2.shape[-1]} columns is not a multiple of "
                         f"n_features={n_features}")
    m, n_t = c2.shape[0], c2.shape[1] // n_features
    if output_order == "feature":
        shape = (m, n_t, n_features)
    elif output_order == "target":
        shape = (m, n_features, n_t)
    else:
        raise ValueError(f"output_order must be 'feature' or 'target', got {output_order!r}")
    out = c2.reshape(shape).transpose(0, 2, 1).reshape(m, -1)
    return out if c.ndim == 2 else out[0]


_COND_WARN = 1.0 / np.sqrt(np.finfo(np.float64).eps)    # constraint rows: warn above this cond
_CONS_TOL = 1e-8                                         # projected-output residual, relative


def _forced_split(cs, d):
    """(forced, strong): norms of the minimum-norm solution C⁺d of the constraints alone (rows
    normalized, as _row_basis) along the nearly dependent directions of C (σ_i < σ_max·√eps)
    and along the others. Every Ξ satisfying the constraints has a component at least `forced`
    along the first set (‖V_wᵀξ‖ = ‖Σ_w⁻¹U_wᵀd‖)."""
    rn = np.linalg.norm(cs, axis=1)
    rn = np.where(rn > 0, rn, 1.0)
    u, s, _ = np.linalg.svd(cs / rn[:, None], full_matrices=False)
    keep = s > _EPS * max(cs.shape) * (s[0] if s.size else 0.0)
    comp = (u[:, keep].T @ (np.asarray(d) / rn)) / s[keep]
    weak = s[keep] * _COND_WARN < s[0]
    return float(np.linalg.norm(comp[weak])), float(np.linalg.norm(comp[~weak]))


def _weak_split(cs, d):
    """Constraint split for the blow-up check, on the row-normalized C (cs in the units of the
    check). Returns (cond, forced, strong, rho, vs, ds):
      cond    condition number over the numerical rank (rcond eps·max(m, K), as C5);
      forced  ‖Σ_w⁻¹U_wᵀd‖ along the nearly dependent directions (σ_i < σ_max·√eps): every Ξ
              that satisfies the constraints has at least this norm along them;
      strong  the same over the other directions;
      rho     8·m·eps·‖d‖/σ_min, the rounding uncertainty of `forced`;
      vs, ds  the strong directions (K, k) and their right-hand side: Ξ honours the
              well-conditioned part of the constraints iff vsᵀ·vec(Ξ) = ds;
      va, da  the same over all retained directions (the whole constraint set)."""
    rn = np.linalg.norm(cs, axis=1)
    rn = np.where(rn > 0, rn, 1.0)
    dn = np.asarray(d, dtype=np.float64) / rn
    u, s, vt = np.linalg.svd(cs / rn[:, None], full_matrices=False)
    keep = s > _EPS * max(cs.shape) * (s[0] if s.size else 0.0)
    u, s, vt = u[:, keep], s[keep], vt[keep]
    if not s.size:
        return float("inf"), 0.0, 0.0, 0.0, vt.T, np.zeros(0), vt.T, np.zeros(0)
    comp = (u.T @ dn) / s
    weak = s * _COND_WARN < s[0]
    rho = 8.0 * cs.shape[0] * _EPS * float(np.linalg.norm(dn)) / float(s[-1])
    return (float(s[0] / s[-1]), float(np.linalg.norm(comp[weak])),
            float(np.linalg.norm(comp[~weak])), rho, vt[~weak].T, comp[~weak], vt.T, comp)


def _forced_split(cs, d):
    """(forced, strong) of _weak_split (kept for the M6.5c tests)."""
    return _weak_split(cs, d)[1:3]


def _strong_fit_misfit(b, uty, y_perp2, vs, ds, d_out):
    """min ‖Y − Θξ‖ subject to vsᵀ·vec(ξ) = ds (vec row-major, as the constraints), with Θ given
    by its reduced SVD: B = Σ_rV_rᵀ (r, P), uty = U_rᵀY (r, D), y_perp2 = ‖Y − U_rU_rᵀY‖².
    Rank-revealing: ξ = vs·ds + N·z with N an orthonormal basis of the complement of vs, and z
    the minimum-norm least-squares solution (SVD, explicit rcond eps·max(shape))."""
    a = np.kron(b, np.eye(d_out))                       # vec(Bξ) = (B ⊗ I_D)·vec(ξ)
    x0 = vs @ ds
    q, _ = np.linalg.qr(vs, mode="complete")
    nb = q[:, vs.shape[1]:]
    rhs = uty.ravel() - a @ x0
    if nb.shape[1]:
        an = a @ nb
        z = np.linalg.lstsq(an, rhs, rcond=_EPS * max(an.shape))[0]
        rhs = rhs - an @ z
    return float(np.sqrt(max(y_perp2, 0.0) + float(rhs @ rhs)))


def _blown_up_check(xs, y, u, s, vt, rank, normalized, cs, d):
    """M7-R5 rule for nearly dependent constraint rows (research/m6_5/constraint_check_v2.md).
    xs, cs: Θ and C in solve units; u, s, vt the SVD of xs; rank its numerical rank.
    Everything is converted to column-normalized units (ξ̃_p = ξ_p·‖θ_p‖). The decision depends
    on the problem only (Θ, Y, C, d), not on the returned Ξ. With the row
    condition number above 1/√eps, returns
      "coefficients"  F − ρ > S: the constraints alone force more along their nearly dependent
                      directions (F) than the minimum-norm least-squares fit of Θξ ≈ Y plus the
                      well-conditioned part of the constraints together (S); ρ the rounding
                      uncertainty of F;
      "fit"           F > ρ and m_all > m_R + (‖Y‖ + m_R) (+ rounding): the best fit that
                      honours all constraints (m_all) is worse than the best fit that honours
                      only the well-conditioned ones (m_R) by more than the size of the data
                      plus m_R (with Y ≡ 0, m_R is the size of the predictions the
                      well-conditioned constraints force). Both are least-squares optima, so
                      sparsity and shrinkage of Ξ do not enter;
    as (clause, numbers for the message), and None otherwise (also below the gate). Supersedes
    the M6.5c rule, whose conjunction "F > S and (‖Ξ‖ > S/√eps or ‖Y − ΘΞ‖ > ‖Y‖)" passed blow-ups along nearly collinear library
    columns as converged."""
    d_out = y.shape[1]
    if normalized:
        cn = np.ones(xs.shape[1])
        un, sn, vtn, rk = u, s, vt, rank
    else:
        cn = np.linalg.norm(xs, axis=0)
        cn = np.where(cn > 0, cn, 1.0)
    ct = cs / np.repeat(cn, d_out)[None, :]
    cond, forced, strong, rho, vs, ds, va, da = _weak_split(ct, d)
    if not cond > _COND_WARN:
        return None
    if not normalized:
        un, sn, vtn = np.linalg.svd(xs / cn, full_matrices=False)
        rk = int(np.sum(sn > _EPS * max(xs.shape) * (sn[0] if sn.size else 0.0)))
    ur, sr, vr = un[:, :rk], sn[:rk], vtn[:rk].T
    uty = ur.T @ y
    ref = vr @ (uty / sr[:, None])
    scale = float(np.linalg.norm(ref)) + strong
    info = dict(cond=cond, forced=forced, scale=scale)
    if _blown_up(forced, rho, scale) == "coefficients":
        return "coefficients", info
    if not forced > rho:
        return None
    y_norm = float(np.linalg.norm(y))
    y_perp = y - ur @ uty
    b, yp2 = sr[:, None] * vr.T, float(np.sum(y_perp * y_perp))
    m_r = _strong_fit_misfit(b, uty, yp2, vs, ds, d_out)
    m_all = _strong_fit_misfit(b, uty, yp2, va, da, d_out)
    slack = np.sqrt(_EPS) * (m_r + y_norm + (float(sn[0]) if sn.size else 0.0)
                             * float(np.linalg.norm(da)))
    if _blown_up(forced, rho, scale, m_all, m_r, y_norm, slack) == "fit":
        return "fit", dict(info, misfit=m_all, m_r=m_r, y_norm=y_norm)
    return None


def _blown_up(forced, rho, scale, misfit=0.0, m_r=0.0, y_norm=0.0, slack=0.0):
    """The decision of _blown_up_check from its numbers: "coefficients" iff forced − rho > scale;
    else "fit" iff forced > rho and misfit (m_all) > 2·m_r + y_norm + slack; else ""."""
    if forced - rho > scale:
        return "coefficients"
    if forced > rho and misfit > 2.0 * m_r + y_norm + slack:
        return "fit"
    return ""


def _blown_up_message(found, res):
    how, v = found
    if how == "coefficients":
        rel = (f"{v['forced'] / v['scale']:.3g}x the scale {v['scale']:.3g} of the least-squares "
               "fit plus the well-conditioned constraints" if v["scale"] > 0 else
               "while the least-squares fit and the well-conditioned constraints are zero")
        why = (f"force coefficients of norm {v['forced']:.3g} along their nearly dependent "
               f"directions ({rel}; column-normalized units)")
    else:
        why = (f"honouring their nearly dependent directions worsens the best attainable fit to "
               f"||y - Theta Xi|| = {v['misfit']:.3g}, more than ||y|| = {v['y_norm']:.3g} plus "
               f"twice the best fit {v['m_r']:.3g} under the well-conditioned constraints only")
    return (f"; FAILED: the constraints are nearly dependent (cond {v['cond']:.3g}) and {why}; "
            "a relative change of 1/cond in C would remove or contradict these directions: "
            "drop near-duplicate rows or check constraint_rhs; if the large value is intended, "
            "state the difference of the nearly equal rows as its own unit-norm row "
            f"(max residual {res:.3g})")


def _row_violation(cs, d, x, kkt_cond: float) -> bool:
    """True when some constraint row i is violated beyond round-off, in solve units:
        |C_i ξ - d_i| > tol·(|d_i| + Σ_j |C_ij ξ_j|) + 64·eps·κ·||C_i||·||ξ||,   tol = 1e-8,
    κ the condition number of the projection's Schur complement (its backward-error level).
    Every term scales with a row of C and its d_i, and with Ξ and d together, so the test does
    not depend on row scaling or on the units of the data (second re-review R2-3: the earlier
    absolute ||C_i|| term hid violations when Ξ and d were small). A solution blown up along a
    nearly dependent direction can pass it (it is backward stable); fit() reports that case
    separately (_blown_up_check: row cond > 1/√eps, the constraint-forced component along the
    nearly dependent directions larger than the least-squares fit plus the well-conditioned
    constraints, or a best attainable fit worse by more than ‖y‖ + m_R; M7-R5)."""
    x = np.asarray(x).ravel()
    lhs = cs @ x
    scale = _CONS_TOL * (np.abs(d) + np.abs(cs) @ np.abs(x)) \
        + 64.0 * _EPS * kkt_cond * np.linalg.norm(cs, axis=1) * np.linalg.norm(x)
    return bool(np.any(np.abs(lhs - d) > scale))


def _row_cond(c) -> float:
    """Condition number of the row-normalized constraint matrix over its numerical rank."""
    rn = np.linalg.norm(c, axis=1)
    s = np.linalg.svd(c / np.where(rn > 0, rn, 1.0)[:, None], compute_uv=False)
    s = s[s > _EPS * max(c.shape) * (s[0] if s.size else 0.0)]
    return float(s[0] / s[-1]) if s.size else float("inf")


def _row_basis(c, d, what="constraints"):
    """Orthonormal rows (r, K) and right-hand side equivalent to the consistent system c·x = d,
    by the SVD of c (rank-revealing, explicit rcond = eps·max(m, K), as C5). Raises if
    rank([c | d]) > rank(c) (inconsistent). Returns (rows, rhs, rank)."""
    m, k = c.shape
    rn = np.linalg.norm(c, axis=1)              # row scaling does not change the constraint set;
    rn = np.where(rn > 0, rn, 1.0)              # normalize so the checks are scale-invariant
    c, d = c / rn[:, None], d / rn              # (re-review N-3)
    u, s, vt = np.linalg.svd(c, full_matrices=False)
    tol = _EPS * max(m, k) * (s[0] if s.size else 0.0)
    r = int(np.sum(s > tol))
    if r == 0:
        raise ValueError(f"{what}: the constraint matrix is zero")
    if s[0] > _COND_WARN * s[r - 1]:
        import warnings
        warnings.warn(f"{what} are nearly dependent: cond = {s[0] / s[r - 1]:.3g} over the "
                      f"{r} retained directions (> 1/sqrt(eps)); the fit may violate them or "
                      "return very large coefficients (check status.constraint_residual)",
                      UserWarning, stacklevel=5)
    r_aug = int(np.linalg.matrix_rank(np.hstack([c, d[:, None]])))
    if r_aug > r:
        gap = float(np.linalg.norm(d - u[:, :r] @ (u[:, :r].T @ d)))
        raise ValueError(
            f"{what} are inconsistent: rank(C) = {r} but rank([C | d]) = {r_aug}; no "
            f"coefficients satisfy C·vec(Ξ) = d (least-squares misfit {gap:.3g}). Check the "
            "right-hand side and the constraint order ('feature' vs 'target').")
    return vt[:r], (u[:, :r].T @ d) / s[:r], r


class _EqualityKKT:
    """Closed-form solution of the relaxed SR3 step with equality constraints (OPT-17):
        min_ξ ½||Y - Θξ||² + 1/(2nu)||ξ - w||²  s.t.  A·vec(ξ) = b,
    KKT system [H⊗I Aᵀ; A 0][vec ξ; μ] = [vec g; b], H = ΘᵀΘ + I/nu, g = ΘᵀY + w/nu. With
    z = H⁻¹g (the unconstrained SR3 solve, from the SVD of Θ) the solution is
    ξ = z + H⁻¹Aᵀμ, S μ = b - A·vec(z), S = A(H⁻¹⊗I)Aᵀ. A has orthonormal rows (_row_basis),
    so S is symmetric positive definite with eigenvalues in [floor, nu], floor =
    1/(s_max² + 1/nu): it is never worse conditioned than the unconstrained SR3 step. It is
    factorized once by eigendecomposition; the computed λmin is certified against floor (a
    value below floor/2 means the rows lost orthonormality and raises)."""

    def __init__(self, solve, rows, rhs, p, d, floor):
        self.a = rows.reshape(-1, p, d)                          # constraint rows as (P, D)
        k = self.a.shape[0]
        self.ha = solve(self.a.transpose(1, 0, 2).reshape(p, k * d)).reshape(p, k, d) \
            .transpose(1, 0, 2)                                  # H⁻¹·A_i
        lam, self.v = np.linalg.eigh(np.einsum("ipd,jpd->ij", self.a, self.ha))
        if not lam[0] >= 0.5 * floor:
            raise FloatingPointError(f"constraint Schur complement below its certified bound "
                                     f"(λmin {lam[0]:.3g} < {floor:.3g}/2, λmax {lam[-1]:.3g})")
        self.lam, self.rhs, self._solve, self.floor = lam, rhs, solve, floor
        self.cond = float(lam[-1] / lam[0])

    def solve(self, g):
        z = self._solve(g)
        mu = self.v @ ((self.v.T @ (self.rhs - np.einsum("ipd,pd->i", self.a, z))) / self.lam)
        return z + np.einsum("ipd,i->pd", self.ha, mu)


@dataclass(frozen=True)
class ConstrainedSR3(SR3):
    """SR3 with linear equality constraints C·vec(Ξ) = d (OPT-17; D-0014 Q-09).

    constraint_lhs C (m, P·D) and constraint_rhs d (m,) act on the coefficients in physical
    units (also with normalize_columns=True; PySINDy constrains the normalized ones).
    constraint_order: "feature" (default; column p·D + d, Ξ flattened row-major) or "target"
    (column d·P + p, PySINDy's default order); see reorder_constraints (UTL-11).
    The relaxed update ξ is the closed-form KKT solution (_EqualityKKT; no cvxpy). Feasibility
    is checked once per fit: inconsistent constraints (rank([C|d]) > rank(C)) raise ValueError;
    redundant rows (rank(C) < m) raise a UserWarning and the consistent system is replaced by an
    orthonormal basis of its rows. All regularizers of SR3, including weighted ones, apply to w.
    project_output (default True): the returned coefficients are the KKT solution on the
    support of the sparse iterate w (off-support coefficients fixed at zero), so they satisfy
    the constraints to round-off; if that support cannot satisfy them, the constrained
    coefficients (nonzero columns of C) are added to it (reported in status.message).
    project_output=False returns w itself, as PySINDy, which in general violates the
    constraints. status.constraint_residual is max |C·vec(Ξ) - d| of the returned coefficients.
    status.state is "failed" when the projected output violates a row beyond round-off
    (_row_violation, independent of the units of Ξ and of row scaling) or when nearly dependent
    rows (cond > 1/√eps, in column-normalized units) force a blow-up (_blown_up_check; R2-3,
    M6-R5, M6.5c, M7-R5; research/m6_5/constraint_check_v2.md): the minimum-norm component that
    the constraints force along their nearly dependent directions exceeds (beyond rounding) the
    scale S = ‖minimum-norm least-squares fit of Θξ ≈ y‖ + ‖well-conditioned part of C⁺d‖, or
    honouring those directions worsens the best attainable fit by more than ‖y‖ + m_R (m_R the
    best fit under the well-conditioned directions only). The check changes only the state and
    the message, never the coefficients. Below cond 1/√eps nothing is checked.
    Inequality constraints (OPT-18) are not native: see `inequality_constraints`."""
    constraint_lhs: np.ndarray | None = field(default=None, compare=False)
    constraint_rhs: np.ndarray | None = field(default=None, compare=False)
    constraint_order: str = "feature"
    project_output: bool = True
    inequality_constraints: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.inequality_constraints:
            raise NotImplementedError(
                "inequality constraints (FEATURE_MATRIX OPT-18) need a QP solver (cvxpy), which "
                "the NumPy/SciPy core does not use (CONTRACTS C9, D-0014 Q-09). Use PySINDy's "
                "ConstrainedSR3(inequality_constraints=True) through the benchmark reference "
                "adapter sindy-bench/adapters/pysindy_ref.py (sindy-ref environment).")
        if self.constraint_lhs is None or self.constraint_rhs is None:
            raise ValueError("ConstrainedSR3 needs constraint_lhs and constraint_rhs; use SR3 "
                             "for an unconstrained fit")
        c = np.atleast_2d(np.array(self.constraint_lhs, dtype=np.float64))
        d = np.atleast_1d(np.array(self.constraint_rhs, dtype=np.float64))
        if c.ndim != 2 or d.shape != (c.shape[0],):
            raise ValueError(f"constraint_lhs must be (m, P·D) and constraint_rhs (m,); got "
                             f"{c.shape} and {d.shape}")
        if not (np.all(np.isfinite(c)) and np.all(np.isfinite(d))):
            raise ValueError("constraints must be finite")
        if self.constraint_order not in ("feature", "target"):
            raise ValueError(f"constraint_order must be 'feature' or 'target', got "
                             f"{self.constraint_order!r}")
        if self.unbias:
            raise ValueError("unbias=True refits without the constraints; use "
                             "project_output=True (the default) for constrained coefficients")
        object.__setattr__(self, "constraint_lhs", c)
        object.__setattr__(self, "constraint_rhs", d)

    def _feature_order(self, p, d):
        c = self.constraint_lhs
        if c.shape[1] != p * d:
            raise ValueError(f"constraint_lhs has {c.shape[1]} columns; this problem has P·D = "
                             f"{p}·{d} = {p * d} coefficients")
        return c if self.constraint_order == "feature" else reorder_constraints(c, p, "feature")

    def _constraints(self, p, d, norms):
        c = self._feature_order(p, d)
        cs = c if norms is None else c / np.repeat(norms, d)[None, :]   # Ξ_phys = Ξ_s / norm
        rows, rhs, r = _row_basis(cs, self.constraint_rhs)
        if r < c.shape[0]:
            import warnings
            warnings.warn(f"{c.shape[0] - r} of {c.shape[0]} equality constraints are redundant "
                          f"(rank {r}); fitting with an equivalent basis of {r} rows (OPT-17)",
                          UserWarning, stacklevel=4)
        return rows, rhs, r, cs, _row_cond(cs)

    def _output(self, solve, kkt, cons, g, w, support):
        """(coef, support, note, violated) in solve units; see the class docstring. A support
        whose projection violates a constraint row (_row_violation) is replaced by the larger
        one; `violated` is True when the final projection still does."""
        rows, rhs, r, cs = cons[:4]
        note = f"; {cs.shape[0]} constraints (rank {r}, KKT cond {kkt.cond:.3g})"
        if not self.project_output:
            return w, support, note + ", output = sparse iterate w (constraints not enforced)", False
        p, d = w.shape
        found = None
        for allowed, how in ((support, "support of w"),
                             (support | np.any(cs != 0, axis=0).reshape(p, d),
                              "support of w plus the constrained coefficients")):
            off = np.flatnonzero(~allowed.ravel())
            fix = np.vstack([rows, np.eye(p * d)[off]])
            try:
                frows, frhs, _ = _row_basis(fix, np.concatenate([rhs, np.zeros(off.size)]))
            except ValueError:
                continue                 # this support cannot satisfy the constraints
            fk = _EqualityKKT(solve, frows, frhs, p, d, kkt.floor)
            coef = np.where(allowed, fk.solve(g), 0.0)
            bad = _row_violation(cs, self.constraint_rhs, coef, fk.cond)
            found = (coef, allowed, note + f", output projected on the {how}", bad)
            if not bad:
                break                    # else try the larger support (R2-3)
        if found is None:
            raise RuntimeError("unreachable: constraints are consistent on their own columns")
        return found

    def _violated(self, coef) -> bool:
        """Per-row violation test (_row_violation) of physical coefficients that are not a KKT
        solution (e.g. an ensemble aggregate, M5-R4): backward-error level with κ = 1."""
        c = self._feature_order(*coef.shape)
        return _row_violation(c, self.constraint_rhs, coef, 1.0)

    def _residual(self, coef):
        c = self._feature_order(*coef.shape)
        return float(np.max(np.abs(c @ coef.ravel() - self.constraint_rhs)))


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
    for k in ("initial_guess", "weights", "constraint_lhs", "constraint_rhs"):
        if p.get(k) is not None:
            p[k] = np.asarray(p[k], dtype=np.float64)
    if kind == "ensemble":
        from .ensemble import Ensemble
        return Ensemble.from_params(p)
    cls = {"stlsq": STLSQ, "sr3": SR3, "lasso": Lasso, "constrainedsr3": ConstrainedSR3}.get(kind)
    if cls is None:
        raise ValueError(f"unknown optimizer type {kind!r}")
    return cls(**p)
