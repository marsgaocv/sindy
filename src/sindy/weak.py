"""Weak-form PDE library (FEATURE_MATRIX PDE-08/09/11, PDE-M1/M2).

For a field u(t, x) on one trajectory, K integration windows (subdomains) Ω_k are boxes of
grid points, drawn from an explicit seed and always inside that trajectory's time span and
spatial grid, so windows never cross trajectory or split boundaries. On each window the test
function is separable, φ_k(t, x) = ψ(s_t) ∏_axes ψ(s_x), with ψ(s) = (1 - s²)^p on the window
mapped to s ∈ [-1, 1] (PySINDy's polynomial bump). Rows of the regression are

    target  y_k   = -∫ u ∂_t φ_k                       (PDE-11; time derivative moved onto φ)
    column  Θ_kj  =  ∫ θ_j φ_k

and the same coefficients Ξ as the strong form solve Θ Ξ ≈ y. Terms are evaluated as
  bias, f_j(u)           ∫ f_j(u) φ                     (no derivatives)
  ∂^α u_c                (-1)^|α| ∫ u_c ∂^α φ             (integration by parts, derivative-free)
  u_c^a ∂_k u_c          -1/(a+1) ∫ u_c^(a+1) ∂_k φ        (exact conservative form; class 2
                                                         deviation from PySINDy, which
                                                         differentiates u pointwise here)
  other f_j(u)·∂^α u_c   PySINDy's split: β = α // 2 moved onto (f φ) by the product rule,
                         (-1)^|β| Σ_δ≤β C(β, δ) ∫ ∂^δ f · ∂^(α-β) u_c · ∂^(β-δ) φ, with the
                         remaining pointwise derivatives from the library's spatial method.
Quadrature: per axis, composite trapezoid on the window's grid points with a least-norm
moment correction (exact for Legendre polynomials up to a degree K <= min((n-1)//2, 2p+1),
capped so the weights' norm stays within 4x trapezoid's; see `axis_vector`), tensor product
over axes. Window endpoints are grid points, where φ and its
first p-1 derivatives vanish.
Differences from PySINDy 2.1.0 WeakPDELibrary (documented in docs/pde.md): windows are index
boxes from `seed` at fit time (not the global RNG in __init__), sized in grid points
(`window`) rather than half-widths H_xt; `p` must cover every integrated derivative order (an
error, not a silent increase); time and space coordinates come from the fit call and the Grid.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections import OrderedDict, namedtuple
from functools import lru_cache
from math import comb, factorial, gamma, sqrt, pi

import numpy as np
from numpy.polynomial import legendre
from scipy.linalg import solve_triangular

from . import libraries as _lib
from .pde import Grid, PDELibrary, as_field, derivative_along, partial


def bump(s, p: int, d: int = 0) -> np.ndarray:
    """d-th derivative of ψ(s) = (1 - s²)^p, zero outside [-1, 1] (PDE-M2).

    Evaluated through Rodrigues' formula (stable for large p and d; the power basis loses up to
    ~9 digits at p = 24 and all of them at p = 48, M5 re-review 2 R2-1):
        d ≤ p:  ∂^d ψ = (-2)^d d! (1 - s²)^(p-d) P_d^(p-d, p-d)(s)
        d > p:  ∂^d ψ = (-2)^p d! / 2^(d-p) · P_(2p-d)^(d-p, d-p)(s)   (zero for d > 2p)
    with the symmetric Jacobi polynomials P_n^(a,a) from their three-term recurrence."""
    s = np.asarray(s, dtype=np.float64)
    if d > 2 * p:
        return np.zeros(s.shape)
    if d <= p:
        v = (-2.0) ** d * factorial(d) * (1.0 - s * s) ** (p - d) * _jacobi_sym(d, p - d, s)
    else:
        v = (-2.0) ** p * (factorial(d) / 2.0 ** (d - p)) * _jacobi_sym(2 * p - d, d - p, s)
    return np.where(np.abs(s) <= 1.0, v, 0.0)


def _jacobi_sym(n: int, a: int, x: np.ndarray) -> np.ndarray:
    """Jacobi P_n^(a,a)(x): P_0 = 1, P_1 = (a+1)x,
    k(k+2a) P_k = (k+a)[(2k+2a-1) x P_(k-1) - (k+a-1) P_(k-2)]."""
    p0 = np.ones(x.shape)
    if n == 0:
        return p0
    p1 = (a + 1.0) * x
    for k in range(2, n + 1):
        p0, p1 = p1, (k + a) * ((2 * k + 2 * a - 1) * x * p1 - (k + a - 1) * p0) / (k * (k + 2 * a))
    return p1


def bump_integral(p: int) -> float:
    """∫_{-1}^{1} (1 - s²)^p ds = √π Γ(p+1) / Γ(p+3/2) (closed form, PDE-M2)."""
    return sqrt(pi) * gamma(p + 1) / gamma(p + 1.5)


def trapezoid_weights(c: np.ndarray) -> np.ndarray:
    d = np.diff(c)
    w = np.zeros(c.size)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


GROWTH = 4.0          # ||w|| <= GROWTH·||trapezoid w|| (noise amplification bound, R2-1)
_DIAG_TOL = 1e-8      # Legendre degrees whose QR pivot falls below this (relative) are not used


def axis_vector(c: np.ndarray, p: int, m: int) -> np.ndarray:
    """Weights w with Σ_i w_i u(c_i) ≈ ∫ u ∂^m ψ over the window c (endpoints = window bounds).

    Composite trapezoid on u·∂^m ψ, then the least-norm correction that makes the rule exact
    for Legendre polynomials P_0..P_K (M5-R1). Plain trapezoid is accurate on well-resolved
    windows but on short ones (≈ 2p+1 points) breaks the exact moments ∫ s^k ∂^m ψ (e.g.
    ∫ ∂²ψ = 0), so a constant part of u leaks into derivative columns (O(1) relative error at
    9 points). The correction vanishes as the trapezoid rule converges.
    K is the largest degree ≤ min((n-1)//2, 2p+1) such that the Legendre basis on the nodes is
    well conditioned (QR pivots ≥ 1e-8 relative) and the corrected weights' norm stays within
    GROWTH = 4 times trapezoid's, so noise is never amplified much beyond plain trapezoid
    (second re-review R2-1: with K = 2p+1 the norm grew 60-1e4x for m close to p or p ≥ 40).
    If even K = 0 breaks the bound the rule is plain trapezoid (`quadrature_degree` returns
    -1; weak_rows reports it). The exact moments come from Gauss-Legendre quadrature of the
    stably evaluated `bump`. Weights depend on the window only through its normalized nodes
    s, so they are cached (re-review N-2; bounded by bytes, R2-2)."""
    w, _ = _scaled(c, p, m)
    return w


def quadrature_degree(c: np.ndarray, p: int, m: int) -> tuple:
    """(K used, K_max = min((n-1)//2, 2p+1)) for this window; K = -1 means plain trapezoid."""
    return _scaled(c, p, m)[1]


def _scaled(c, p, m):
    a, b = c[0], c[-1]
    s = (2.0 * c - (a + b)) / (b - a)
    w, ks = _unit_weights(p, m, s)
    return w * (b - a) / 2 * (2.0 / (b - a)) ** m, ks


@lru_cache(maxsize=1024)
def _moments(p: int, m: int, K: int) -> np.ndarray:
    """∫_{-1}^{1} ∂^m ψ(s) P_k(s) ds, k = 0..K, by Gauss-Legendre with p + K//2 + 2 nodes
    (the integrand has degree 2p - m + K)."""
    g, gw = legendre.leggauss(p + K // 2 + 2)
    return legendre.legvander(g, K).T @ (gw * bump(g, p, m))


def _compute_weights(p: int, m: int, s: np.ndarray):
    """Unit-window weights and (K, K_max); see axis_vector. Legendre rows are scaled to
    orthonormality on [-1, 1]; one QR of the Vandermonde gives the least-norm correction for
    every K at once (nested column spaces), so choosing K costs one factorization."""
    w0 = trapezoid_weights(s) * bump(s, p, m)
    kmax = min((s.size - 1) // 2, 2 * p + 1)
    sc = np.sqrt(np.arange(kmax + 1) + 0.5)
    v = legendre.legvander(s, kmax) * sc                       # (n, K+1)
    r = _moments(p, m, kmax) * sc - v.T @ w0
    q, rr = np.linalg.qr(v)
    piv = np.abs(np.diag(rr))
    good = piv >= _DIAG_TOL * piv[0]
    kc = kmax if good.all() else int(np.argmin(good)) - 1
    z = solve_triangular(rr[:kc + 1, :kc + 1].T, r[:kc + 1], lower=True)
    dws = np.cumsum(q[:, :kc + 1] * z, axis=1)                 # correction for K = 0..kc
    bound = GROWTH * np.linalg.norm(w0)
    k = kc
    while k >= 0 and np.linalg.norm(w0 + dws[:, k]) > bound:
        k -= 1
    w = w0 + dws[:, k] if k >= 0 else w0
    w.flags.writeable = False
    return w, (k, kmax)


class _WeightCache:
    """LRU cache of unit-window weights keyed by (p, m, normalized nodes rounded to 1e-12),
    bounded by bytes (keys + values; default 32 MB) instead of entries (second re-review R2-2:
    4096 entries of 1001-point non-uniform windows held 153 MB). Uniform grids need a handful
    of entries. Returned arrays are read-only; axis_vector's scaling makes a fresh copy."""

    def __init__(self, max_bytes: int = 32 * 2 ** 20):
        self.max_bytes = int(max_bytes)
        self._d = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def __call__(self, p, m, s):
        # the weights are computed from the same rounded nodes that form the key, so a cached
        # value does not depend on which window filled it (review M6-R6: call-order dependence)
        s = np.round(np.asarray(s, dtype=np.float64), 12) + 0.0   # + 0.0: -0.0 and 0.0 alike
        key = (p, m, s.tobytes())
        hit = self._d.get(key)
        if hit is not None:
            self._d.move_to_end(key)
            self.hits += 1
            return hit
        self.misses += 1
        val = _compute_weights(p, m, s)
        size = len(key[2]) + val[0].nbytes + 200
        if size <= self.max_bytes:
            self._d[key] = val
            self.bytes += size
            while self.bytes > self.max_bytes:
                k, (w, _) = self._d.popitem(last=False)
                self.bytes -= len(k[2]) + w.nbytes + 200
        return val

    def cache_info(self):
        return _CacheInfo(self.hits, self.misses, len(self._d), self.bytes, self.max_bytes)

    def cache_clear(self):
        self._d.clear()
        self.bytes = self.hits = self.misses = 0


_CacheInfo = namedtuple("CacheInfo", "hits misses currsize bytes max_bytes")
_unit_weights = _WeightCache()


@dataclass(frozen=True)
class WeakPDELibrary:
    """Weak-form counterpart of `PDELibrary` (same terms, names and coefficients).

    n_windows  K integration windows per trajectory (PySINDy `K`).
    window     points per window along (t, *space): an int for every axis or a tuple; default
               about a tenth of each axis (at least 2p+1 points; PySINDy's H_xt = L/20).
    p          test-function exponent; must be >= every derivative order moved onto φ.
    seed       window placement (numpy Generator); the same windows for equally shaped
               trajectories, so independent fits match separate single-trajectory fits.
    Other arguments as `PDELibrary` (method/order are used only for the pointwise derivatives
    of mixed terms that cannot be fully integrated by parts)."""
    function_library: object = None
    derivative_order: int = 2
    include_bias: bool = False
    include_interaction: bool = True
    multiindices: tuple | None = None
    n_windows: int = 100
    window: object = None
    p: int = 4
    seed: int = 0
    method: str = "finite_difference"
    order: int = 2

    def __post_init__(self):
        object.__setattr__(self, "_strong", PDELibrary(
            self.function_library, self.derivative_order, self.include_bias,
            self.include_interaction, self.multiindices, self.method, self.order))
        object.__setattr__(self, "function_library", self._strong.function_library)
        object.__setattr__(self, "multiindices", self._strong.multiindices)
        for name in ("n_windows", "p", "seed"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or \
                    v < (0 if name == "seed" else 1):
                raise ValueError(f"{name} must be a {'non-negative' if name == 'seed' else 'positive'}"
                                 f" integer, got {v!r}")

    @property
    def strong(self) -> PDELibrary:
        """The strong-form library with the same terms (used for pointwise predictions)."""
        return self._strong

    def terms(self, d: int, ndim: int) -> list:
        return self._strong.terms(d, ndim)

    def names(self, input_names, axis_names) -> list[str]:
        return self._strong.names(input_names, axis_names)

    # ----------------------------------------------------------------- windows
    def window_sizes(self, shape) -> tuple:
        """Points per window along (t, *space) for a trajectory of this shape."""
        n_ax = len(shape)
        if self.window is None:
            w = [min(n, max(2 * self.p + 1, int(round(n / 10)) | 1)) for n in shape]
        else:
            w = [int(self.window)] * n_ax if np.ndim(self.window) == 0 else \
                [int(v) for v in self.window]
        if len(w) != n_ax:
            raise ValueError(f"window has {len(w)} entries; pass one per axis (t, *space) = "
                             f"{n_ax}")
        lo = 2 * self.p + 1
        for k, (wk, n) in enumerate(zip(w, shape)):
            if not lo <= wk <= n:
                raise ValueError(f"window size {wk} along axis {k} must be between 2p+1 = {lo} "
                                 f"and the {n} available points (fewer points cannot resolve "
                                 f"the test function (1 - s²)^{self.p}; lower p or pass more "
                                 "points)")
        return tuple(w)

    def windows(self, shape) -> list:
        """K windows as tuples of (start, stop) index pairs along (t, *space), inside shape."""
        w = self.window_sizes(shape)
        rng = np.random.default_rng(self.seed)
        starts = np.stack([rng.integers(0, n - wk + 1, size=self.n_windows)
                           for n, wk in zip(shape, w)], axis=1)
        return [tuple((int(s), int(s) + wk) for s, wk in zip(row, w)) for row in starts]

    # ----------------------------------------------------------------- integrals
    def _pieces(self, u, grid):
        """Per column: a list of (coefficient, integrand field (T, *space), β on φ)."""
        st = self._strong
        d, ndim = u.shape[-1], grid.ndim
        lead = u.shape[:-1]
        fterms = st.function_library.terms(d)
        fv = st.function_library.transform(u.reshape(-1, d)).reshape(lead + (-1,))
        zero = (0,) * ndim
        cols, kinds = [], []
        if st.include_bias:
            cols.append([(1.0, np.ones(lead), zero)])
            kinds.append("weak")
        for j in range(fv.shape[-1]):
            cols.append([(1.0, fv[..., j], zero)])
            kinds.append("weak")
        ders = [(a, c) for a in st.derivatives(ndim) for c in range(d)]
        for a, c in ders:
            cols.append([((-1.0) ** sum(a), u[..., c], a)])
            kinds.append("weak")
        if st.include_interaction:
            cache = {}

            def du(g, alpha, key):
                if not any(alpha):
                    return g
                if (key, alpha) not in cache:
                    cache[(key, alpha)] = partial(g, grid, alpha, st.method, st.order)
                return cache[(key, alpha)]

            for a, c in ders:
                for j, ft in enumerate(fterms):
                    mono = _monomial_power(ft, c)
                    if mono is not None and sum(a) == 1:
                        k = a.index(1)
                        cols.append([(-1.0 / (mono + 1), u[..., c] ** (mono + 1), a)])
                        kinds.append("conservative")
                        continue
                    beta = tuple(v // 2 for v in a)
                    gam = tuple(v - b for v, b in zip(a, beta))
                    pieces = []
                    for delta in np.ndindex(*[b + 1 for b in beta]):
                        cb = float(np.prod([comb(b, e) for b, e in zip(beta, delta)]))
                        g = du(fv[..., j], tuple(delta), ("f", j)) * du(u[..., c], gam, ("u", c))
                        rest = tuple(b - e for b, e in zip(beta, delta))
                        pieces.append(((-1.0) ** sum(beta) * cb, g, rest))
                    cols.append(pieces)
                    kinds.append("weak" if not any(gam) else "semi-weak")
        return cols, kinds

    def weak_rows(self, u, t, grid: Grid):
        """(Θ_w (K, P), y_w (K, D), info) for one trajectory u (T, *space, D) sampled at t."""
        u = as_field(u, grid, "u")
        t = np.asarray(t, dtype=np.float64)
        if t.shape != (u.shape[0],) or np.any(np.diff(t) <= 0):
            raise ValueError("t must be strictly increasing with one time per sample")
        st = self._strong
        orders = [1] + [max([a[k] for a in st.derivatives(grid.ndim)] or [0])
                        for k in range(grid.ndim)]
        if self.p < max(orders):
            raise ValueError(f"p={self.p} is below the derivative order {max(orders)} moved onto "
                             "the test function; boundary terms would not vanish (use p >= "
                             f"{max(orders)})")
        shape = u.shape[:-1]
        wins = self.windows(shape)
        coords = [t] + list(grid.coords)
        cols, kinds = self._pieces(u, grid)
        vec_cache, degrees = {}, {}

        def vec(k, ax, m):
            key = (k, ax, m)
            if key not in vec_cache:
                lo, hi = wins[k][ax]
                vec_cache[key], degrees[key] = _scaled(coords[ax][lo:hi], self.p, m)
            return vec_cache[key]

        def integrate(g, tm, beta):
            out = np.empty(len(wins))
            ms = (tm,) + tuple(beta)
            for k, win in enumerate(wins):
                r = g[tuple(slice(lo, hi) for lo, hi in win)]
                for ax in range(len(win)):
                    r = np.tensordot(vec(k, ax, ms[ax]), r, axes=([0], [0]))
                out[k] = r
            return out

        theta = np.zeros((len(wins), len(cols)))
        for j, pieces in enumerate(cols):
            for c, g, beta in pieces:
                theta[:, j] += c * integrate(g, 0, beta)
        zero = (0,) * grid.ndim
        y = np.stack([-integrate(u[..., c], 1, zero) for c in range(u.shape[-1])], axis=1)
        ks = list(degrees.values())
        quad = {"n_vectors": len(ks), "min_K": min(k for k, _ in ks),
                "n_capped": sum(k < kmax for k, kmax in ks),
                "n_trapezoid": sum(k < 0 for k, _ in ks)}
        if quad["n_trapezoid"]:
            import warnings
            warnings.warn(f"{quad['n_trapezoid']} of {len(ks)} weak quadrature vectors fell back "
                          f"to plain trapezoid (moment correction would amplify the weights > "
                          f"{GROWTH:g}x); consider a smaller p or larger windows", UserWarning,
                          stacklevel=3)
        info = {"n_windows": len(wins), "window_points": list(self.window_sizes(shape)),
                "windows": [[list(w) for w in win] for win in wins],
                "window_extent": [[float(coords[ax][hi - 1] - coords[ax][lo])
                                   for ax, (lo, hi) in enumerate(win)] for win in wins],
                "p": self.p, "seed": self.seed,
                "test_function": "separable (1 - s^2)^p per axis on [-1, 1]",
                "quadrature": "moment-corrected composite trapezoid per axis (exact to Legendre degree "
                              "K <= min((n-1)//2, 2p+1), capped so ||w|| <= 4 ||w_trapezoid||), "
                              "tensor product",
                "quadrature_degrees": quad,
                "term_forms": kinds}
        return theta, y, info

    def params(self) -> dict:
        return {"type": "weak_pde", **{k: v for k, v in self._strong.params().items()
                                       if k != "type"},
                "n_windows": self.n_windows,
                "window": None if self.window is None else
                (int(self.window) if np.ndim(self.window) == 0 else list(self.window)),
                "p": self.p, "seed": self.seed}

    replace = replace


def _monomial_power(term, c):
    """a if the function-library term is the monomial u_c^a (exponent tuple), else None."""
    if not (isinstance(term, tuple) and term and
            all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in term)):
        return None
    if any(v for i, v in enumerate(term) if i != c):
        return None
    return int(term[c])
