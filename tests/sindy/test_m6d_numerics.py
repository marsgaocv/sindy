"""M6d: second M5 re-review findings R2-1 (weak quadrature for large p), R2-2 (byte-bounded
weight cache), R2-3 (unit-independent constraint failure detection), and the compat
WrappedOptimizer around native optimizers and plain linear models (research/upstream/reviews/
M5-rereview-2.md)."""
import warnings
from fractions import Fraction
from math import comb

import numpy as np
import pytest
from numpy.polynomial import Polynomial, legendre

import sindy
from sindy.pde import Grid
from sindy.weak import (GROWTH, WeakPDELibrary, _WeightCache, axis_vector, bump,
                        quadrature_degree, trapezoid_weights)

cap = pytest.mark.cap


# ------------------------------------------------------------------ R2-1
def _exact_bump(s, p, d):
    """∂^d (1 - s²)^p at the points s, in exact rational arithmetic."""
    co = [Fraction(0)] * (2 * p + 1)
    for k in range(p + 1):
        co[2 * k] = Fraction(comb(p, k) * (-1) ** k)
    for _ in range(d):
        co = [i * co[i] for i in range(1, len(co))] or [Fraction(0)]
    out = []
    for x in s:
        acc, X = Fraction(0), Fraction(float(x))
        for c in reversed(co):
            acc = acc * X + c
        out.append(float(acc))
    return np.array(out)


@cap("PDE-M2")
@pytest.mark.parametrize("p,d", [(4, 2), (24, 4), (24, 24), (40, 40), (48, 3), (48, 48),
                                 (10, 15), (6, 12), (3, 7)])
def test_r2_1_bump_derivatives_are_exact_to_rounding(p, d):
    """The power basis lost 9 digits at p = 24 and all of them at p = 48 (relative error 9.5)."""
    s = np.linspace(-1, 1, 41)
    ex = _exact_bump(s, p, d)
    assert np.max(np.abs(bump(s, p, d) - ex)) <= 1e-13 * max(np.max(np.abs(ex)), 1e-300)
    assert np.all(bump(np.array([-1.5, 1.2]), p, d) == 0.0)


@cap("PDE-08", "PDE-M2")
@pytest.mark.parametrize("p", [32, 40, 48, 64])
def test_r2_1_large_p_weights_bounded(p):
    """Re-review R2-1: ratio to trapezoid 6.6 (m=4, p=40), 1.0e4 (m=3, p=48), 533 (m=p=32)."""
    for n in (2 * p + 1, 2 * p + 41):
        c = np.linspace(0.0, 1.0, n)
        s = 2 * c - 1
        for m in (0, 1, 2, 3, 4, p):
            w = axis_vector(c, p, m)
            tr = trapezoid_weights(c) * bump(s, p, m) * 2.0 ** m
            ratio = np.linalg.norm(w) / np.linalg.norm(tr)
            assert ratio <= GROWTH * (1 + 1e-12)
            if m <= 4:
                assert ratio < 1.01                       # low orders keep the full correction
                assert quadrature_degree(c, p, m)[0] == quadrature_degree(c, p, m)[1]
            if 1 <= m < p:
                assert abs(w.sum()) < 1e-12 * np.abs(w).sum()    # ∫ ∂^m ψ = 0


@cap("PDE-08", "PDE-M2")
def test_r2_1_capped_weights_stay_accurate():
    """Capping K for m = p does not lose accuracy on smooth integrands (a reference by
    400-point Gauss-Legendre)."""
    g, gw = legendre.leggauss(400)
    for p, n in ((24, 89), (32, 105), (48, 137)):
        c = np.linspace(-1.0, 1.0, n)
        k, kmax = quadrature_degree(c, p, p)
        assert 0 <= k < kmax
        w = axis_vector(c, p, p)
        tr = trapezoid_weights(c) * bump(c, p, p)
        for f in (lambda x: np.cos(3 * x + 0.2), lambda x: np.exp(0.7 * x)):
            ex = np.sum(gw * f(g) * bump(g, p, p))
            assert abs(np.dot(w, f(c)) - ex) < 1e-10 * np.linalg.norm(tr)


def _m5_reference_weights(c, p, m):
    """The c6deec59 quadrature (power-basis bump, K = min((n-1)//2, 2p+1), normal equations)."""
    poly = Polynomial([1.0, 0.0, -1.0]) ** p
    poly = poly.deriv(m) if m else poly
    a, b = c[0], c[-1]
    s = (2.0 * c - (a + b)) / (b - a)
    w = trapezoid_weights(s) * poly(s)
    K = min((s.size - 1) // 2, 2 * p + 1)
    V = legendre.legvander(s, K).T
    gg, ggw = legendre.leggauss(p + K // 2 + 2)
    mom = legendre.legvander(gg, K).T @ (ggw * poly(gg))
    w = w + V.T @ np.linalg.lstsq(V @ V.T, mom - V @ w, rcond=None)[0]
    return w * (b - a) / 2 * (2.0 / (b - a)) ** m


@cap("PDE-08")
@pytest.mark.parametrize("n", [9, 11, 21, 31, 101])
def test_r2_1_protocol_p4_weights_unchanged(n):
    """The M5b protocol (p = 4, m <= 2) is unchanged to rounding."""
    c = np.linspace(0.3, 0.3 + 0.01 * (n - 1), n)
    for m in (0, 1, 2):
        ref = _m5_reference_weights(c, 4, m)
        assert np.linalg.norm(axis_vector(c, 4, m) - ref) <= 1e-10 * np.linalg.norm(ref)


@cap("PDE-08")
def test_r2_1_exact_heat_residual_large_p():
    """5.6e-9 at p = 24 before (2.0 at bb4190cd); rounding level now, also at p = 32."""
    x, t = np.linspace(0, np.pi, 201), np.linspace(0, 2, 201)
    T, X = np.meshgrid(t, x, indexing="ij")
    U = (np.exp(-0.3 * T) * np.sin(X) + 0.4 * np.exp(-1.2 * T) * np.sin(2 * X))[..., None]
    for p in (24, 32):
        lib = WeakPDELibrary(sindy.Polynomial(1, include_bias=False), 2, n_windows=30,
                             window=(101, 101), p=p, seed=0)
        th, y, info = lib.weak_rows(U, t, Grid(x))
        names = lib.names(["u"], ("x",))
        xi = np.zeros(len(names))
        xi[names.index("u_xx")] = 0.3
        assert np.linalg.norm(th @ xi - y[:, 0]) < 1e-11 * np.linalg.norm(y)
        assert info["quadrature_degrees"]["n_trapezoid"] == 0


# ------------------------------------------------------------------ R2-2
@cap("PDE-08")
def test_r2_2_weight_cache_is_bounded_by_bytes_and_exact():
    """Re-review R2-2: 3000 non-uniform 1001-point windows held 153 MB at module level."""
    rng = np.random.default_rng(0)
    cache = _WeightCache(max_bytes=200_000)
    nodes = [np.r_[-1.0, np.sort(rng.uniform(-1, 1, 499)), 1.0] for _ in range(40)]
    first = [cache(4, 1, s)[0].copy() for s in nodes]
    assert cache.bytes <= cache.max_bytes and cache.cache_info().currsize < len(nodes)
    again = [cache(4, 1, s)[0] for s in nodes[::-1]][::-1]        # evicted ones recomputed
    assert all(np.array_equal(a, b) for a, b in zip(first, again))
    assert cache.cache_info().bytes <= cache.max_bytes
    w, _ = cache(4, 1, nodes[-1])
    with pytest.raises(ValueError):
        w[0] = 1.0                                                 # cached arrays are read-only
    cache.cache_clear()
    assert cache.cache_info() == (0, 0, 0, 0, 200_000)


@cap("PDE-08")
def test_r2_2_module_cache_stays_within_budget_on_irregular_grids():
    from sindy.weak import _unit_weights
    rng = np.random.default_rng(1)
    t = np.sort(np.r_[0.0, rng.uniform(0, 1, 798), 1.0])
    u = rng.normal(size=(800, 16, 1))
    _unit_weights.cache_clear()
    WeakPDELibrary(sindy.Polynomial(1, include_bias=False), 2, n_windows=300,
                   window=(401, 9)).weak_rows(u, t, Grid(np.linspace(0, 1, 16)))
    info = _unit_weights.cache_info()
    assert info.misses >= 300 and info.bytes <= info.max_bytes <= 64 * 2 ** 20


# ------------------------------------------------------------------ R2-3
def _r3(scale, eps=1e-13, rhs3=1.0):
    rng = np.random.default_rng(0)
    n, p, d = 200, 6, 2
    th = rng.normal(size=(n, p))
    xi = np.zeros((p, d))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    y = (th @ xi + 1e-3 * rng.normal(size=(n, d))) * scale
    c = np.zeros((2, p * d))
    c[0, 0], c[0, 2], c[1, 3] = 1, 1, 1
    c3 = np.vstack([c, c[0] + eps * rng.normal(size=c.shape[1])])
    return th, y, c, c3, np.array([0.0, 2.0, rhs3]) * scale


@cap("OPT-17")
@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-10, 1e6])
def test_r2_3_near_inconsistent_constraints_fail_at_every_scale(scale):
    """Re-review R2-3: the R3 case was 'failed' at scale 1 but 'converged' at 1e-6 and 1e-10."""
    from sindy.optimizers import ConstrainedSR3
    th, y, _, c3, d = _r3(scale)
    with pytest.warns(UserWarning, match="nearly dependent"):
        r = ConstrainedSR3(constraint_lhs=c3, constraint_rhs=d, lam=1e-4 * scale ** 2,
                           max_iter=50).fit(th, y)
    assert r.status.state == "failed" and "FAILED" in r.status.message


@cap("OPT-17")
@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-10, 1e8])
def test_r2_3_no_false_positives_at_any_scale(scale):
    from sindy.optimizers import ConstrainedSR3, reorder_constraints
    th, y, c, _, d3 = _r3(scale)
    d = d3[:2]
    lam = 1e-4 * scale ** 2
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fits = [ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, lam=lam).fit(th, y),
                ConstrainedSR3(constraint_lhs=reorder_constraints(c, 6, "target"),
                               constraint_rhs=d, lam=lam, constraint_order="target").fit(th, y),
                ConstrainedSR3(constraint_lhs=np.diag([1e8, 1.0]) @ c,         # rows 1e8 vs 1
                               constraint_rhs=np.array([1e8, 1.0]) * d, lam=lam).fit(th, y),
                ConstrainedSR3(constraint_lhs=1e10 * c[:1], constraint_rhs=np.zeros(1),
                               lam=lam).fit(th, y),                            # homogeneous
                ConstrainedSR3(constraint_lhs=c[:1], constraint_rhs=np.zeros(1), lam=lam,
                               normalize_columns=True).fit(th * [1e-4, 1, 1e3, 1, 1e-2, 1e4], y)]
    assert all(f.status.state != "failed" for f in fits)
    big = ConstrainedSR3(constraint_lhs=c[:1], constraint_rhs=np.zeros(1),
                         lam=lam * 1e20).fit(th, y * 1e10)                     # coefficients 2e10
    assert big.status.state != "failed"


@cap("OPT-17")
@pytest.mark.parametrize("scale", [1.0, 1e4, 1e8])
def test_r2_3_small_constraint_value_is_satisfied(scale):
    """ξ = 1e-12·scale next to coefficients of size 2·scale: the projection on the support of w
    set it to 0 (accepted by a rank test relative to max|d|); the per-row check now moves to
    the larger support."""
    from sindy.optimizers import ConstrainedSR3
    th, y, c, _, d3 = _r3(scale)
    c2 = np.vstack([c, np.eye(12)[5]])
    d = np.r_[d3[:2], 1e-12 * scale]
    r = ConstrainedSR3(constraint_lhs=c2, constraint_rhs=d, lam=1e-4 * scale ** 2).fit(th, y)
    assert r.status.state != "failed"
    assert abs(r.coef.ravel()[5] - d[2]) <= 1e-6 * d[2]


# ------------------------------------------------------------------ compat WrappedOptimizer
class _Dummy:
    def get_params(self, deep=True):
        return {}

    def set_params(self, **kw):
        return self

    def fit(self, x, y):
        assert y.ndim == 1                    # fitted once per target, as MultiOutputRegressor
        self.coef_ = np.ones(x.shape[1])
        self.intercept_ = 0
        return self

    def predict(self, x):
        return x


@cap("OPT-29", "PR-27")
def test_wrapped_optimizer_unwraps_native_compat_optimizers():
    from sindy.compat import pysindy as ps
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 3))
    y = x @ np.array([[1.0, 0.0], [0.0, 2.0], [0.5, 0.0]])
    for opt in (ps.STLSQ(), ps.SR3(), ps.ConstrainedSR3()):
        direct = type(opt)().fit(x, y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = ps.WrappedOptimizer(opt, unbias=False).fit(x, y)
        assert w.coef_.shape == (2, 3) and w.complexity >= 0
        np.testing.assert_allclose(w.coef_, direct.coef_, atol=1e-10)
    w = ps.WrappedOptimizer(ps.STLSQ(threshold=0.3), normalize_columns=True)
    w.fit(x * [1.0, 100.0, 0.01], y)
    np.testing.assert_allclose(w.coef_, [[1.0, 0.0, 50.0], [0.0, 0.02, 0.0]], atol=1e-10)


@cap("OPT-29", "PR-27")
def test_wrapped_optimizer_plain_linear_model_and_errors():
    from sindy.compat import pysindy as ps
    x, y = np.ones((10, 3)), np.ones((10, 2))
    w = ps.WrappedOptimizer(_Dummy(), unbias=False).fit(x, y)
    assert w.coef_.tolist() == [[1.0] * 3] * 2 and w.complexity == 6
    m = ps.SINDy(optimizer=ps.WrappedOptimizer(_Dummy()))
    m.fit(np.cumsum(np.random.default_rng(0).normal(size=(40, 2)), 0), t=0.1)
    assert np.shape(m.coefficients()) == (2, 6)

    class Empty:
        pass

    class NoCoef:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return x

    opt = ps.WrappedOptimizer(Empty())                     # constructing is fine (upstream too)
    with pytest.raises(ps.InvalidParameterError):
        opt.fit(x, y)
    with pytest.raises(AttributeError):
        ps.WrappedOptimizer(NoCoef()).fit(x, y)


@cap("OPT-29", "PR-27")
def test_raw_regressor_in_sindy_is_fitted_jointly():
    from sindy.compat import pysindy as ps

    class Joint:
        def fit(self, x, y):
            assert y.ndim == 2                # one joint fit, as upstream SINDy 2.1.0
            self.coef_ = np.linalg.lstsq(x, y, rcond=None)[0].T
            return self

        def predict(self, x):
            return x @ self.coef_.T

    t = np.arange(0, 2, 0.01)
    x = np.stack([np.exp(-t), np.exp(-2 * t)], axis=1)
    m = ps.SINDy(optimizer=Joint(), feature_library=ps.PolynomialLibrary(1)).fit(x, t=0.01)
    np.testing.assert_allclose(m.coefficients()[:, 1:], [[-1, 0], [0, -2]], atol=1e-3)
