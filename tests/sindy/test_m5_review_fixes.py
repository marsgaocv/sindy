"""Regression tests for the M5 independent review findings (research/upstream/reviews/M5.md)."""
import warnings

import numpy as np
import pytest
from scipy.integrate import quad

import sindy
from sindy.pde import Grid
from sindy.weak import WeakPDELibrary, axis_vector, bump

cap = pytest.mark.cap


def heat_2d(nt=101, nx=64, ny=48, a=0.3, b=0.05):
    """Exact anisotropic heat solution u_t = a u_xx + b u_yy (8 random Fourier modes, periodic;
    enough modes that u, u_xx, u_yy are not collinear)."""
    Lx, Ly = 2 * np.pi, 40.0
    x, y = np.arange(nx) * Lx / nx, np.arange(ny) * Ly / ny
    t = np.linspace(0, 2, nt)
    T, X, Y = np.meshgrid(t, x, y, indexing="ij")
    rng = np.random.default_rng(0)
    u = np.zeros_like(T)
    for _ in range(8):
        kx, ky = rng.integers(0, 4), 2 * np.pi * rng.integers(0, 5) / Ly
        ph = rng.uniform(0, 6, 2)
        u += rng.normal() * np.exp(-(a * kx ** 2 + b * ky ** 2) * T) * \
            np.cos(kx * X + ph[0]) * np.cos(ky * Y + ph[1])
    return Grid(x, y, periodic=True), t, u[..., None]


@cap("PDE-08", "PDE-M2")
@pytest.mark.parametrize("m", [0, 1, 2])
@pytest.mark.parametrize("n", [9, 11, 21])
def test_r1_short_window_quadrature_is_accurate(n, m):
    """M5-R1: on a short window (default 2p+1 = 9 points) the trapezoid rule gave O(1) error
    for ∫u ∂²ψ; the moment-corrected rule must be accurate to well below 1e-3."""
    p, W = 4, 0.314
    c = np.linspace(1.0, 1.0 + W, n)
    ref = quad(lambda x: np.sin(x) * bump((2 * x - (2 + W)) / W, p, m) * (2 / W) ** m,
               c[0], c[-1], epsabs=1e-15, epsrel=1e-13, limit=200)[0]
    got = np.sum(axis_vector(c, p, m) * np.sin(c))
    assert abs(got - ref) <= 1e-5 * abs(ref), (got, ref)


@cap("PDE-08")
def test_r1_moments_exact_and_weights_not_amplified():
    """Exact low-order moments (∫ ∂^m ψ = 0 for m >= 1) and, on uniform grids, weight norms
    within a few percent of plain trapezoid (no noise amplification)."""
    from sindy.weak import trapezoid_weights
    for n in (9, 10, 21, 101):
        c = np.linspace(0.0, 1.0, n)
        for m in (1, 2):
            w = axis_vector(c, 4, m)
            assert abs(w.sum()) < 1e-11 * np.abs(w).sum()
            s = 2 * c - 1
            tr = trapezoid_weights(c) * bump(s, 4, m) * 2.0 ** m
            assert np.linalg.norm(w) <= 1.15 * np.linalg.norm(tr)


@cap("PDE-08", "PDE-09")
def test_r1_default_windows_recover_clean_2d_heat():
    """M5-R1 end to end: default windows on a 64 x 48 grid gave a spurious u term (0.10)."""
    g, t, u = heat_2d()
    lib = sindy.WeakPDELibrary(sindy.Polynomial(1, include_bias=False), derivative_order=2,
                               n_windows=200, seed=1)
    assert lib.window_sizes(u.shape[:-1]) == (11, 9, 9)        # the default path
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=1e-3, alpha=0.0),
                    sindy.FiniteDifference(order=4)).fit(u, t=t, grid=g)
    names = np.array(m.term_names)
    assert set(names[m.support()[:, 0]]) == {"u_xx", "u_yy"}
    c = dict(zip(names, m.coefficients()[:, 0]))
    assert abs(c["u_xx"] - 0.3) < 1e-4 and abs(c["u_yy"] - 0.05) < 1e-4


@cap("PDE-08")
def test_r1_default_windows_exact_equation_residual():
    g, t, u = heat_2d()
    lib = WeakPDELibrary(sindy.Polynomial(1, include_bias=False), 2, n_windows=100, seed=0)
    th, y, _ = lib.weak_rows(u, t, g)
    names = lib.names(["u"], ("x", "y"))
    xi = np.zeros(len(names))
    xi[names.index("u_xx")], xi[names.index("u_yy")] = 0.3, 0.05
    assert np.linalg.norm(th @ xi - y[:, 0]) < 1e-5 * np.linalg.norm(y)   # was 1.38


@cap("PDE-08", "UTL-11")
def test_r1_compat_default_matches_upstream_on_1d_heat():
    """Same call as PySINDy 2.1.0 (which gives (x0)' = 0.300 x0_11); compat gave 0.637 x0 +
    0.312 x0_11 before the fix."""
    from sindy.compat import pysindy as ps
    x, t = np.linspace(0, np.pi, 81), np.linspace(0, 2, 101)
    X, T = np.meshgrid(x, t, indexing="ij")
    U = (np.exp(-0.3 * T) * np.sin(X) + 0.4 * np.exp(-1.2 * T) * np.sin(2 * X))[..., None]
    lib = ps.WeakPDELibrary(function_library=ps.PolynomialLibrary(1, include_bias=False),
                            derivative_order=2, spatiotemporal_grid=np.stack([X, T], -1),
                            include_interaction=False, K=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = ps.SINDy(feature_library=lib, optimizer=ps.STLSQ(threshold=1e-3, alpha=0))
        m.fit(U, t=t)
    coef = np.ravel(m.coefficients())
    names = m.get_feature_names()
    assert dict((n, round(float(c), 4)) for n, c in zip(names, coef) if c) == {"x0_11": 0.3}


@cap("PDE-08")
@pytest.mark.parametrize("w", [3, 5, 8])
def test_r5_windows_below_2p_plus_1_are_refused(w):
    """M5-R5: window 3 gave an identically zero target; windows < 2p+1 points are an error."""
    with pytest.raises(ValueError, match="2p\\+1 = 9"):
        WeakPDELibrary(window=w).window_sizes((50, 50))
    assert WeakPDELibrary(window=5, p=2).window_sizes((50, 50)) == (5, 5)


# ------------------------------------------------------------------ M5-R3, M5-R4 (constraints)
def _csr3_problem():
    rng = np.random.default_rng(0)
    n, p, d = 200, 6, 2
    th = rng.normal(size=(n, p))
    xi = np.zeros((p, d))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    y = th @ xi + 1e-3 * rng.normal(size=(n, d))
    c = np.zeros((2, p * d))
    c[0, 0], c[0, 2], c[1, 3] = 1, 1, 1           # xi[0,0] + xi[1,0] = 0, xi[1,1] = 2
    return rng, th, y, c, np.array([0.0, 2.0])


@cap("OPT-17")
def test_r3_nearly_inconsistent_constraints_warn_and_fail():
    """M5-R3: a third row = row 0 + 1e-13 noise with an inconsistent rhs passed the rank test;
    the fit returned |Ξ| ~ 7e12 with residual 1e-3 and state max_iter, silently."""
    from sindy.optimizers import ConstrainedSR3
    rng, th, y, c, d = _csr3_problem()
    c3 = np.vstack([c, c[0] + 1e-13 * rng.normal(size=c.shape[1])])
    with pytest.warns(UserWarning, match="nearly dependent"):
        r = ConstrainedSR3(constraint_lhs=c3, constraint_rhs=np.r_[d, 1.0], lam=1e-4,
                           max_iter=50).fit(th, y)
    assert r.status.state == "failed" and not r.status.ok
    assert "FAILED" in r.status.message and "nearly dependent" in r.status.message   # R2-3
    assert r.status.constraint_residual > 1e-6


@cap("OPT-17")
def test_r3_well_posed_constraints_unchanged():
    from sindy.optimizers import ConstrainedSR3
    _, th, y, c, d = _csr3_problem()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r = ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, lam=1e-4, max_iter=200).fit(th, y)
    assert r.status.state != "failed" and r.status.constraint_residual < 1e-12


@cap("ENS-01", "OPT-17")
def test_r4_ensemble_reports_constraint_residual_of_aggregate():
    """M5-R4: the median of constrained members violates linear constraints (the mean keeps
    them); the ensemble now reports the aggregate's residual and warns."""
    from sindy.ensemble import Ensemble
    from sindy.optimizers import ConstrainedSR3
    rng = np.random.default_rng(0)
    th = rng.normal(size=(100, 4))
    y = th @ np.array([[1.0], [0.5], [0.0], [0.2]]) + 0.3 * rng.normal(size=(100, 1))
    base = ConstrainedSR3(constraint_lhs=np.array([[1.0, 1.0, 1.0, 0.0]]),
                          constraint_rhs=np.array([1.5]), lam=1e-3, regularizer="l1")
    with pytest.warns(UserWarning, match="aggregator='mean'"):
        med = Ensemble(base, n_models=21, seed=0).fit(th, y)
    assert med.status.constraint_residual > 1e-4
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        mean = Ensemble(base, n_models=21, seed=0, aggregator="mean").fit(th, y)
    assert mean.status.constraint_residual < 1e-12


@cap("PDE-08", "UTL-11")
def test_r5_compat_small_h_xt_is_widened_with_a_warning():
    """Upstream test_1D_weak_pdes: 10 x 10 grid, H_xt=2 (5 points), derivative_order=4 (p=4).
    Upstream accepts it (it interpolates inside each subdomain); compat widens to 2p+1 = 9."""
    from sindy.compat import pysindy as ps
    n = 10
    t = np.linspace(0, 10, n)
    X, T = np.meshgrid(np.linspace(0, 10, n), t, indexing="ij")
    lib = None
    with pytest.warns(UserWarning, match="widened to \\[9, 9\\]"):
        lib = ps.WeakPDELibrary(function_library=ps.PolynomialLibrary(degree=2, include_bias=False),
                                derivative_order=4, spatiotemporal_grid=np.stack([X, T], -1),
                                H_xt=2, include_bias=True)
    assert lib.native.window == (9, 9)
    u = np.random.default_rng(0).normal(size=(n, n, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ps.SINDy(feature_library=lib).fit(u, t=t)


# ------------------------------------------------------------------ re-review N-1..N-3
@cap("PDE-08", "PDE-M2")
@pytest.mark.parametrize("p", [12, 16, 20, 24])
def test_n1_large_p_weights_stable_and_moments_exact(p):
    """N-1: power-basis moments lost precision as p grew (weights amplified ~1e9x at p = 24)."""
    from sindy.weak import trapezoid_weights
    n = 2 * p + 1 + 40
    c = np.linspace(0.0, 1.0, n)
    s = 2 * c - 1
    for m in (0, 1, 2):
        w = axis_vector(c, p, m)
        tr = trapezoid_weights(c) * bump(s, p, m) * 2.0 ** m
        assert np.linalg.norm(w) <= 1.05 * np.linalg.norm(tr)
        if m:
            assert abs(w.sum()) < 1e-7 * np.abs(w).sum()


@cap("PDE-08")
def test_n1_large_p_exact_heat_residual():
    x, t = np.linspace(0, np.pi, 201), np.linspace(0, 2, 201)
    T, X = np.meshgrid(t, x, indexing="ij")
    U = (np.exp(-0.3 * T) * np.sin(X) + 0.4 * np.exp(-1.2 * T) * np.sin(2 * X))[..., None]
    for p in (8, 24):
        lib = WeakPDELibrary(sindy.Polynomial(1, include_bias=False), 2, n_windows=50,
                             window=(101, 101), p=p, seed=0)
        th, y, _ = lib.weak_rows(U, t, Grid(x))
        names = lib.names(["u"], ("x",))
        xi = np.zeros(len(names))
        xi[names.index("u_xx")] = 0.3
        assert np.linalg.norm(th @ xi - y[:, 0]) < 1e-7 * np.linalg.norm(y)   # was 2.0 at p=24


@cap("PDE-08")
def test_n2_window_weights_are_cached():
    """N-2: weights were recomputed per window (6-17x slower fits); equal windows share them."""
    from sindy.weak import _unit_weights
    x, t = np.linspace(0, 1, 64), np.linspace(0, 1, 50)
    u = np.random.default_rng(0).normal(size=(50, 64, 1))
    _unit_weights.cache_clear()
    WeakPDELibrary(sindy.Polynomial(1, include_bias=False), 2, n_windows=200,
                   window=(11, 13)).weak_rows(u, t, Grid(x))
    info = _unit_weights.cache_info()
    assert info.misses <= 6 and info.hits >= 900       # (axis, derivative order) pairs only


@cap("OPT-17")
@pytest.mark.parametrize("scale", [1e-8, 1e8])
def test_n3_constraint_checks_are_scale_invariant(scale):
    """N-3: orthogonal rows scaled 1e8 vs 1 warned 'nearly dependent' and failed."""
    from sindy.optimizers import ConstrainedSR3
    _, th, y, c, d = _csr3_problem()
    c2, d2 = c.copy(), d.copy()
    c2[0] *= scale
    d2[0] *= scale
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        r = ConstrainedSR3(constraint_lhs=c2, constraint_rhs=d2, lam=1e-4, max_iter=200).fit(th, y)
    assert r.status.state != "failed"
    ref = ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, lam=1e-4, max_iter=200).fit(th, y)
    assert np.allclose(r.coef, ref.coef, rtol=1e-8, atol=1e-10)


@cap("OPT-17")
def test_n3_large_coefficients_homogeneous_constraint_not_failed():
    from sindy.optimizers import ConstrainedSR3
    rng = np.random.default_rng(1)
    th = rng.normal(size=(200, 3))
    xi = np.array([[2e8], [-2e8], [1.0]])
    y = th @ xi
    r = ConstrainedSR3(constraint_lhs=np.array([[1.0, 1.0, 0.0]]), constraint_rhs=np.array([0.0]),
                       lam=1e-12, max_iter=50).fit(th, y)
    assert r.status.state != "failed", r.status.message
