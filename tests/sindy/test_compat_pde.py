"""PySINDy-shaped PDE wrappers in sindy.compat.pysindy (PR-27; DAT-09/10, DIF-08/10, PDE-01..04,
PDE-06..09/11): each wrapper must reproduce the native API on the transposed data exactly (thin
mappings, no numerics of their own), and refuse what the native API lacks. Tiny grids."""
import numpy as np
import pytest

import sindy
from sindy import pde
from sindy.compat import pysindy as ps

from test_m5b_model import burgers

cap = pytest.mark.cap
RNG = np.random.default_rng(0)


@cap("DAT-09", "PR-27")
@pytest.mark.parametrize("axis", [0, 1, -2, -1])
def test_fd_along_any_axis_equals_per_slice_time_fd(axis):
    x = RNG.standard_normal((6, 7, 9, 5))
    t = np.cumsum(RNG.uniform(0.5, 1.5, x.shape[axis]))          # irregular times too
    got = ps.FiniteDifference(order=2, d=2, axis=axis)(x, t)
    xm = np.moveaxis(x, axis, 0)
    ref = sindy.differentiation.finite_difference(xm.reshape(xm.shape[0], -1), t=t, order=2, d=2)
    np.testing.assert_array_equal(got, np.moveaxis(ref.reshape(xm.shape), 0, axis))
    fd = ps.FiniteDifference(axis=-2)
    fd(x, 1.0)
    assert fd.axis == -2                                          # never rewritten (upstream does)


@cap("DIF-08", "DIF-10")
def test_periodic_fd_and_spectral_map_onto_native_periodic_grid():
    n, L = 64, 2 * np.pi
    t = np.arange(n) * L / n
    x = np.stack([np.sin(t), np.cos(3 * t)], axis=1)
    grid = pde.Grid.uniform(n, L / n, periodic=True)
    for d in (1, 2, 3):
        np.testing.assert_array_equal(
            ps.FiniteDifference(order=4, d=d, periodic=True)(x, t[1] - t[0]),
            pde.derivative_along(x, grid, 0, d, "finite_difference", 4, array_axis=0))
        sd = ps.SpectralDerivative(d=d)
        np.testing.assert_allclose(sd(x, t), pde.derivative_along(x, pde.Grid(t, periodic=True),
                                                                0, d, "spectral", array_axis=0))
        assert sd.smoothed_x_ is not None
    np.testing.assert_allclose(ps.SpectralDerivative()(x, t)[:, 0], np.cos(t), atol=1e-12)
    with pytest.raises(ValueError):                               # odd order on a periodic axis
        ps.FiniteDifference(order=1, periodic=True)(x, 0.1)
    with pytest.raises(ValueError):                               # non-uniform t
        ps.SpectralDerivative()(x, t ** 1.1)
    # drop_endpoints: periodic has no effect, as upstream
    np.testing.assert_array_equal(ps.FiniteDifference(drop_endpoints=True, periodic=True)(x, 0.1),
                                  ps.FiniteDifference(drop_endpoints=True)(x, 0.1))


@cap("DIF-08", "DIF-10", "PR-27")
def test_periodic_and_spectral_time_differentiation_are_refused_in_sindy():
    x = RNG.standard_normal((20, 2))
    for dm, capid in [(ps.SpectralDerivative(), "DIF-10"),
                      (ps.FiniteDifference(periodic=True), "DIF-08")]:
        with pytest.raises(NotImplementedError, match=capid):
            ps.SINDy(differentiation_method=dm).fit(x, t=0.1)
    with pytest.raises(NotImplementedError, match="DAT-09"):
        ps.SINDy(differentiation_method=ps.FiniteDifference(axis=1)).fit(x, t=0.1)
    with pytest.raises(NotImplementedError, match="DIF-08"):
        ps.SmoothedFiniteDifference(periodic=True)


def _burgers_pysindy():
    grid, t, u = burgers(0.1)
    return grid, t, np.moveaxis(u, 0, -2)            # PySINDy layout (X, T, 1)


@cap("PDE-01", "PDE-02", "PDE-04", "PDE-06", "PDE-07", "DAT-09")
@pytest.mark.parametrize("spectral", [False, True])
def test_pde_library_fit_predict_score_equal_native_on_canonical_data(spectral):
    grid, t, u = _burgers_pysindy()
    x = grid.coords[0]
    kws = {"differentiation_method": ps.SpectralDerivative} if spectral else \
        {"diff_kwargs": {"periodic": True, "order": 4}}
    lib = ps.PDELibrary(function_library=ps.PolynomialLibrary(2, include_bias=False),
                        derivative_order=2, spatial_grid=x, include_bias=True, **kws)
    opt = ps.STLSQ(threshold=0.05, alpha=1e-6)
    m = ps.SINDy(optimizer=opt, feature_library=lib,
                 differentiation_method=ps.FiniteDifference(order=4, axis=-2)).fit(u, t=t)
    nlib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 2, include_bias=True,
                            method="spectral" if spectral else "finite_difference",
                            order=2 if spectral else 4)
    ngrid = pde.Grid(x, periodic=True, names=("1",))
    ref = sindy.SINDy(nlib, sindy.STLSQ(threshold=0.05, alpha=1e-6),
                      sindy.FiniteDifference(order=4)).fit(
        np.moveaxis(u, -2, 0), t=t, grid=ngrid, feature_names=["x0"])
    np.testing.assert_array_equal(m.coefficients(), ref.coefficients().T)
    assert m.get_feature_names() == ["1", "x0", "x0^2", "x0_1", "x0_11", "x0x0_1", "x0^2x0_1",
                                     "x0x0_11", "x0^2x0_11"]
    assert lib.get_feature_names() == m.get_feature_names()
    pred = m.predict(u)
    assert pred.shape == u.shape
    np.testing.assert_array_equal(pred, np.moveaxis(ref.predict_derivative(np.moveaxis(u, -2, 0)),
                                                    0, -2))
    assert m.score(u, t) > 0.99
    coef = dict(zip(m.get_feature_names(), m.coefficients()[0]))
    assert {k for k, v in coef.items() if v} == {"x0_11", "x0x0_1"}
    assert abs(coef["x0_11"] - 0.1) < 5e-3 and abs(coef["x0x0_1"] + 1) < 2e-2
    # library-level transform: (*space, T, P), the native field features transposed
    np.testing.assert_array_equal(lib.transform(u), np.moveaxis(
        nlib.transform_field(np.moveaxis(u, -2, 0), ngrid), 0, -2))


@cap("PDE-06", "DAT-09")
def test_two_dimensional_spatial_grid_and_rectilinear_check():
    x, y = np.linspace(0, 1, 5), np.linspace(0, 2, 6)
    X, Y = np.meshgrid(x, y, indexing="ij")
    g = np.stack([X, Y], axis=-1)
    lib = ps.PDELibrary(function_library=ps.PolynomialLibrary(1, include_bias=False),
                        derivative_order=1, spatial_grid=g)
    u = RNG.standard_normal((5, 6, 7, 1))
    lib.fit(u)
    assert lib.get_feature_names() == ["x0", "x0_2", "x0_1", "x0x0_2", "x0x0_1"]
    ref = sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), 1).transform_field(
        np.moveaxis(u, -2, 0), pde.Grid(x, y))
    np.testing.assert_array_equal(lib.transform(u), np.moveaxis(ref, 0, -2))
    bad = g.copy()
    bad[1, 2, 0] += 0.01                                         # curvilinear
    with pytest.raises(ValueError, match="rectilinear"):
        ps.PDELibrary(derivative_order=1, spatial_grid=bad)


@cap("PDE-01", "PDE-04", "PR-27")
def test_pde_library_validation_and_refusals():
    for kw in [dict(derivative_order=1), dict(spatial_grid=np.arange(5.0)),
               dict(spatial_grid=np.arange(5.0), derivative_order=-1)]:
        with pytest.raises(ValueError):
            ps.PDELibrary(**kw)
    x = np.arange(5.0)
    with pytest.raises(NotImplementedError, match="IMP-04"):
        ps.PDELibrary(derivative_order=1, spatial_grid=x, implicit_terms=True,
                      temporal_grid=x)
    with pytest.raises(NotImplementedError, match="PDE-04"):
        ps.PDELibrary(derivative_order=1, spatial_grid=x,
                      differentiation_method=ps.SmoothedFiniteDifference)
    lib = ps.PDELibrary(derivative_order=1, spatial_grid=x)
    with pytest.raises(NotImplementedError, match="PDE-01"):
        ps.GeneralizedLibrary([ps.PolynomialLibrary(), lib])
    with pytest.raises(NotImplementedError, match="PDE-01"):
        ps.PolynomialLibrary() + lib
    ode = ps.PDELibrary(function_library=ps.PolynomialLibrary(2, include_bias=False),
                        include_bias=True)                       # gridless: function library
    z = RNG.standard_normal((10, 3))
    np.testing.assert_array_equal(ode.fit_transform(z)[:, 1:],
                                  sindy.Polynomial(2, include_bias=False).transform(z))
    assert ode.get_feature_names()[0] == "1" and len(ode.get_feature_names()) == 10


@cap("PDE-08", "PDE-09", "PDE-11", "DAT-09")
def test_weak_library_equals_native_weak_fit_with_mapped_windows():
    grid, t, u = _burgers_pysindy()
    x = grid.coords[0]
    X, T = np.meshgrid(x, t, indexing="ij")
    XT = np.stack([X, T], axis=-1)                                # (*space, t, 2)
    np.random.seed(3)
    lib = ps.WeakPDELibrary(function_library=ps.PolynomialLibrary(2, include_bias=False),
                            derivative_order=2, spatiotemporal_grid=XT, K=60, H_xt=[1.5, 0.45],
                            p=2, diff_kwargs={"periodic": True})
    np.random.seed(3)
    seed = int(np.random.randint(0, 2**31 - 1))
    assert lib.native.seed == seed and lib.native.p == 2
    hx, ht = x[1] - x[0], t[1] - t[0]
    assert lib.native.window == (int(round(0.9 / ht)) + 1, int(round(3.0 / hx)) + 1)
    m = ps.SINDy(optimizer=ps.STLSQ(threshold=0.05, alpha=1e-6), feature_library=lib).fit(u, t=99)
    ref = sindy.SINDy(lib.native, sindy.STLSQ(threshold=0.05, alpha=1e-6)).fit(
        np.moveaxis(u, -2, 0), t=t, grid=lib._grid, feature_names=["x0"])
    np.testing.assert_array_equal(m.coefficients(), ref.coefficients().T)
    th, y, _ = lib.native.weak_rows(np.moveaxis(u, -2, 0), t, lib._grid)
    np.testing.assert_array_equal(lib.fit(u).transform(u), th)
    np.testing.assert_array_equal(lib.convert_u_dot_integral(u), y)
    assert m.predict(u).shape == u.shape                        # pointwise strong form
    assert m.score(u, t) > 0.9
    # upstream validation messages and the p rule
    for kw in [dict(spatiotemporal_grid=t, p=-1), dict(spatiotemporal_grid=t, H_xt=-1),
               dict(spatiotemporal_grid=t, H_xt=11), dict(spatiotemporal_grid=t, K=-1), dict()]:
        with pytest.raises(ValueError):
            ps.WeakPDELibrary(**kw)
    assert ps.WeakPDELibrary(derivative_order=3, spatiotemporal_grid=XT, p=1).native.p == 3
    with pytest.raises(NotImplementedError, match="PDE-08"):    # weak ODE: time-only grid
        ps.SINDy(feature_library=ps.WeakPDELibrary(spatiotemporal_grid=t)).fit(
            RNG.standard_normal((t.size, 1)), t=t)


@cap("DAT-10", "DAT-09")
def test_plain_library_on_gridded_data_is_pooled_pointwise_and_keeps_layout():
    u = RNG.standard_normal((4, 30, 2))                          # (X, T, D)
    m = ps.SINDy(optimizer=ps.STLSQ(threshold=0.0, alpha=1e-6)).fit(u, t=0.1)
    uc = np.moveaxis(u, -2, 0)
    xd = sindy.differentiation.finite_difference(uc.reshape(30, -1), 0.1).reshape(uc.shape)
    th = sindy.Polynomial(2).transform(uc.reshape(-1, 2))
    ref = sindy.STLSQ(threshold=0.0, alpha=1e-6).fit(th, xd.reshape(-1, 2)).coef
    np.testing.assert_allclose(m.coefficients(), ref.T, rtol=1e-10, atol=1e-12)
    assert m.predict(u).shape == u.shape
    with pytest.raises(NotImplementedError):                     # controls with fields
        ps.SINDy().fit(u, t=0.1, u=np.ones((4, 30, 1)))
