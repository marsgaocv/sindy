"""Finite differences: weights, convergence order, boundaries, validation (plan §6.4)."""
import numpy as np
import pytest

import sindy
from sindy.differentiation import finite_difference, fornberg_weights

cap = pytest.mark.cap


@cap("DIF-03")
def test_fornberg_known_weights():
    np.testing.assert_allclose(fornberg_weights([-1, 0, 1], 1), [-0.5, 0, 0.5], atol=1e-15)
    np.testing.assert_allclose(fornberg_weights([-1, 0, 1], 2), [1, -2, 1], atol=1e-15)
    np.testing.assert_allclose(fornberg_weights([0, 1, 2], 1), [-1.5, 2, -0.5], atol=1e-15)
    np.testing.assert_allclose(fornberg_weights([-2, -1, 0, 1, 2], 1),
                               [1 / 12, -2 / 3, 0, 2 / 3, -1 / 12], atol=1e-15)


COMBOS = [(d, o) for d in (1, 2, 3) for o in (1, 2, 3, 4) if not (d % 2 == 0 and o % 2 == 1)]


@cap("DIF-03", "DIF-07")
@pytest.mark.parametrize("d,order", COMBOS)
@pytest.mark.parametrize("boundary", ["one_sided", "drop"])
def test_convergence_order(d, order, boundary):
    """Error falls as h**order on a smooth function, interior and boundary rows alike."""
    errs = []
    for n in (41, 81, 161):
        t = np.linspace(0.0, 1.0, n)
        h = t[1] - t[0]
        x = np.stack([np.sin(2 * t + 0.3), np.exp(0.7 * t)], axis=1)
        exact = np.stack([2 ** d * np.sin(2 * t + 0.3 + d * np.pi / 2), 0.7 ** d * np.exp(0.7 * t)], 1)
        dx = finite_difference(x, h, order=order, d=d, boundary=boundary)
        ok = np.all(np.isfinite(dx), axis=1)
        if boundary == "one_sided":
            assert ok.all()
        errs.append(np.max(np.abs(dx[ok] - exact[ok])))
    rates = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(rates > order - 0.35), (rates, errs)


@cap("DIF-03")
@pytest.mark.parametrize("d,order", COMBOS)
def test_exact_on_polynomials(d, order):
    """Stencils reproduce derivatives of polynomials of degree <= stencil accuracy exactly."""
    t = 0.1 * np.arange(30)
    deg = d + order - 1
    x = (1.3 * t ** deg + t ** d)[:, None]
    exact = 1.3 * np.prod(range(deg - d + 1, deg + 1)) * t ** (deg - d) + np.prod(range(1, d + 1))
    np.testing.assert_allclose(finite_difference(x, 0.1, order, d)[:, 0], exact,
                               rtol=1e-8, atol=1e-7 * np.max(np.abs(exact)))


@cap("DIF-03")
def test_even_derivative_odd_order_refused():
    """PySINDy silently delivers order-1 here (upstream LD-C18)."""
    with pytest.raises(ValueError, match="order=4"):
        sindy.FiniteDifference(order=3, d=2)


@cap("DIF-07", "DAT-08")
def test_drop_boundary_rows_are_nan_and_counted():
    t = np.arange(20) * 0.1
    x = np.stack([t, t ** 2], 1)
    dx = finite_difference(x, 0.1, order=2, boundary="drop")
    assert np.isnan(dx[0]).all() and np.isnan(dx[-1]).all() and np.isfinite(dx[1:-1]).all()
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.0),
                    sindy.FiniteDifference(boundary="drop")).fit(x, dt=0.1)
    assert m.status.n_dropped == 2 and m.status.n_samples == 18


@cap("DIF-01", "DIF-02", "DIF-06", "C1", "C4")
def test_standalone_and_input_not_mutated():
    x = np.cumsum(np.ones((10, 2)), axis=0)
    before = x.copy()
    fd = sindy.FiniteDifference()
    dx = fd(x, 1.0)
    np.testing.assert_allclose(dx, 1.0)
    np.testing.assert_array_equal(x, before)
    dx2, used = fd.apply(x, 1.0)
    np.testing.assert_array_equal(dx, dx2)
    np.testing.assert_array_equal(used, x)
    assert fd.params() == {"type": "finite_difference", "order": 2, "d": 1, "boundary": "one_sided"}
    with pytest.raises(Exception):
        fd.order = 4  # immutable configuration


@cap("DAT-02")
@pytest.mark.parametrize("dt", [0.1, np.float32(0.1), np.float64(0.1), 1, np.int64(1)])
def test_scalar_dt_types(dt):
    """np.float32 / np.int64 dt raise TypeError in PySINDy 2.1.0 (upstream CA-5.8)."""
    x = np.arange(12.0).reshape(6, 2)
    out = finite_difference(x, dt)
    np.testing.assert_allclose(out, 2.0 / float(dt), rtol=1e-6)  # columns step by 2


@cap("DAT-02", "C1")
@pytest.mark.parametrize("bad", [0, -0.1, np.inf, np.nan, True, "0.1"])
def test_bad_dt(bad):
    with pytest.raises((ValueError, TypeError)):
        finite_difference(np.ones((5, 1)), bad)


@cap("DIF-03", "C1")
def test_too_few_samples():
    with pytest.raises(ValueError, match="at least"):
        finite_difference(np.ones((2, 1)), 0.1, order=2)


@cap("DIF-09", "DAT-07", "C1")
def test_smoothed_fd_smooths_along_time_and_reports_state():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2 * np.pi, 200)
    clean = np.stack([np.sin(t), np.cos(t)], 1)
    noisy = clean + 0.01 * rng.standard_normal(clean.shape)
    sfd = sindy.SmoothedFiniteDifference()
    dx, used = sfd.apply(noisy, t[1] - t[0])
    raw = sindy.FiniteDifference()(noisy, t[1] - t[0])
    exact = np.stack([np.cos(t), -np.sin(t)], 1)
    assert np.sqrt(np.mean((dx - exact) ** 2)) < 0.3 * np.sqrt(np.mean((raw - exact) ** 2))
    assert np.sqrt(np.mean((used - clean) ** 2)) < np.sqrt(np.mean((noisy - clean) ** 2))
    _, used_raw = sfd.replace(regress_on_smoothed=False).apply(noisy, t[1] - t[0])
    np.testing.assert_array_equal(used_raw, noisy)


@cap("DIF-09")
def test_smoothed_fd_custom_smoother_and_window_error():
    x = np.random.default_rng(1).standard_normal((30, 2))
    sfd = sindy.SmoothedFiniteDifference(smoother=lambda a: a * 0 + a.mean(axis=0))
    dx, used = sfd.apply(x, 0.1)
    np.testing.assert_allclose(dx, 0.0, atol=1e-12)
    with pytest.raises(ValueError, match="window_length"):
        sindy.SmoothedFiniteDifference(window_length=51).apply(x, 0.1)
