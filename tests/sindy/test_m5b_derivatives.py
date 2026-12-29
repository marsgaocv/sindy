"""M5b: grid metadata, field layout and spatial derivatives (DAT-09, DIF-08, DIF-10, PR-04).

Manufactured fields with analytic derivatives: convergence orders under refinement, periodic
and non-periodic boundaries, non-uniform coordinates, axis permutations and the spectral
derivative. Tiny grids only (quick suite)."""
import numpy as np
import pytest

import sindy
from sindy.pde import Grid, as_field, derivative_along, partial, to_canonical

cap = pytest.mark.cap


def periodic_grid(n, L=2 * np.pi):
    return Grid(np.arange(n) * L / n, periodic=True)


def esin(x):
    """exp(sin x) and its first two derivatives (smooth, periodic, all Fourier modes)."""
    f = np.exp(np.sin(x))
    return f, np.cos(x) * f, (np.cos(x) ** 2 - np.sin(x)) * f


def rates(errs):
    return -np.diff(np.log2(errs))


# ------------------------------------------------------------------ grid and layout (DAT-09)
@cap("DAT-09", "PR-04", "C1")
def test_grid_validation_and_metadata():
    g = Grid(np.linspace(0, 1, 5), np.arange(4) * 0.5, periodic=(False, True))
    assert g.ndim == 2 and g.shape == (5, 4) and g.names == ("x", "y")
    assert g.spacing == (0.25, 0.5) and g.period(1) == 2.0
    assert np.isclose(g.axis_weights(0).sum(), 1.0) and np.isclose(g.axis_weights(1).sum(), 2.0)
    assert np.isclose(g.cell_weights().sum(), 2.0) and g.cell_weights().shape == (5, 4)
    with pytest.raises(ValueError, match="strictly increasing"):
        Grid(np.array([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="periodic but not uniformly"):
        Grid(np.array([0.0, 0.1, 0.3]), periodic=True)
    with pytest.raises(ValueError, match="rectilinear"):
        Grid(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="other than 't'"):
        Grid(np.arange(3.0), names=["t"])
    with pytest.raises(ValueError, match="periodic has"):
        Grid(np.arange(3.0), np.arange(3.0), periodic=[True])
    u = Grid.uniform((8, 6), (0.1, 0.2), periodic=True, origin=(-1, 0))
    assert u.coords[0][0] == -1 and np.isclose(u.period(1), 1.2)
    assert u.transpose(("y", "x")).shape == (6, 8) and u.transpose([1, 0]).names == ("y", "x")


@cap("DAT-09", "PR-04", "C1")
def test_field_layout_errors_are_actionable():
    g = periodic_grid(16)
    with pytest.raises(ValueError, match=r"missing the channel axis.*\[\.\.\., None\]"):
        as_field(np.zeros((5, 16)), g)
    with pytest.raises(ValueError, match="time and space axes look swapped.*to_canonical"):
        as_field(np.zeros((16, 5, 1)), g)
    with pytest.raises(ValueError, match="spatial shape"):
        as_field(np.zeros((5, 15, 1)), g)
    with pytest.raises(ValueError, match="has 5 axes"):
        as_field(np.zeros((2, 3, 5, 16, 1)), g)
    with pytest.raises(ValueError, match="non-finite"):
        as_field(np.full((5, 16, 1), np.nan), g)
    with pytest.raises(TypeError, match="complex"):
        as_field(np.zeros((5, 16, 1), complex), g)


@cap("DAT-09")
def test_to_canonical_reorders_named_axes():
    a = np.random.default_rng(0).standard_normal((7, 5, 2))       # (X, T, D) PySINDy layout
    assert np.array_equal(to_canonical(a, "xtc"), np.swapaxes(a, 0, 1))
    b = np.random.default_rng(1).standard_normal((3, 4, 5, 6))    # (Y, X, T, B), no channel axis
    c = to_canonical(b, "yxtb")
    assert c.shape == (6, 5, 4, 3, 1) and c[2, 1, 3, 0, 0] == b[0, 3, 1, 2]
    for bad in ("xtt", "xc", "ytc", "xqc"):
        with pytest.raises(ValueError):
            to_canonical(np.zeros((2, 2, 2)) if len(bad) == 3 else np.zeros((2, 2)), bad)


@cap("DAT-09", "C1")
def test_three_d_array_without_grid_is_still_an_ode_batch():
    """Shape alone never makes data spatial: (B, T, D) stays a batch of ODE trajectories."""
    t = np.linspace(0, 1, 30)
    x = np.stack([np.exp(-t)[:, None] * c for c in (1.0, 2.0, 3.0)])     # (3, 30, 1)
    m = sindy.SINDy(sindy.Polynomial(1)).fit(x, dt=t[1] - t[0])
    m2 = sindy.SINDy(sindy.Polynomial(1)).fit(list(x), dt=t[1] - t[0])
    assert m.grid is None and np.array_equal(m.coefficients(), m2.coefficients())
    with pytest.raises(ValueError, match="needs PDE field data.*grid="):
        sindy.SINDy(sindy.PDELibrary()).fit(x, dt=0.1)


# ------------------------------------------------------------------ periodic FD (DIF-08)
@cap("DIF-08")
@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize("d", [1, 2])
def test_periodic_fd_convergence_order(order, d):
    errs = []
    for n in (16, 32, 64):
        g = periodic_grid(n)
        f, *ders = esin(g.coords[0])
        num = derivative_along(f, g, "x", d, order=order, array_axis=0)
        errs.append(np.max(np.abs(num - ders[d - 1])))
    r = rates(errs)
    assert r[-1] > order - 0.3, (errs, r)


@cap("DIF-08")
def test_periodic_fd_wraps_and_refuses_odd_order():
    g = periodic_grid(12)
    f = np.sin(g.coords[0])
    num = derivative_along(f, g, 0, 1, order=2, array_axis=0)
    h = g.spacing[0]
    assert np.isclose(num[0], (f[1] - f[-1]) / (2 * h))           # stencil wraps the period
    assert np.isclose(num[-1], (f[0] - f[-2]) / (2 * h))
    with pytest.raises(ValueError, match="even accuracy orders"):
        derivative_along(f, g, 0, 1, order=3, array_axis=0)
    with pytest.raises(ValueError, match="needs at least"):
        derivative_along(f[:3], periodic_grid(3), 0, 2, order=6, array_axis=0)


# ------------------------------------------------------------------ non-periodic FD (DIF-03 in space)
@cap("DIF-08", "PDE-04")
@pytest.mark.parametrize("order,d", [(2, 1), (4, 1), (2, 2), (4, 2)])
def test_nonperiodic_fd_convergence_including_boundaries(order, d):
    errs = []
    for n in (21, 41, 81):
        x = np.linspace(0.0, 2.0, n)
        g = Grid(x)
        f = np.exp(0.7 * x) * np.sin(3 * x)
        exact = [np.exp(0.7 * x) * (0.7 * np.sin(3 * x) + 3 * np.cos(3 * x)),
                 np.exp(0.7 * x) * ((0.49 - 9) * np.sin(3 * x) + 4.2 * np.cos(3 * x))][d - 1]
        errs.append(np.max(np.abs(derivative_along(f, g, 0, d, order=order, array_axis=0) - exact)))
    assert rates(errs)[-1] > order - 0.5, (errs, rates(errs))


@cap("DIF-08")
def test_nonuniform_coordinates_use_actual_offsets():
    errs = []
    for n in (21, 41, 81):
        s = np.linspace(0, 1, n)
        x = s + 0.2 * s * (1 - s)                                  # smooth stretched grid
        g = Grid(x)
        assert g.spacing == (None,)
        errs.append(np.max(np.abs(derivative_along(np.sin(4 * x), g, 0, 1, order=2,
                                                   array_axis=0) - 4 * np.cos(4 * x))))
    assert rates(errs)[-1] > 1.7, errs
    with pytest.raises(ValueError, match="periodic but not uniformly"):
        Grid(x, periodic=True)


# ------------------------------------------------------------------ spectral (DIF-10)
@cap("DIF-10")
def test_spectral_derivative_is_exact_to_roundoff_and_refuses_nonperiodic():
    g = periodic_grid(64)
    f, f1, f2 = esin(g.coords[0])
    assert np.max(np.abs(derivative_along(f, g, 0, 1, "spectral", array_axis=0) - f1)) < 1e-12
    assert np.max(np.abs(derivative_along(f, g, 0, 2, "spectral", array_axis=0) - f2)) < 1e-11
    # odd derivative of the Nyquist mode is dropped (real output)
    nyq = np.cos(32 * g.coords[0])
    assert np.max(np.abs(derivative_along(nyq, g, 0, 1, "spectral", array_axis=0))) < 1e-10
    with pytest.raises(ValueError, match="spectral derivatives need a periodic axis"):
        derivative_along(f, Grid(np.linspace(0, 1, 64)), 0, 1, "spectral", array_axis=0)
    with pytest.raises(ValueError, match="method must be"):
        derivative_along(f, g, 0, 1, "chebyshev", array_axis=0)


# ------------------------------------------------------------------ multi-d, axes, permutations
def field_2d(nx, ny, nt=3, periodic=True):
    Lx, Ly = 2 * np.pi, 4 * np.pi
    if periodic:
        x, y = np.arange(nx) * Lx / nx, np.arange(ny) * Ly / ny
    else:
        x, y = np.linspace(0, Lx, nx), np.linspace(0, Ly, ny)
    g = Grid(x, y, periodic=periodic)
    t = np.linspace(0, 0.2, nt)
    T, X, Y = np.meshgrid(t, x, y, indexing="ij")
    u = np.exp(-T) * np.sin(X) * np.cos(0.5 * Y)
    exact = {(1, 0): np.exp(-T) * np.cos(X) * np.cos(0.5 * Y),
             (0, 1): -0.5 * np.exp(-T) * np.sin(X) * np.sin(0.5 * Y),
             (1, 1): -0.5 * np.exp(-T) * np.cos(X) * np.sin(0.5 * Y),
             (0, 2): -0.25 * u, (2, 0): -u}
    return g, u[..., None], {k: v[..., None] for k, v in exact.items()}


@cap("DIF-08", "DIF-10", "PDE-06")
@pytest.mark.parametrize("method,tol", [("spectral", 1e-11), ("finite_difference", 2e-2)])
def test_mixed_and_anisotropic_2d_derivatives(method, tol):
    g, u, exact = field_2d(32, 24)
    for a, ex in exact.items():
        assert np.max(np.abs(partial(u, g, a, method, order=4) - ex)) < tol, a


@cap("DAT-09", "PDE-06")
@pytest.mark.parametrize("periodic", [True, False])
def test_axis_permutation_permutes_derivatives_exactly(periodic):
    g, u, _ = field_2d(20, 14, periodic=periodic)
    ut = np.transpose(u, (0, 2, 1, 3))                             # (T, Y, X, D)
    gt = g.transpose(("y", "x"))
    for axis in ("x", "y"):
        a = derivative_along(u, g, axis, 2, order=4)
        b = derivative_along(ut, gt, axis, 2, order=4)
        assert np.allclose(np.transpose(b, (0, 2, 1, 3)), a, rtol=0, atol=1e-13)
    lib = sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), 2)
    th = lib.transform_field(u, g)
    tht = lib.transform_field(ut, gt)
    # same terms, renamed by axis: u_x in the original is u_x in the transposed grid
    n0, n1 = lib.names(["u"], g.names), lib.names(["u"], gt.names)
    for j, name in enumerate(n0):
        k = n1.index(name) if name in n1 else n1.index(name.replace("xy", "yx"))
        assert np.allclose(np.transpose(tht[..., k], (0, 2, 1)), th[..., j], atol=1e-12), name


@cap("PDE-06")
def test_three_d_grid_derivative():
    n = (10, 8, 6)
    L = (2 * np.pi, 2 * np.pi, 4 * np.pi)
    g = Grid(*[np.arange(k) * l / k for k, l in zip(n, L)], periodic=True)
    X, Y, Z = np.meshgrid(*g.coords, indexing="ij")
    u = (np.sin(X) * np.cos(Y) * np.sin(0.5 * Z))[None, ..., None]
    uz = (0.5 * np.sin(X) * np.cos(Y) * np.cos(0.5 * Z))[None, ..., None]
    assert np.max(np.abs(derivative_along(u, g, "z", 1, "spectral") - uz)) < 1e-12
    assert g.names == ("x", "y", "z")
