"""M5b: strong PDE library, pointwise pooling and grid-shaped prediction (PDE-01..04,
PDE-06/07, PDE-M4, DAT-10). Exact solutions of linear PDEs give analytic coefficients, signs
and units; tiny grids only."""
import numpy as np
import pytest

import sindy
from sindy.pde import Grid

cap = pytest.mark.cap


def advdiff(nx=48, nt=41, c=0.7, nu=0.15, L=2 * np.pi, T=1.0, modes=((1, 1.0, 0.3), (2, 0.5, 1.1),
                                                                    (3, 0.25, 2.0))):
    """Exact periodic solution of u_t = -c u_x + nu u_xx (sum of decaying travelling modes)."""
    x = np.arange(nx) * L / nx
    t = np.linspace(0, T, nt)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    k0 = 2 * np.pi / L
    u = sum(a * np.exp(-nu * (k * k0) ** 2 * tt) * np.sin(k * k0 * (xx - c * tt) + ph)
            for k, a, ph in modes)
    ut = sum(a * np.exp(-nu * (k * k0) ** 2 * tt) * (-nu * (k * k0) ** 2 * np.sin(k * k0 * (xx - c * tt) + ph)
                                                      - c * k * k0 * np.cos(k * k0 * (xx - c * tt) + ph))
             for k, a, ph in modes)
    return Grid(x, periodic=True), t, u[..., None], ut[..., None]


def coef_of(model, name, out=0, trajectory=None):
    c = model.coefficients() if trajectory is None else model.coefficients()[trajectory]
    return c[model.term_names.index(name), out]


# ------------------------------------------------------------------ term planner (PDE-01/02/03/M4)
@cap("PDE-01", "PDE-02", "PDE-M4", "C2")
def test_term_names_and_order_follow_pysindy_1d():
    lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 3, include_bias=True)
    assert lib.names(["u"], ("x",)) == [
        "1", "u", "u^2", "u_x", "u_xx", "u_xxx",
        "u u_x", "u^2 u_x", "u u_xx", "u^2 u_xx", "u u_xxx", "u^2 u_xxx"]
    terms = lib.terms(1, 1)
    assert terms[0] == ("pde", None, None) and terms[1] == ("pde", (1,), None)
    assert terms[3] == ("pde", None, ((1,), 0)) and terms[6] == ("pde", (1,), ((1,), 0))
    assert len(sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 3,
                                include_interaction=False).names(["u"], "x")) == 5


@cap("PDE-01", "PDE-06")
def test_term_names_2d_two_channels():
    lib = sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), 2)
    names = lib.names(["u", "v"], ("x", "y"))
    # multi-indices in itertools.product order: (0,1), (0,2), (1,0), (1,1), (2,0); channels inner
    assert names[:12] == ["u", "v", "u_y", "v_y", "u_yy", "v_yy", "u_x", "v_x", "u_xy", "v_xy",
                          "u_xx", "v_xx"]
    assert names[12:14] == ["u u_y", "v u_y"] and len(names) == 2 + 10 + 20


@cap("PDE-03")
def test_custom_multiindices_and_validation():
    lib = sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), multiindices=[(2, 0), (0, 2)])
    assert lib.names(["u"], ("x", "y")) == ["u", "u_xx", "u_yy", "u u_xx", "u u_yy"]
    with pytest.raises(ValueError, match="grid has 1"):
        lib.names(["u"], ("x",))
    for bad, msg in [([(0, 0)], "not all zero"), ([(1, 0), (1, 0)], "duplicate"),
                     ([(1, 0), (1,)], "same length"), ([(-1, 2)], "non-negative"), ([], "empty")]:
        with pytest.raises(ValueError, match=msg):
            sindy.PDELibrary(multiindices=bad)


@cap("PDE-01")
def test_columns_match_analytic_construction():
    g = Grid(np.arange(32) * 2 * np.pi / 32, periodic=True)
    x = g.coords[0]
    u = (np.sin(x) + 0.5 * np.cos(2 * x))[None, :, None]
    ux = (np.cos(x) - np.sin(2 * x))[None, :, None]
    uxx = (-np.sin(x) - 2 * np.cos(2 * x))[None, :, None]
    lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 2, include_bias=True,
                           method="spectral")
    th = lib.transform_field(u, g)
    want = np.concatenate([np.ones_like(u), u, u ** 2, ux, uxx, u * ux, u ** 2 * ux, u * uxx,
                           u ** 2 * uxx], axis=-1)
    assert th.shape == (1, 32, 9) and np.max(np.abs(th - want)) < 1e-12


# ------------------------------------------------------------------ coefficients, signs, units
@cap("PDE-01", "PDE-04")
@pytest.mark.parametrize("method", ["finite_difference", "spectral"])
def test_advection_diffusion_coefficients_and_signs(method):
    g, t, u, ut = advdiff()
    lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 2, method=method, order=4)
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.02, alpha=0.0)).fit(u, x_dot=ut, dt=t[1] - t[0],
                                                                     grid=g)
    assert set(np.array(m.term_names)[m.support()[:, 0]]) == {"u_x", "u_xx"}
    tol = 1e-9 if method == "spectral" else 1e-3
    assert abs(coef_of(m, "u_x") + 0.7) < tol and abs(coef_of(m, "u_xx") - 0.15) < tol


@cap("PDE-01", "PDE-06")
def test_physical_units_scale_with_coordinates_and_time():
    """x -> s x scales the u_x coefficient by s and u_xx by s^2; t -> tau t divides both by tau."""
    g, t, u, ut = advdiff()
    lib = sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), 2, method="spectral")
    opt = sindy.STLSQ(threshold=1e-3, alpha=0.0)
    s, tau = 3.0, 0.5
    g2 = Grid(g.coords[0] * s, periodic=True)
    m = sindy.SINDy(lib, opt).fit(u, x_dot=ut / tau, dt=(t[1] - t[0]) * tau, grid=g2)
    assert np.isclose(coef_of(m, "u_x"), -0.7 * s / tau, rtol=1e-8)
    assert np.isclose(coef_of(m, "u_xx"), 0.15 * s ** 2 / tau, rtol=1e-8)


@cap("PDE-01", "PDE-06", "C1")
def test_2d_heat_equation_recovered_on_anisotropic_grid():
    nx, ny, nt, nu = 24, 16, 21, 0.1
    x, y = np.arange(nx) * 2 * np.pi / nx, np.arange(ny) * 4 * np.pi / ny
    t = np.linspace(0, 1, nt)
    T, X, Y = np.meshgrid(t, x, y, indexing="ij")
    u = (np.exp(-nu * 1.25 * T) * np.sin(X) * np.cos(0.5 * Y)
         + 0.5 * np.exp(-nu * 4 * T) * np.cos(2 * X) + 0.3 * np.exp(-nu * T) * np.sin(Y)
         + 0.4 * np.exp(-nu * 3.25 * T) * np.cos(X) * np.sin(1.5 * Y))[..., None]
    g = Grid(x, y, periodic=True)
    lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 2, method="spectral")
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.02, alpha=0.0),
                    sindy.FiniteDifference(order=4)).fit(u, dt=t[1] - t[0], grid=g)
    sel = set(np.array(m.term_names)[m.support()[:, 0]])
    assert sel == {"u_xx", "u_yy"}, m.equations()
    assert np.allclose([coef_of(m, "u_xx"), coef_of(m, "u_yy")], nu, rtol=1e-3)
    pred = m.predict_derivative(u)
    assert pred.shape == u.shape


# ------------------------------------------------------------------ grid-shaped prediction (PDE-07)
@cap("PDE-07", "C1")
def test_prediction_follows_input_shape():
    g, t, u, ut = advdiff(nx=32, nt=21)
    m = sindy.SINDy(sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), 2,
                                     method="spectral"),
                    sindy.STLSQ(threshold=0.02, alpha=0.0)).fit(u, x_dot=ut, dt=0.05, grid=g)
    assert m.predict_derivative(u).shape == (21, 32, 1)
    batch = np.stack([u, 2 * u])
    pb = m.predict_derivative(batch)
    assert isinstance(pb, np.ndarray) and pb.shape == (2, 21, 32, 1)
    assert isinstance(m.predict_derivative([u, u[:5]]), list)
    # a different (finer) grid: output follows the input, not the fitted grid
    g2, _, u2, ut2 = advdiff(nx=64, nt=7)
    p2 = m.predict_derivative(u2, grid=g2)
    assert p2.shape == (7, 64, 1) and np.max(np.abs(p2 - ut2)) < 1e-8
    with pytest.raises(ValueError, match="spatial shape"):
        m.predict_derivative(u2)
    with pytest.raises(ValueError, match="grid= applies"):
        sindy.fit(np.random.default_rng(0).standard_normal((20, 2)), dt=0.1).predict_derivative(
            np.zeros((3, 2)), grid=g)


# ------------------------------------------------------------------ pooled pointwise (DAT-10)
@cap("DAT-10")
def test_pointwise_library_pools_grid_points_and_keeps_grid_shape():
    """A non-PDE library on gridded data: one ODE per grid point (u' = -0.5 u + v, v' = -u),
    time derivatives within each point, every point pooled as a sample; prediction keeps
    the input layout (PySINDy flattens it, DAT-10)."""
    from scipy.integrate import solve_ivp
    x = np.linspace(0, 1, 9)
    t = np.linspace(0, 2, 201)
    A = np.array([[-0.5, 1.0], [-1.0, 0.0]])
    u = np.empty((t.size, x.size, 2))
    for i, xi in enumerate(x):
        u[:, i] = solve_ivp(lambda _t, z: A @ z, (0, 2), [1 + xi, xi - 0.5], t_eval=t,
                            rtol=1e-12, atol=1e-12).y.T
    g = Grid(x)
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.05)).fit(u, dt=t[1] - t[0],
                                                                         grid=g)
    assert np.allclose(m.coefficients()[1:].T, A, atol=2e-3)
    assert m.field_info["form"] == "pointwise" and m.predict_derivative(u).shape == u.shape
    # identical to fitting the grid points as a list of trajectories in shared mode
    m2 = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.05)).fit(
        [u[:, i] for i in range(x.size)], dt=t[1] - t[0])
    assert np.allclose(m.coefficients(), m2.coefficients(), rtol=1e-10, atol=1e-12)
