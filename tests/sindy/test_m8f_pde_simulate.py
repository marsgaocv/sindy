"""PDE simulation (method of lines): model.simulate(u0, t) on periodic grids, checked against
exact solutions (heat-equation Fourier-mode decay, advection), a refinement study (Burgers),
divergence status, and the refusals for non-periodic grids."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy


def heat(n=64, nu=0.1, dt=0.01, steps=200):
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = dt * np.arange(steps)
    u = np.exp(-nu * t)[:, None] * np.sin(x) + np.exp(-4 * nu * t)[:, None] * np.cos(2 * x) \
        + 0.3 * np.exp(-9 * nu * t)[:, None] * np.sin(3 * x + 1)
    ut = -nu * np.exp(-nu * t)[:, None] * np.sin(x) \
        - 4 * nu * np.exp(-4 * nu * t)[:, None] * np.cos(2 * x) \
        - 2.7 * nu * np.exp(-9 * nu * t)[:, None] * np.sin(3 * x + 1)
    return x, t, u[..., None], ut[..., None]


OPT = sindy.STLSQ(threshold=0.05, alpha=1e-5)


@pytest.fixture(scope="module")
def heat_model():
    x, t, u, ut = heat()
    m = sindy.fit(u, t, x_dot=ut, grid=sindy.Grid(x, periodic=True),
                  library=sindy.PDELibrary(method="spectral"), optimizer=OPT)
    return x, t, u, m


def test_heat_fourier_modes_decay_exactly(heat_model):
    x, t, u, m = heat_model
    assert m.coefficients(as_dict=True) == {"u": {"u_xx": pytest.approx(0.1, abs=1e-12)}}
    errs = []
    for tol in (1e-4, 1e-6, 1e-8, 1e-10):
        s = m.simulate(u[0], t, rtol=tol, atol=tol * 1e-2)
        assert s.ok and s.x.shape == u.shape and np.array_equal(s.t, t)
        errs.append(np.max(np.abs(s.x - u)))
    assert all(b < a for a, b in zip(errs, errs[1:])), errs      # converges with the tolerance
    assert errs[-1] < 1e-9
    d = m.simulate(u[0], t)                                     # defaults RK45, 1e-6 / 1e-8
    assert d.ok and np.max(np.abs(d.x - u)) < 1e-5
    assert np.array_equal(d.x, m.simulate(u[0, :, 0], t).x)     # (X,) accepted for one channel
    st = m.simulate(u[0], steps=len(t) - 1)                     # steps= uses the fitted dt
    assert np.array_equal(st.t, t) and np.array_equal(st.x, d.x)
    r = m.simulate(u[0], t, method="rk4")
    assert r.ok and np.max(np.abs(r.x - u)) < 1e-7


def test_negative_control_a_wrong_diffusion_coefficient_is_detected(heat_model):
    x, t, u, m = heat_model
    _, _, _, ut = heat()
    wrong = sindy.fit(u, 2 * t, x_dot=ut / 2, grid=sindy.Grid(x, periodic=True),   # time x 2
                      library=sindy.PDELibrary(method="spectral"),
                      optimizer=sindy.STLSQ(threshold=0.01, alpha=1e-5))
    assert wrong.coefficient("u", "u_xx") == pytest.approx(0.05, rel=1e-2)
    assert np.max(np.abs(wrong.simulate(u[0], t).x - u)) > 1e-2
    assert np.max(np.abs(m.simulate(u[0], t).x - u)) < 1e-5


def test_advection_translates_exactly():
    n, c = 64, 0.7
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = np.arange(0, 3, 0.01)
    f = lambda s: np.exp(np.cos(s))                              # smooth periodic profile
    u = f(x[None] - c * t[:, None])[..., None]
    ut = (c * np.sin(x[None] - c * t[:, None]) * f(x[None] - c * t[:, None]))[..., None]
    m = sindy.fit(u, t, x_dot=ut, grid=sindy.Grid(x, periodic=True),
                  library=sindy.PDELibrary(sindy.Polynomial(1, include_bias=False),
                                           derivative_order=2, method="spectral"),
                  optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-8))
    assert m.coefficients(as_dict=True) == {"u": {"u_x": pytest.approx(-c, abs=1e-9)}}
    s = m.simulate(u[0], t, rtol=1e-10, atol=1e-12)
    assert s.ok and np.max(np.abs(s.x - u)) < 1e-7


def test_two_dimensional_heat():
    n = 24
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    t = np.arange(0, 1, 0.02)
    X, Y = np.meshgrid(x, x, indexing="ij")
    modes = [(np.sin(X) * np.cos(Y), 2), (np.cos(2 * X + Y), 5), (np.sin(2 * X + 2 * Y), 8)]
    u = sum(np.exp(-0.1 * k2 * t)[:, None, None] * f[None] for f, k2 in modes)[..., None]
    ut = sum(-0.1 * k2 * np.exp(-0.1 * k2 * t)[:, None, None] * f[None]
             for f, k2 in modes)[..., None]
    g = sindy.Grid(x, x, periodic=True)
    m = sindy.fit(u, t, x_dot=ut, grid=g, library=sindy.PDELibrary(
        sindy.Polynomial(1, include_bias=False), multiindices=[(2, 0), (0, 2)],
        method="spectral"), optimizer=sindy.STLSQ(threshold=0.01, alpha=1e-8))
    d = m.coefficients(as_dict=True)["u"]
    assert d == {"u_xx": pytest.approx(0.1, abs=1e-9), "u_yy": pytest.approx(0.1, abs=1e-9)}
    s = m.simulate(u[0], t, rtol=1e-9, atol=1e-11)
    assert s.ok and s.x.shape == u.shape and np.max(np.abs(s.x - u)) < 1e-7


def burgers(nx=64, nu=0.1, dt=0.05, steps=101):
    L = 2 * np.pi
    x = L * np.arange(nx) / nx
    k = 2 * np.pi * np.fft.rfftfreq(nx, d=L / nx)

    def rhs(_, z):
        uh = z[:k.size] + 1j * z[k.size:]
        u = np.fft.irfft(uh, n=nx)
        d = -np.fft.rfft(u * np.fft.irfft(1j * k * uh, n=nx)) * (k < 2 / 3 * k.max()) \
            - nu * k ** 2 * uh
        return np.concatenate([d.real, d.imag])
    t = dt * np.arange(steps)
    uh0 = np.fft.rfft(np.sin(x) + 0.5)
    sol = solve_ivp(rhs, (0, t[-1]), np.concatenate([uh0.real, uh0.imag]), t_eval=t,
                    method="DOP853", rtol=1e-12, atol=1e-12)
    return x, t, np.fft.irfft(sol.y[:k.size] + 1j * sol.y[k.size:], n=nx, axis=0).T[..., None]


@pytest.mark.standard
def test_burgers_refinement_converges():
    x, t, u = burgers()
    m = sindy.fit(u, t, grid=sindy.Grid(x, periodic=True),
                  library=sindy.PDELibrary(sindy.Polynomial(2, include_bias=False),
                                           method="spectral", order=2),
                  optimizer=OPT)
    d = m.coefficients(as_dict=True)["u"]
    assert set(d) == {"u u_x", "u_xx"}
    assert d["u u_x"] == pytest.approx(-1, rel=0.02) and d["u_xx"] == pytest.approx(0.1, rel=0.02)
    ref = m.simulate(u[0], t, method="DOP853", rtol=1e-12, atol=1e-13)
    errs = [np.max(np.abs(m.simulate(u[0], t, rtol=tol, atol=tol * 1e-2).x - ref.x))
            for tol in (1e-3, 1e-5, 1e-7, 1e-9)]
    assert all(b < a for a, b in zip(errs, errs[1:])), errs
    assert errs[-1] < 1e-7
    # the identified PDE reproduces the true field (its coefficient error bounds the gap)
    assert np.max(np.abs(ref.x - u)) / np.max(np.abs(u)) < 0.02


def test_divergence_is_reported_in_the_status():
    x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    t = np.linspace(0, 0.3, 50)
    u = (1 + 0.1 * np.sin(x))[None, :, None] / (1 - 4 * t[:, None, None])   # blows up at t=0.25
    ut = 4 * u ** 2
    m = sindy.fit(u[:20], t[:20], x_dot=ut[:20], grid=sindy.Grid(x, periodic=True),
                  library=sindy.PDELibrary(sindy.Polynomial(2, include_bias=False),
                                           derivative_order=1), optimizer=OPT)
    assert m.coefficient("u", "u^2") == pytest.approx(4)
    s = m.simulate(u[0], t, max_abs=1e6)
    assert not s.ok and "t=" in s.status.message
    n = s.status.n_valid
    assert 20 < n < 50 and np.all(np.isnan(s.x[n:])) and np.all(np.isfinite(s.x[:n]))
    assert s.status.t_last_valid < 0.25


def test_weak_model_simulates_its_strong_form():
    x, t, u, _ = heat()
    g = sindy.Grid(x, periodic=True)
    w = sindy.fit(u, t, grid=g, library=sindy.WeakPDELibrary(n_windows=100, method="spectral"),
                  optimizer=OPT)
    strong = sindy.SINDy(w.library.strong, OPT).fit(u, t=t, x_dot=u * 0, grid=g)
    strong._fit["coef"] = w.coefficients()                       # same equation, strong form
    assert np.array_equal(w.simulate(u[0], t).x, strong.simulate(u[0], t).x)
    assert np.max(np.abs(w.simulate(u[0], t).x - u)) < 1e-3


def test_refusals_and_checks():
    x, t, u, ut = heat(n=32, steps=20)
    m = sindy.fit(u, t, x_dot=ut, grid=sindy.Grid(x), optimizer=OPT)   # non-periodic grid
    with pytest.raises(ValueError, match="periodic boundaries on every spatial axis"):
        m.simulate(u[0], t)
    p = sindy.fit(u, t, x_dot=ut, grid=sindy.Grid(x, periodic=True), optimizer=OPT)
    with pytest.raises(ValueError, match=r"initial field of shape \(32, 1\)"):
        p.simulate(u[:2], t)
    with pytest.raises(ValueError, match="exactly one of t or steps"):
        p.simulate(u[0])
    with pytest.raises(ValueError, match="u= does not apply"):
        p.simulate(u[0], t, u=np.zeros(3))
    with pytest.raises(ValueError, match="all_pairs= does not apply"):
        p.simulate(u[0], t, all_pairs=True)
    with pytest.raises(NotImplementedError, match="use simulate"):
        p.forecast(steps=3)
    # a pointwise library has no spatial derivatives: no boundary needed
    pw = sindy.SINDy(sindy.Polynomial(1), OPT).fit(u, t=t, x_dot=-0.1 * u, grid=sindy.Grid(x))
    s = pw.simulate(u[0], t, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(s.x, u[0] * np.exp(-0.1 * t)[:, None, None], atol=1e-9)
    # per-trajectory models: one member at a time
    ind = sindy.fit([u, 2 * u], t, x_dot=[ut, 2 * ut], grid=sindy.Grid(x, periodic=True),
                    library=sindy.PDELibrary(method="spectral"), optimizer=OPT,
                    mode="independent")
    with pytest.raises(ValueError, match=r"model\[i\]\.simulate"):
        ind.simulate(u[0], t)
    assert ind[1].simulate(2 * u[0], t).ok


def test_ode_simulate_defaults_unchanged():
    t = np.linspace(0, 5, 501)
    m = sindy.fit(np.c_[np.exp(-t), np.exp(-2 * t)], t)
    a = m.simulate([1.0, 1.0], t)
    b = m.simulate([1.0, 1.0], t, method="LSODA", rtol=1e-12, atol=1e-12)
    assert np.array_equal(a.x, b.x)
