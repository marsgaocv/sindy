"""M5 carry-over items from the M4 review (n-1, n-2, mixed-batch nit) and the dispatch's
off-grid control-jump check against an independent reference (M5_DISPATCH §4)."""
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy
from sindy.simulate import simulate


def _linear_model():
    t = np.linspace(0, 2, 201)
    x = np.exp(t)[:, None]
    return sindy.SINDy(sindy.Polynomial(1, include_bias=False),
                       sindy.STLSQ(threshold=1e-6, alpha=0)).fit(x, t=t, x_dot=x)


def test_n1_single_rk4_reports_bound_exceedance_like_batch():
    t = np.linspace(0, 1, 101)
    one = simulate(lambda _t, x: 30 * x, np.array([1.0]), t, method="rk4", max_abs=100.0)
    m = _linear_model()
    assert "left the bound" in one.status.message
    batch = m._rollout(np.array([[1.0]]), t=t * 10, method="rk4", max_abs=100.0)
    single = m._rollout(np.array([1.0]), t=t * 10, method="rk4", max_abs=100.0)
    assert "left the bound" in batch.status[0].message
    assert single.status.message == batch.status[0].message
    assert single.status.n_valid == batch.status[0].n_valid
    nan = simulate(lambda _t, x: x * np.nan, np.array([1.0]), t, method="rk4")
    assert nan.status.message.startswith("non-finite state")


def test_n2_two_dimensional_x0_always_gives_a_batch():
    m = _linear_model()
    f = m._rollout(np.array([[1.0]]), steps=5)
    assert isinstance(f, sindy.simulate.BatchForecast) and f.states.shape == (1, 5, 1)
    assert isinstance(m._rollout(np.array([1.0]), steps=5), sindy.simulate.Forecast)
    np.testing.assert_array_equal(f.states[0], m._rollout(np.array([1.0]), steps=5).states)


def _integrator_model():
    t = np.linspace(0, 2, 201)
    u = np.sin(3 * t)[:, None]
    return sindy.SINDy(sindy.Polynomial(1, include_bias=False),
                       sindy.STLSQ(threshold=1e-6, alpha=0)).fit(np.cos(t)[:, None], t=t,
                                                                 x_dot=u, u=u)


@pytest.mark.cap("CTL-05")
def test_mixed_batch_non_zoh_member_sees_grid_time():
    """A linear-control member in a batch with a zoh member equals its own forecast bitwise."""
    m = _integrator_model()
    tf = np.linspace(0, 2, 41)
    lin = np.sin(4 * tf)[:, None]
    zoh = sindy.controls.interpolate(tf, np.sign(np.sin(5 * tf)) + 0.3, "zoh")
    lin_f = sindy.controls.interpolate(tf, lin, "linear")
    b = m._rollout(np.array([[1.0], [1.0]]), t=tf, u=[zoh, lin_f], method="rk4")
    alone = m._rollout(np.array([1.0]), t=tf, u=lin_f, method="rk4")
    np.testing.assert_array_equal(b.states[1], alone.states)


@pytest.mark.cap("CTL-05")
@pytest.mark.parametrize("method", ["LSODA", "RK45", "DOP853"])
def test_offgrid_zoh_jumps_nonlinear_independent_reference(method):
    """x' = -x + x*u (nonlinear in the state, bilinear in u) with a held control whose sample
    times fall between forecast times. Reference: scipy solve_ivp restarted at every control
    sample time (independent of the package's integration code)."""
    t = np.linspace(0, 3, 301)
    x = 1.0 + 0.5 * np.sin(t)
    u = np.cos(2 * t)
    xd = -x + x * u
    m = sindy.SINDy(sindy.Polynomial(2, include_bias=False),
                    sindy.STLSQ(threshold=1e-8, alpha=0)).fit(x[:, None], t=t,
                                                             x_dot=xd[:, None], u=u[:, None])
    coef = np.asarray(m.coefficients())
    tk = np.sort(np.r_[0.0, np.random.default_rng(3).uniform(0, 2, 15), 2.0])
    uk = np.random.default_rng(4).uniform(-1, 1, tk.size)
    tf = np.linspace(0, 2, 11)
    assert np.setdiff1d(np.round(tk[1:-1], 12), np.round(tf, 12)).size == tk.size - 2

    def rhs(_t, z, uv):
        th = m.library.transform(np.array([[z[0], uv]]))
        return (th @ coef)[0, :1]
    xs, x0 = [], np.array([1.0])
    grid = np.union1d(tf, tk)
    for a, bnd in zip(grid[:-1], grid[1:]):
        uv = uk[np.searchsorted(tk, a, side="right") - 1]
        sol = solve_ivp(rhs, (a, bnd), x0, args=(uv,), method="DOP853", rtol=1e-13, atol=1e-13)
        xs.append(x0)
        x0 = sol.y[:, -1]
    xs.append(x0)
    ref = np.array(xs)[np.searchsorted(grid, tf)]
    f = m._rollout(np.array([1.0]), t=tf, u=sindy.controls.interpolate(tk, uk, "zoh"),
                   method=method, include_initial=True, rtol=1e-12, atol=1e-12)
    assert f.status.ok
    np.testing.assert_allclose(f.states, ref, atol=1e-9)
    with pytest.warns(RuntimeWarning, match="zero-order-hold"):
        r = m._rollout(np.array([1.0]), t=tf, u=sindy.controls.interpolate(tk, uk, "zoh"),
                       method="rk4", include_initial=True)
    assert np.max(np.abs(r.states - ref)) > 1e-6        # documented rk4 limitation is real
