"""API v2 (M8b, D-0039): unified fit, model(x), simulate, forecast, discrete and delay models,
"auto" / list tuning, autotune, broadcasting and all_pairs; regression tests for D1-D13."""
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy

DT = 0.01


def _osc(x0=(1.0, 0.0), n=600, dt=DT):
    """Damped linear oscillator x' = -0.25 x + 2 y, y' = -2 x - 0.25 y, sampled exactly."""
    a = np.array([[-0.25, 2.0], [-2.0, -0.25]])
    t = dt * np.arange(n)
    s = solve_ivp(lambda _t, x: a @ x, (0, t[-1]), x0, t_eval=t, rtol=1e-12, atol=1e-12)
    return t, s.y.T


T, X = _osc()


def _map(n=200, x0=(0.5, 0.1)):
    x = np.zeros((n, 2))
    x[0] = x0
    for k in range(n - 1):
        x[k + 1] = [0.9 * x[k, 0] - 0.2 * x[k, 1], 0.2 * x[k, 0] + 0.9 * x[k, 1]]
    return x


# ----------------------------------------------------------------------------- fit and reading
def test_fit_accepts_step_or_times_and_equations_print():
    a = sindy.fit(X, DT)
    b = sindy.fit(X, T)
    np.testing.assert_allclose(a.coefficients(), b.coefficients(), atol=1e-10)
    assert str(a).splitlines()[0].startswith("x0' = ")
    assert a.coefficients().shape == (6, 2) and a.support().dtype == bool
    c = a.coefficients()
    c[:] = 0                                         # a copy: the model is unchanged
    assert a.complexity == 4
    assert a.state_names == ["x0", "x1"] and a.discrete is False and a.lags == 1


def test_continuous_requires_sampling_and_refuses_inapplicable_settings():
    with pytest.raises(ValueError, match="need the sampling"):
        sindy.fit(X)
    with pytest.raises(ValueError, match="x_next applies to discrete"):
        sindy.fit(X, DT, x_next=X)
    with pytest.raises(ValueError, match="differentiation does not apply"):
        sindy.fit(X, discrete=True, differentiation=sindy.FiniteDifference())
    with pytest.raises(ValueError, match="continuous delay"):
        sindy.fit(X, DT, discrete=False, lags=2)
    with pytest.raises(ValueError, match="only apply when something is tuned"):
        sindy.fit(X, DT, objective="forecasting")


def test_v1_keywords_warn_and_keep_their_meaning():
    with pytest.warns(FutureWarning, match="dt= is the v1 name"):
        m = sindy.fit(X, dt=DT, feature_names=["x", "y"])
    assert m.state_names == ["x", "y"]
    np.testing.assert_array_equal(m.coefficients(), sindy.fit(X, DT).coefficients())
    with pytest.warns(FutureWarning, match="v1 name"):
        assert sindy.DiscreteSINDy is sindy.model.DiscreteSINDy
    with pytest.raises(AttributeError):
        sindy.no_such_name


def test_settings_refit_the_same_configuration():
    m = sindy.fit(X, DT, optimizer=sindy.STLSQ(threshold=0.05))
    m2 = sindy.fit(X, DT, **m.settings)
    np.testing.assert_array_equal(m.coefficients(), m2.coefficients())


# ----------------------------------------------------------------------------- model(x)
def test_call_evaluates_the_right_hand_side_on_trajectories_and_states():
    m = sindy.fit(X, DT)
    np.testing.assert_array_equal(m(X), m.predict_derivative(X))
    np.testing.assert_allclose(m(X[3]), m(X)[3])
    batch = np.stack([X[:50], X[50:100]])
    out = m(batch)
    assert isinstance(out, np.ndarray) and out.shape == (2, 50, 2)
    assert isinstance(m([X[:50], X[:30]]), list)


# ----------------------------------------------------------------------------- simulate
def test_simulate_starts_at_x0_and_matches_the_truth():
    m = sindy.fit(X, DT)
    s = m.simulate(X[0], T[:200])
    assert s.x.shape == (200, 2) and s.ok
    np.testing.assert_array_equal(s.x[0], X[0])
    np.testing.assert_allclose(s.x, X[:200], atol=1e-3)
    s2 = m.simulate(X[0], steps=199)
    np.testing.assert_allclose(s2.t, T[:200])
    b = m.simulate(X[[0, 10]], steps=5)
    assert b.x.shape == (2, 6, 2) and len(b) == 2


def test_simulate_shape_errors_are_explicit():
    m = sindy.fit(X, DT)
    with pytest.raises(ValueError, match=r"\(2,\) for one state"):
        m.simulate(np.ones(3), steps=3)
    with pytest.raises(ValueError, match="stop= applies to discrete"):
        m.simulate(X[0], steps=3, stop=lambda x: False)


# ----------------------------------------------------------------------------- forecast
def test_forecast_continues_the_fitted_trajectory_from_its_last_raw_row():
    m = sindy.fit(X[:400], T[:400])
    f = m.forecast(steps=50)
    assert f.x.shape == (50, 2)
    np.testing.assert_allclose(f.t, T[400:450], rtol=1e-12)
    np.testing.assert_allclose(f.x, X[400:450], atol=1e-3)
    # identical to simulating from the last observation and dropping row 0
    s = m.simulate(X[399], T[399:450])
    np.testing.assert_allclose(f.x, s.x[1:], rtol=1e-10, atol=1e-13)


def test_forecast_of_new_observations_uses_their_times_and_needs_no_refit():
    m = sindy.fit(X[:300], DT)
    coef = m.coefficients()
    f = m.forecast(X[:500], steps=10)
    np.testing.assert_allclose(f.t, T[500:510], rtol=1e-12)
    np.testing.assert_allclose(f.x, X[500:510], atol=1e-3)
    g = m.forecast(X[100:500], t=T[100:500], steps=10)
    np.testing.assert_allclose(g.t, T[500:510], rtol=1e-12)
    np.testing.assert_array_equal(g.x, f.x)
    np.testing.assert_array_equal(m.coefficients(), coef)          # nothing refitted


def test_forecast_after_tuning_continues_the_user_trajectory():
    m = sindy.fit(X, DT, optimizer=sindy.STLSQ(threshold="auto"))
    assert m.selection is not None
    f = m.forecast(steps=3)
    np.testing.assert_allclose(f.t, T[-1] + DT * np.arange(1, 4), rtol=1e-12)


def test_forecast_controls_have_steps_plus_one_rows():
    u = np.sin(T)[:, None]
    m = sindy.fit(X, DT, u=u)
    tf = T[-1] + DT * np.arange(11)
    f = m.forecast(steps=10, u=np.sin(tf)[:, None])
    assert f.x.shape == (10, 2) and f.ok


def test_saved_models_keep_their_trajectory_ends(tmp_path):
    for m in (sindy.fit(X, T + 3.0), sindy.fit(_map(), 0.5, discrete=True)):
        m2 = sindy.load(sindy.save(m, tmp_path / "m.json"))
        f, f2 = m.forecast(steps=3), m2.forecast(steps=3)
        np.testing.assert_array_equal(f2.x, f.x)
        np.testing.assert_array_equal(f2.t, f.t)


def test_forecast_without_stored_ends_points_to_observations(tmp_path):
    m = sindy.fit(X, DT)
    p = sindy.save(m, tmp_path / "m.json")
    doc = p.read_text().replace('"ends": {', '"ends_removed": {')    # a file written by API v1
    p.write_text(doc)
    m2 = sindy.load(p)
    with pytest.raises(ValueError, match="pass the observations"):
        m2.forecast(steps=3)
    np.testing.assert_allclose(m2.forecast(X, steps=3).x, m.forecast(steps=3).x)


def test_forecast_starts_from_the_raw_row_not_the_smoothed_state():
    xn = X + 0.02 * np.random.default_rng(1).standard_normal(X.shape)
    m = sindy.fit(xn, DT, differentiation=sindy.SmoothedFiniteDifference())
    tt = T[-1] + DT * np.arange(4)
    np.testing.assert_array_equal(m.forecast(steps=3).x, m.simulate(xn[-1], tt).x[1:])
    assert not np.allclose(m.differentiation.smooth(xn)[-1], xn[-1], atol=1e-6)


def test_stored_end_times_keep_the_time_origin():
    m = sindy.fit(X, T + 7.0)
    np.testing.assert_allclose(m.forecast(steps=2).t, T[-1] + 7.0 + DT * np.array([1, 2]))
    md = sindy.fit(_map(), 12.0 + 0.5 * np.arange(200), discrete=True)
    np.testing.assert_allclose(md.forecast(steps=2).t, 12.0 + 0.5 * np.array([200, 201]))
    mh = sindy.fit(_map()[:, :1], 12.0 + 0.5 * np.arange(200), lags=2)
    np.testing.assert_allclose(mh.forecast(steps=2).t, 12.0 + 0.5 * np.array([200, 201]))


def test_forecast_of_initial_states_hints_at_simulate():
    with pytest.raises(ValueError, match="simulate"):
        sindy.fit(X, DT).forecast(X[0], steps=2)


# ----------------------------------------------------------------------------- per-trajectory
@pytest.fixture(scope="module")
def per_traj():
    xs = [_osc((1.0, 0.0), 300)[1], _osc((0.0, 1.0), 300)[1], _osc((2.0, 1.0), 300)[1]]
    return xs, sindy.fit(xs, DT, mode="independent")


def test_broadcasting_and_all_pairs(per_traj):
    xs, m = per_traj
    assert len(m) == 3
    one = m(xs[0][:20])
    assert one.shape == (3, 20, 2)                           # one input through every member
    for i in range(3):
        np.testing.assert_allclose(one[i], m[i](xs[0][:20]))
    paired = m(xs)
    assert isinstance(paired, list) and len(paired) == 3
    s = m.simulate(xs[0][0], steps=4)
    assert s.x.shape == (3, 5, 2)
    s = m.simulate(np.stack([x[0] for x in xs]), steps=4)
    assert s.x.shape == (3, 5, 2)
    a = m.simulate(np.stack([xs[0][0], xs[1][0]]), steps=4, all_pairs=True)
    assert a.x.shape == (3, 2, 5, 2) and len(a.status) == 3 and len(a.status[0]) == 2
    for i in range(3):                                       # [member, input], every element
        for j in range(2):
            np.testing.assert_array_equal(a.x[i, j], m[i].simulate(xs[j][0], steps=4).x)
    with pytest.raises(ValueError, match="all_pairs=True"):
        m.simulate(np.stack([xs[0][0], xs[1][0]]), steps=4)
    f = m.forecast(steps=2)
    assert f.x.shape == (3, 2, 2)
    np.testing.assert_allclose(f.x[1], m[1].forecast(xs[1], steps=2).x)


def test_all_pairs_needs_a_per_trajectory_model():
    with pytest.raises(ValueError, match="per-trajectory"):
        sindy.fit(X, DT).simulate(X[0], steps=2, all_pairs=True)


# ----------------------------------------------------------------------------- discrete, delays
def test_discrete_map_fit_simulate_forecast():
    xd = _map()
    m = sindy.fit(xd, discrete=True)
    assert m.discrete and str(m).startswith("x0[k+1] = ")
    np.testing.assert_allclose(m.coefficients()[1:3].T, [[0.9, -0.2], [0.2, 0.9]], atol=1e-10)
    s = m.simulate(xd[0], steps=5)
    np.testing.assert_allclose(s.x, xd[:6], atol=1e-10)
    f = m.forecast(steps=3)
    np.testing.assert_allclose(f.t, [200, 201, 202])
    np.testing.assert_allclose(m(xd)[:-1], xd[1:], atol=1e-10)
    m2 = sindy.fit(xd, 0.5, discrete=True)
    np.testing.assert_allclose(m2.forecast(steps=2).t, [100.0, 100.5])
    with pytest.raises(ValueError, match="fitted step"):
        m2.forecast(xd, t=0.25, steps=2)


def test_delay_model_from_partial_observation():
    y = _map()[:, :1]
    m = sindy.fit(y, lags=2, library=sindy.Polynomial(1), optimizer=sindy.STLSQ(threshold=1e-3))
    assert m.lags == 2 and m.term_names == ["1", "x0[k]", "x0[k-1]"]
    np.testing.assert_allclose(m.coefficients()[1:, 0], [1.8, -0.85], atol=1e-8)
    s = m.simulate(y[:2, 0], steps=4)
    np.testing.assert_allclose(s.x[:, 0], y[1:6, 0], atol=1e-8)
    f = m.forecast(y[:50], steps=3)
    np.testing.assert_allclose(f.x[:, 0], y[50:53, 0], atol=1e-8)
    assert m(y).shape == (199, 1)


# ----------------------------------------------------------------------------- tuning
def test_auto_and_list_specifications_are_tuned_explicit_values_are_not():
    m = sindy.fit(X, DT, optimizer=sindy.STLSQ(threshold=[0.05, 0.1, 0.2]))
    pool = m.selection.pool
    assert [c["optimizer"]["threshold"] for c in pool] == [0.05, 0.1, 0.2]
    assert {c["library"]["degree"] for c in pool} == {2}          # the library is not searched
    m = sindy.fit(X, DT, library=sindy.Polynomial(degree=[1, 2]))
    assert {c["library"]["degree"] for c in m.selection.pool} == {1, 2}
    assert {c["optimizer"]["threshold"] for c in m.selection.pool} == {0.1}


def test_autotune_tunes_only_components_not_given():
    m = sindy.fit(X, DT, autotune=True, library=sindy.Polynomial(3))
    assert {c["library"]["degree"] for c in m.selection.pool} == {3}
    assert len({c["optimizer"]["threshold"] for c in m.selection.pool}) > 1
    assert len({repr(c["differentiation"]) for c in m.selection.pool}) > 1


def test_specifications_are_not_usable_components():
    with pytest.raises(ValueError, match="tuning specification"):
        sindy.Polynomial(degree="auto").n_terms(2)
    with pytest.raises(ValueError, match="tuning specification"):
        sindy.STLSQ(threshold="auto").fit(np.eye(3), np.eye(3))
    with pytest.raises(ValueError, match="threshold must be"):
        sindy.STLSQ(threshold=-1.0)


def test_lags_auto_and_tuning_refusals():
    y = _map(400)[:, :1]
    m = sindy.fit(y, lags="auto")
    assert m.lags in (1, 2, 4, 8) and m.selection is not None
    with pytest.raises(NotImplementedError, match="tuning supports mode"):
        sindy.fit([X, X], DT, mode="independent", autotune=True)
    with pytest.raises(NotImplementedError, match="PDE"):
        sindy.fit(np.zeros((20, 16, 1)), 0.1, grid=sindy.Grid(np.linspace(0, 1, 16)),
                  autotune=True)


def test_tuning_options():
    opts = sindy.select.Options(max_fits=12, rule="min")
    m = sindy.fit(X, DT, optimizer=sindy.STLSQ(threshold="auto"), tuning=opts)
    assert len(m.selection.pool) <= 12 and m.selection.rule == "min"


# ----------------------------------------------------------------------------- defects D1-D13
def test_d1_grid_defaults_to_a_pde_library():
    x = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    t = np.linspace(0, 1, 40)
    u = np.sin(x[None, :] - t[:, None])[..., None]            # u_t = -u_x
    m = sindy.fit(u, t, grid=sindy.Grid(x, periodic=True))
    assert type(m.library).__name__ == "PDELibrary"
    assert any("u_1" in n or "u_x" in n for n in m.term_names)


def test_d2_library_sum_checks_types():
    with pytest.raises(TypeError):
        sindy.Polynomial(2) + 3


def test_d6_simulate_module_is_not_shadowed():
    import importlib
    assert importlib.import_module("sindy.simulate").__name__ == "sindy.simulate"


def test_d11_lasso_duality_gap_has_its_own_field():
    r = sindy.Lasso(alpha=0.01).fit(np.random.default_rng(0).standard_normal((50, 3)),
                                    np.ones((50, 1)))
    assert r.status.objective == () and len(r.status.duality_gap) == 1
    assert "duality_gap" in r.status.as_dict()


def test_no_future_warning_from_the_v2_api():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        m = sindy.fit(X, DT)
        m.simulate(X[0], steps=3)
        m.forecast(steps=3)
        m(X)


def test_v1_public_modules_stay_attributes():
    # sindy.baselines / ensemble / weak were attributes of the v1 package (docs review finding).
    assert sindy.baselines.Persistence and sindy.ensemble and sindy.weak


def test_pde_simulate_checks_the_initial_field():
    # PDE simulation exists since API v2 amendment 2 (method of lines); before it this test
    # checked the refusal. A wrong initial field is an actionable error, forecast still refuses.
    t = np.linspace(0, 1, 21)
    x = np.linspace(0, 1, 32, endpoint=False)
    u = (np.exp(-t[:, None]) * np.sin(2 * np.pi * x)[None])[..., None]
    m = sindy.fit(u, t, grid=sindy.Grid(x, periodic=True))
    assert m.simulate(u[0], steps=3).x.shape == (4, 32, 1)
    with pytest.raises(ValueError, match="initial field of shape"):
        m.simulate(np.zeros(3), steps=3)
    with pytest.raises(NotImplementedError, match="not supported for PDE models"):
        m.forecast(steps=3)


def test_discrete_controls_pair_u_k_with_the_step_from_x_k():
    rng = np.random.default_rng(2)
    u = rng.standard_normal((200, 1))
    x = np.zeros((200, 1))
    for k in range(199):
        x[k + 1] = 0.9 * x[k] + u[k]
    m = sindy.fit(x, discrete=True, u=u, library=sindy.Polynomial(1),
                  optimizer=sindy.STLSQ(threshold=1e-3))
    uf = rng.standard_normal((4, 1))
    f = m.forecast(steps=3, u=uf)                            # u[0] at the last observation
    np.testing.assert_allclose(f.x[0], 0.9 * x[-1] + uf[0], atol=1e-10)
    np.testing.assert_allclose(f.x[2], 0.9 * f.x[1] + uf[2], atol=1e-10)
    s = m.simulate(x[0], steps=3, u=u[:3])
    np.testing.assert_allclose(s.x, x[:4], atol=1e-10)
    m2 = sindy.fit([x, 2 * x], discrete=True, u=[u, 2 * u], library=sindy.Polynomial(1),
                   optimizer=sindy.STLSQ(threshold=1e-3))
    ug = [uf, -uf]                                           # one input array per trajectory
    f2 = m2.forecast(steps=3, u=ug)
    for b, xb in enumerate((x, 2 * x)):
        np.testing.assert_allclose(f2.x[b][0], 0.9 * xb[-1] + ug[b][0], atol=1e-10)


def test_discrete_simulate_uses_the_spacing_of_t():
    md = sindy.fit(_map(), discrete=True)
    np.testing.assert_allclose(md.simulate(_map()[0], t=[0.0, 0.5, 1.0]).t, [0.0, 0.5, 1.0])
    with pytest.raises(ValueError, match="uniformly spaced"):
        md.simulate(_map()[0], t=[0.0, 0.5, 2.0])


def test_autotune_keeps_explicit_optimizer_and_differentiation_and_tunes_the_degree():
    m = sindy.fit(X, DT, autotune=True, optimizer=sindy.STLSQ(threshold=0.05),
                  differentiation=sindy.FiniteDifference())
    pool = m.selection.pool
    assert {c["optimizer"]["threshold"] for c in pool} == {0.05}
    assert len({repr(c["differentiation"]) for c in pool}) == 1
    assert len({c["library"]["degree"] for c in pool}) > 1


def test_trajectories_with_time_arrays_of_different_lengths():
    # review M8b-R2 N1: a ragged list of time arrays must not reach np.ndim
    ts = [T, T[:200] + 5.0]
    m = sindy.fit([X, X[:200]], ts)
    v1 = sindy.SINDy().fit([X, X[:200]], t=ts)
    np.testing.assert_array_equal(m.coefficients(), v1.coefficients())
    f = m.forecast([X, X[:100]], steps=2, t=[T, T[:100] + 5.0])
    np.testing.assert_allclose(f[1].t, T[99] + 5.0 + DT * np.array([1, 2]))
    m100 = sindy.fit([X, X[:100]], [T, T[:100] + 5.0])      # review R3-2: steps differ by 1 ulp
    np.testing.assert_allclose(m100.forecast(steps=1)[1].t, [T[99] + 5.0 + DT])
    md = sindy.fit([_map(), _map()[:80]], [np.arange(200.0), np.arange(80.0) + 3], discrete=True)
    np.testing.assert_allclose(md.forecast(steps=1)[1].t, [83.0])


def test_irregular_t_is_refused_by_discrete_and_delay_models_without_dt():
    md = sindy.fit(_map(), discrete=True)
    with pytest.raises(ValueError, match="uniformly spaced"):
        md.forecast(_map()[:5], steps=2, t=[0, 0.1, 0.3, 0.4, 0.9])
    mh = sindy.fit(_map()[:, :1], lags=2)
    with pytest.raises(ValueError, match="uniformly spaced"):
        mh.simulate(_map()[:2, :1], t=[0.0, 0.5, 2.0])


def test_time_arrays_at_a_large_offset_count_as_uniform_everywhere():
    # review M8b-R3 R3-1: forecast uses the same uniformity tolerance as fit (UNIFORM_RTOL)
    tt = 3e5 + DT * np.arange(X.shape[0])
    rng = np.random.default_rng(4)
    ti = np.sort(T + rng.uniform(0, 0.3 * DT, T.size))
    mc = sindy.fit(X, ti)                                    # fitted on irregular samples
    np.testing.assert_allclose(mc.forecast(X, steps=1, t=tt).t, [tt[-1] + DT], rtol=1e-12)
    xd = _map(X.shape[0])
    for md in (sindy.fit(xd, DT, discrete=True), sindy.fit(xd, tt, discrete=True)):
        np.testing.assert_allclose(md.forecast(xd, steps=1, t=tt).t, [tt[-1] + DT],
                                   rtol=1e-12)
    mh = sindy.fit(xd[:, :1], tt, lags=2)
    np.testing.assert_allclose(mh.forecast(xd[:, :1], steps=1, t=tt).t, [tt[-1] + DT],
                               rtol=1e-12)


def test_jitter_below_the_uniformity_tolerance_is_accepted_and_irregular_t_is_named():
    # review M8b-R4 nits: pin each half of the R3-1 fix (tolerance and per-array steps)
    rng = np.random.default_rng(5)
    # step deviations up to 4e-9 relative: above the old 1e-9, below UNIFORM_RTOL = 1e-8
    tj = DT * (np.arange(X.shape[0]) + 2e-9 * rng.uniform(-1, 1, X.shape[0]))
    xd = _map(X.shape[0])
    md = sindy.fit(xd, DT, discrete=True)
    np.testing.assert_allclose(md.forecast(xd, steps=1, t=tj).t, [tj[-1] + DT], rtol=1e-12)
    mh = sindy.fit(xd[:, :1], DT, lags=2)
    np.testing.assert_allclose(mh.forecast(xd[:, :1], steps=1, t=tj).t, [tj[-1] + DT],
                               rtol=1e-12)
    with pytest.raises(ValueError, match="not uniformly spaced"):
        md.forecast(xd[:5], steps=1, t=[0.0, 0.01, 0.03, 0.04, 0.05])
    ts = DT * (1 + 5e-9) * np.arange(X.shape[0])            # uniform, step within 1e-8 of dt
    np.testing.assert_allclose(md.forecast(xd, steps=1, t=ts).t, [ts[-1] + DT], rtol=1e-12)
