"""M6a: the four forecast paths (plan §7.1; docs/plans/M6.md section A).

State path against direct integration of the fitted equations (continuous, controlled,
discrete); history models on causal delay coordinates (exact delay recursions, windows within
trajectories, batches, controls, failures, irregular grids); the experimental direct
forecaster; the Persistence and LinearAR baselines; the context path (identifies on the context
only, batches, latency, future samples only, the tuning hook).
"""
import sys
import types

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

import sindy
from sindy import forecasting as fc
from sindy.baselines import LinearAR, Persistence

cap = pytest.mark.cap

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
DT = 0.05


def lin(x0, n, dt=DT, a=A):
    """Exact samples of x' = a x (a discrete linear map with Φ = expm(a dt))."""
    phi = expm(a * dt)
    x = np.empty((n, len(x0)))
    x[0] = x0
    for k in range(n - 1):
        x[k + 1] = phi @ x[k]
    return x


def exact_opt():
    return sindy.STLSQ(threshold=0.0, alpha=0.0)


def lin_hist(lags=2):
    return sindy.forecasting.HistoryModel(lags, sindy.Polynomial(1), exact_opt())


# ------------------------------------------------------------------ state path
@cap("PR-08", "PR-12")
def test_state_forecast_equals_direct_integration_of_fitted_equations():
    t = np.arange(400) * 0.01
    x = np.stack([expm(A * ti) @ np.array([1.0, 0.5]) for ti in t])
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.01)).fit(x, dt=0.01)
    assert m.term_names == ["1", "x0", "x1"]
    c = m.coefficients()
    # the printed equations carry the same coefficients
    for j, eq in enumerate(m.equations(precision=12)):
        # M8c U14 format: signs join terms ("a x0 - b x1 + c"); the constant prints bare
        toks = eq.replace(" - ", " + -").split(" + ")
        parsed = {(p.split(" ", 1) + ["1"])[1]: float(p.split(" ", 1)[0]) for p in toks}
        for i, name in enumerate(m.term_names):
            assert parsed.get(name, 0.0) == pytest.approx(c[i, j], abs=1e-12)
    ref = solve_ivp(lambda _t, z: np.array([1.0, *z]) @ c, (0, 2.0), x[-1], method="DOP853",
                    t_eval=np.arange(1, 201) * 0.01, rtol=1e-12, atol=1e-12)
    f = m._rollout(x[-1], steps=200)
    assert f.states.shape == (200, 2) and f.status.ok          # future samples only
    np.testing.assert_allclose(f.t, ref.t)
    np.testing.assert_allclose(f.states, ref.y.T, atol=1e-9)


@cap("PR-08", "PR-13")
def test_controlled_state_forecast_equals_direct_integration():
    t = np.arange(600) * 0.01
    u = np.sin(t)[:, None]
    sol = solve_ivp(lambda tt, z: -0.5 * z + 2.0 * np.sin(tt), (0, t[-1]), [1.0], t_eval=t,
                    rtol=1e-12, atol=1e-12)
    x = sol.y.T
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.05)).fit(x, dt=0.01, u=u)
    c = m.coefficients()
    tf = np.arange(101) * 0.01
    fut = lambda tt: np.array([np.sin(t[-1] + tt)])   # noqa: E731 - known future input
    f = m._rollout(x[-1], t=tf, u=fut)
    ref = solve_ivp(lambda tt, z: np.array([1.0, z[0], np.sin(t[-1] + tt)]) @ c, (0, 1.0),
                    x[-1], method="DOP853", t_eval=tf[1:], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(f.states, ref.y.T, atol=1e-9)
    with pytest.raises(ValueError, match="control"):
        m._rollout(x[-1], t=tf)


@cap("PR-08", "DSC-04")
def test_discrete_state_forecast_exact_for_linear_map():
    phi = np.array([[0.9, 0.2], [-0.1, 0.8]])
    xs = [np.array(x0) for x0 in ([1.0, 0.0], [0.0, 1.0], [0.5, -0.3])]
    trajs = []
    for x0 in xs:
        x = [x0]
        for _ in range(30):
            x.append(phi @ x[-1])
        trajs.append(np.array(x))
    m = sindy.model.DiscreteSINDy(sindy.Polynomial(1), exact_opt()).fit(trajs)
    np.testing.assert_allclose(m.coefficients()[1:].T, phi, atol=1e-12)
    f = m._rollout(np.array([1.0, 1.0]), steps=20)
    want = [np.array([1.0, 1.0])]
    for _ in range(20):
        want.append(phi @ want[-1])
    np.testing.assert_allclose(f.states, np.array(want[1:]), atol=1e-12)


# ------------------------------------------------------------------ history path
@cap("PR-09")
def test_history_recovers_exact_delay_recursion_of_partially_observed_oscillator():
    x = lin([1.0, 0.0], 300)
    y = x[:, :1]                                     # observe one coordinate only
    phi = expm(A * DT)
    m = lin_hist(2).fit(y, dt=DT)
    assert m.term_names == ["1", "x0[k]", "x0[k-1]"]
    # Cayley–Hamilton: y_{k+1} = tr(Φ) y_k - det(Φ) y_{k-1}
    np.testing.assert_allclose(m.coefficients()[:, 0], [0.0, np.trace(phi), -np.linalg.det(phi)],
                               atol=1e-10)
    f = m._rollout(y[198:200], steps=100)
    assert f.states.shape == (100, 1) and f.status.ok and f.status.n_valid == 100
    np.testing.assert_allclose(f.t, DT * np.arange(1, 101))
    np.testing.assert_allclose(f.states, y[200:300], atol=1e-10)
    # one lag is not enough for a partially observed 2-D linear system
    one = lin_hist(1).fit(y, dt=DT)._rollout(y[199:200], steps=100)
    assert np.max(np.abs(one.states - y[200:300])) > 1e-2


@cap("PR-09", "PR-06", "C3")
def test_history_windows_never_cross_trajectories():
    # disjoint value ranges: a window crossing the boundary would mix small and large values
    a = np.linspace(0.0, 1.0, 20)[:, None]
    b = 100.0 + np.linspace(0.0, 1.0, 25)[:, None]
    rows = [fc.delay_windows(v, 3) for v in (a, b)]
    assert [r[0].shape[0] for r in rows] == [20 - 3, 25 - 3]
    for z, tgt, _ in rows:
        block = np.hstack([z, tgt])
        assert np.all(block < 50) or np.all(block > 50)
    np.testing.assert_array_equal(rows[0][0][0], [a[2, 0], a[1, 0], a[0, 0]])   # newest first
    # the same exact recursion from two initial conditions is fitted exactly on a list ...
    y1, y2 = lin([1.0, 0.0], 120)[:, :1], lin([0.0, -2.0], 90)[:, :1]
    good = lin_hist(2).fit([y1, y2], dt=DT)
    np.testing.assert_allclose(good.predict_next(np.stack([y1[:2], y2[:2]])),
                               np.vstack([y1[2], y2[2]]), atol=1e-12)
    assert good.status.n_samples == (120 - 2) + (90 - 2)
    # ... and the mutation "windows built on the concatenation" is detected: the rows spanning
    # the junction violate the recursion, so the fit is no longer exact
    bad = lin_hist(2).fit(np.vstack([y1, y2]), dt=DT)
    assert np.max(np.abs(bad.coefficients() - good.coefficients())) > 1e-6
    assert bad.status.n_samples == good.status.n_samples + 2      # the two junction windows


@cap("PR-09", "PR-08", "C3")
def test_history_batch_equals_per_member_loop_and_reports_divergence():
    rng = np.random.default_rng(0)
    y = [np.cumsum(rng.standard_normal((80, 2)) * 0.1, axis=0) for _ in range(2)]
    m = sindy.forecasting.HistoryModel(2, sindy.Polynomial(2), sindy.STLSQ(threshold=0.01)).fit(y, dt=0.1)
    wins = np.stack([y[0][-2:], y[1][-2:], y[0][10:12]])
    batch = m._rollout(wins, steps=30)
    assert isinstance(batch, sindy.simulate.BatchForecast) and batch.states.shape == (3, 30, 2)
    for i in range(3):
        one = m._rollout(wins[i], steps=30)
        np.testing.assert_allclose(batch.states[i], one.states, rtol=1e-12, atol=1e-14)
        assert batch.status[i] == one.status
    # a member that diverges is NaN from its first invalid step; the others are unaffected
    sq = sindy.forecasting.HistoryModel(1, sindy.Polynomial(2), exact_opt())
    z = [np.array([0.5])]
    for _ in range(20):
        z.append(np.array([0.9 * z[-1][0] ** 2]))
    sq.fit(np.array(z))
    out = sq._rollout(np.array([[[0.5]], [[5.0]]]), steps=40, max_abs=1e6)
    assert out.status[0].ok and not out.status[1].ok
    n = out.status[1].n_valid
    assert 0 < n < 40 and np.all(np.isnan(out.states[1, n:]))
    assert np.all(np.isfinite(out.states[1, :n]))
    assert out.status[1].t_last_valid == float(n)                     # discrete: step index
    assert "divergence" in out.status[1].message


@cap("PR-09", "PR-13")
def test_history_controls_require_future_inputs():
    rng = np.random.default_rng(1)
    u = rng.standard_normal((200, 1))
    y = np.zeros((200, 1))
    for k in range(199):
        y[k + 1] = 0.6 * y[k] + 0.3 * y[max(k - 1, 0)] * (k > 0) + 0.5 * u[k]
    m = sindy.forecasting.HistoryModel(2, sindy.Polynomial(1), exact_opt()).fit(y, dt=0.1, u=u)
    assert m.term_names == ["1", "x0[k]", "x0[k-1]", "u0[k]"]
    np.testing.assert_allclose(m.coefficients()[:, 0], [0.0, 0.6, 0.3, 0.5], atol=1e-10)
    uf = rng.standard_normal((10, 1))
    f = m._rollout(y[-2:], steps=10, u=uf)
    want, w = [], [y[-2, 0], y[-1, 0]]
    for j in range(10):
        w.append(0.6 * w[-1] + 0.3 * w[-2] + 0.5 * uf[j, 0])
        want.append(w[-1])
    np.testing.assert_allclose(f.states[:, 0], want, atol=1e-10)
    with pytest.raises(ValueError, match="control"):
        m._rollout(y[-2:], steps=10)
    with pytest.raises(ValueError, match="shape"):
        m._rollout(y[-2:], steps=10, u=uf[:5])
    with pytest.raises(ValueError, match="without controls"):
        lin_hist(2).fit(y, dt=0.1).forecast(y[-2:], steps=3, u=uf[:3])


@cap("PR-09", "PR-05")
def test_history_needs_a_regular_grid():
    y = lin([1.0, 0.0], 50)[:, :1]
    t_irr = np.cumsum(np.r_[0.0, np.random.default_rng(2).uniform(0.03, 0.07, 49)])
    with pytest.raises(ValueError, match="regular time grid"):
        lin_hist(2).fit(y, t=t_irr)
    # a uniform t is the same as dt
    a = lin_hist(2).fit(y, t=DT * np.arange(50))
    np.testing.assert_array_equal(a.coefficients(), lin_hist(2).fit(y, dt=DT).coefficients())
    assert a.dt == pytest.approx(DT)
    with pytest.raises(ValueError, match="one sampling step"):
        lin_hist(2).fit([y, y], t=[DT * np.arange(50), 2 * DT * np.arange(50)])
    with pytest.raises(ValueError, match="at least 3"):
        lin_hist(2).fit(y[:2], dt=DT)
    with pytest.raises(ValueError, match="window"):
        lin_hist(2).fit(y, dt=DT)._rollout(y[-3:], steps=2)


@cap("PR-09", "PR-16")
def test_history_summary_reports_lags_and_feature_growth():
    y = lin([1.0, 0.0], 100)
    m = sindy.forecasting.HistoryModel(3, sindy.Polynomial(2)).fit(y, dt=DT)
    s = m.summary()
    assert "lags L=3" in s and "D=2" in s and "P=28" in s and "L=1: 6" in s
    assert m.n_features == 28 and "x1[k-2]" in m.term_names
    assert len(m.equations()) == 2
    with pytest.raises(sindy.NotFittedError):
        sindy.forecasting.HistoryModel(2).coefficients()


# ------------------------------------------------------------------ direct (experimental)
@pytest.fixture
def fresh_warning(monkeypatch):
    monkeypatch.setattr(fc, "_WARNED", set())


@cap("PR-11")
def test_direct_warns_once_and_equals_history_at_h1(fresh_warning):
    with pytest.warns(fc.ExperimentalWarning, match="experimental"):
        sindy.forecasting.DirectForecaster(horizons=[1])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = sindy.forecasting.DirectForecaster(horizons=range(1, 4), lags=2, library=sindy.Polynomial(2),
                                   optimizer=sindy.STLSQ(threshold=0.01))
    rng = np.random.default_rng(3)
    y = [np.cumsum(rng.standard_normal((60, 1)) * 0.1, axis=0) for _ in range(2)]
    d.fit(y, dt=0.1)
    h = sindy.forecasting.HistoryModel(2, sindy.Polynomial(2), sindy.STLSQ(threshold=0.01)).fit(y, dt=0.1)
    np.testing.assert_array_equal(d.coefficients[1], h.coefficients())
    np.testing.assert_allclose(d.forecast(y[0][-2:], steps=1).states,
                               h._rollout(y[0][-2:], steps=1).states, rtol=1e-14)


@cap("PR-11")
def test_direct_exact_for_linear_map_at_all_horizons(fresh_warning):
    phi = expm(A * DT)
    xs = [lin(x0, 80) for x0 in ([1.0, 0.0], [0.0, 1.0], [0.3, -0.7])]
    with pytest.warns(fc.ExperimentalWarning):
        d = sindy.forecasting.DirectForecaster(range(1, 11), lags=1, library=sindy.Polynomial(1),
                                   optimizer=exact_opt()).fit(xs, dt=DT)
    for hz in range(1, 11):
        np.testing.assert_allclose(d.coefficients[hz][1:].T, np.linalg.matrix_power(phi, hz),
                                   atol=1e-10)
    x0 = np.array([[0.2, 0.9]])
    f = d.forecast(x0, steps=10)
    np.testing.assert_allclose(f.states, lin(x0[0], 11)[1:], atol=1e-10)
    np.testing.assert_allclose(f.t, DT * np.arange(1, 11))
    assert f.status.ok and d.n_windows[10] == 3 * (80 - 10)
    batch = d.forecast(np.stack([x0, x0 * 2]))
    np.testing.assert_allclose(batch.states[1], 2 * f.states, atol=1e-10)
    with pytest.raises(ValueError, match="largest fitted horizon"):
        d.forecast(x0, steps=11)


@cap("PR-11")
def test_direct_window_count_guard(fresh_warning):
    with pytest.warns(fc.ExperimentalWarning):
        d = sindy.forecasting.DirectForecaster(horizons=[1, 20], lags=2, library=sindy.Polynomial(2))
    y = lin([1.0, 0.0], 40)          # P = 15 for 4 inputs: 2·P = 30 windows needed
    with pytest.raises(ValueError, match=r"horizon 20: 19 training window\(s\) for P=15"):
        d.fit(y, dt=DT)


# ------------------------------------------------------------------ baselines
@cap("PR-09")
def test_persistence_is_last_value():
    y = lin([1.0, 0.0], 30)
    p = Persistence().fit(y, dt=DT)
    f = p.forecast(y[-1:], steps=5)
    np.testing.assert_array_equal(f.states, np.tile(y[-1], (5, 1)))
    np.testing.assert_allclose(f.t, DT * np.arange(1, 6))
    b = p.forecast(np.stack([y[-1:], y[:1]]), steps=3)
    np.testing.assert_array_equal(b.states[1], np.tile(y[0], (3, 1)))


@cap("PR-09")
def test_linear_ar_exact_and_within_trajectories():
    def ar(y0, y1, n):
        y = [y0, y1]
        for _ in range(n - 2):
            y.append(0.3 + 1.5 * y[-1] - 0.7 * y[-2])
        return np.array(y)[:, None]
    y1, y2 = ar(1.0, 0.0, 60), ar(-2.0, 3.0, 45)
    m = LinearAR(order=2).fit([y1, y2])
    assert m.term_names == ["1", "x0[k]", "x0[k-1]"]
    np.testing.assert_allclose(m.coefficients()[:, 0], [0.3, 1.5, -0.7], atol=1e-10)
    np.testing.assert_allclose(m.forecast(y1[-2:], steps=10).states,
                               ar(y1[-2, 0], y1[-1, 0], 12)[2:], atol=1e-9)
    # the concatenation (crossing windows) is not exact: the list fit really is per trajectory
    cross = LinearAR(order=2).fit(np.vstack([y1, y2]))
    assert np.max(np.abs(cross.coefficients() - m.coefficients())) > 1e-6
    # ridge: independent closed form with an unpenalized intercept
    rng = np.random.default_rng(4)
    yn = y1 + 0.05 * rng.standard_normal(y1.shape)
    r = LinearAR(order=2, alpha=0.5).fit(yn)
    z, tgt, _ = fc.delay_windows(yn, 2)
    a = np.hstack([np.ones((len(z), 1)), z])
    pen = np.diag([0.0, 0.5, 0.5])
    np.testing.assert_allclose(r.coefficients(), np.linalg.solve(a.T @ a + pen, a.T @ tgt),
                               rtol=1e-8)
    # rank deficient (constant data): finite, rank reported
    c = LinearAR(order=2).fit(np.full((20, 1), 2.0))
    assert np.all(np.isfinite(c.forecast(np.full((2, 1), 2.0), steps=3).states))
    assert "rank 1 of 3" in c.summary()


# ------------------------------------------------------------------ context path
def _ctx(n=200):
    return lin([1.0, 0.5], n)


@cap("PR-10", "PR-20")
def test_context_forecast_reads_only_the_context():
    full = lin([1.0, 0.5], 300)
    ctx = full[:200]                                  # a view into the larger array
    lib = sindy.Polynomial(1)
    r1 = sindy.forecasting.forecast(ctx, horizon=50, dt=DT, library=lib)
    full[200:] += 123.0                               # perturb the hypothetical future in place
    r2 = sindy.forecasting.forecast(ctx, horizon=50, dt=DT, library=lib)
    np.testing.assert_array_equal(r1.states, r2.states)
    np.testing.assert_array_equal(r1.model.coefficients(), r2.model.coefficients())
    # identical to fitting on the context and forecasting from its last state
    m = sindy.SINDy(lib).fit(ctx, dt=DT)
    np.testing.assert_array_equal(r1.states, m._rollout(ctx[-1], steps=50).states)
    np.testing.assert_allclose(r1.t, 199 * DT + DT * np.arange(1, 51))   # future samples only
    assert r1.states.shape == (50, 2) and r1.ok and r1.kind == "state"
    assert not r1.tuned and not r1.fallback and r1.selection is None
    lat = r1.latency
    assert lat.fit > 0 and lat.rollout > 0 and lat.tune == 0.0
    assert lat.total == pytest.approx(lat.fit + lat.rollout)
    assert set(lat.as_dict()) == {"fit", "tune", "rollout", "total"}


@cap("PR-10", "PR-09", "DSC-04")
def test_context_history_and_discrete_kinds_match_manual_fit():
    ctx = _ctx()[:, :1]
    r = sindy.forecasting.forecast(ctx, horizon=40, dt=DT, kind="history", lags=2,
                       library=sindy.Polynomial(1), optimizer=exact_opt())
    h = lin_hist(2).fit(ctx, dt=DT)
    np.testing.assert_array_equal(r.states, h._rollout(ctx[-2:], steps=40).states)
    np.testing.assert_allclose(r.states, lin([1.0, 0.5], 240)[200:, :1], atol=1e-10)
    assert isinstance(r.model, sindy.forecasting.HistoryModel) and r.model.lags == 2
    d = sindy.forecasting.forecast(_ctx(), horizon=5, kind="discrete", library=sindy.Polynomial(1),
                       optimizer=exact_opt())
    np.testing.assert_allclose(d.t, 199.0 + np.arange(1, 6))
    np.testing.assert_allclose(d.states, lin([1.0, 0.5], 205)[200:], atol=1e-10)
    assert sindy.forecasting.forecast(ctx, horizon=3, dt=DT, kind="history").model.lags == fc.DEFAULT_LAGS


@cap("PR-10")
def test_context_batch_equals_per_context_loop():
    ctxs = np.stack([lin(x0, 150) for x0 in ([1.0, 0.0], [0.0, 2.0], [-1.0, 0.4])])
    lib = sindy.Polynomial(1)
    b = sindy.forecasting.forecast(ctxs, horizon=20, dt=DT, library=lib)
    assert isinstance(b, sindy.forecasting.BatchContextForecast) and len(b) == 3
    assert b.states.shape == (3, 20, 2) and b.t.shape == (3, 20) and b.ok
    for i in range(3):
        one = sindy.forecasting.forecast(ctxs[i], horizon=20, dt=DT, library=lib)
        np.testing.assert_array_equal(b[i].states, one.states)
        np.testing.assert_array_equal(b.models[i].coefficients(), one.model.coefficients())
    lst = sindy.forecasting.forecast([c for c in ctxs[:2]] + [ctxs[2][:100]], horizon=20, dt=DT, library=lib)
    np.testing.assert_array_equal(lst.states[0], b.states[0])
    np.testing.assert_allclose(lst.t[2], 99 * DT + DT * np.arange(1, 21))   # own last sample
    assert all(l.fit > 0 and l.rollout > 0 for l in b.latency) and b.fallback == (False,) * 3


@cap("PR-10", "PR-13")
def test_context_controls_need_future_inputs():
    t = np.arange(301) * 0.01
    u = np.cos(t)[:, None]
    x = solve_ivp(lambda tt, z: -z + np.cos(tt), (0, 3.0), [0.5], t_eval=t, rtol=1e-12,
                  atol=1e-12).y.T
    ctx, uc, uf = x[:200], u[:200], u[200:250]
    with pytest.raises(ValueError, match="u_future"):
        sindy.forecasting.forecast(ctx, horizon=50, dt=0.01, u=uc)
    with pytest.raises(ValueError, match="without context controls"):
        sindy.forecasting.forecast(ctx, horizon=50, dt=0.01, u_future=uf)
    r = sindy.forecasting.forecast(ctx, horizon=50, dt=0.01, u=uc, u_future=uf, library=sindy.Polynomial(1))
    m = sindy.SINDy(sindy.Polynomial(1)).fit(ctx, dt=0.01, u=uc)
    np.testing.assert_array_equal(r.states, m._rollout(ctx[-1], steps=50, u=u[199:250]).states)
    np.testing.assert_allclose(r.states, x[200:250], atol=1e-4)
    rh = sindy.forecasting.forecast(ctx, horizon=50, dt=0.01, u=uc, u_future=uf, kind="history", lags=1,
                        library=sindy.Polynomial(1))
    hm = sindy.forecasting.HistoryModel(1, sindy.Polynomial(1)).fit(ctx, dt=0.01, u=uc)
    np.testing.assert_array_equal(rh.states, hm._rollout(ctx[-1:], 50, u=u[199:249]).states)


@cap("PR-10")
def test_context_argument_errors():
    ctx = _ctx(50)
    t_irr = np.cumsum(np.r_[0.0, np.random.default_rng(5).uniform(0.03, 0.07, 49)])
    with pytest.raises(ValueError, match="regular grid"):
        sindy.forecasting.forecast(ctx, horizon=5, t=t_irr)
    with pytest.raises(ValueError, match="dt= or t="):
        sindy.forecasting.forecast(ctx, horizon=5)
    with pytest.raises(ValueError, match="no dt"):
        sindy.forecasting.forecast(ctx, horizon=5, dt=DT, kind="discrete")
    with pytest.raises(ValueError, match="lags applies"):
        sindy.forecasting.forecast(ctx, horizon=5, dt=DT, lags=2)
    with pytest.raises(ValueError, match="horizon"):
        sindy.forecasting.forecast(ctx, horizon=0, dt=DT)
    with pytest.raises(ValueError, match="kind"):
        sindy.forecasting.forecast(ctx, horizon=5, dt=DT, kind="direct")
    # a uniform t gives the same forecast as dt, with absolute times
    r = sindy.forecasting.forecast(ctx, horizon=5, t=10.0 + DT * np.arange(50))
    np.testing.assert_allclose(r.states, sindy.forecasting.forecast(ctx, horizon=5, dt=DT).states, rtol=1e-12)
    np.testing.assert_allclose(r.t, 10.0 + DT * np.arange(50, 55))


@cap("PR-10", "PR-15")
def test_context_tune_hook(monkeypatch):
    ctx = _ctx(120)
    real = getattr(getattr(sindy, "select", None), "tune_context", None)
    if real is None:
        with pytest.raises(NotImplementedError, match="selection"):
            sindy.forecasting.forecast(ctx, horizon=5, dt=DT, tune=True)
    seen = {}

    def tune_context(context, **kw):
        seen["context"], seen["kw"] = context.copy(), kw
        return (sindy.SINDy(sindy.Polynomial(1)).fit(context, dt=kw["dt"]), {"rule": "fake"},
                "context too short for a reliable split; frozen defaults")

    monkeypatch.setattr(sindy, "select", types.SimpleNamespace(tune_context=tune_context),
                        raising=False)
    monkeypatch.setitem(sys.modules, "sindy.select", sindy.select)
    r = sindy.forecasting.forecast(ctx, horizon=5, dt=DT, tune=True)
    np.testing.assert_array_equal(seen["context"], ctx)          # only the context is passed
    assert seen["kw"]["kind"] == "state" and seen["kw"]["dt"] == DT
    assert r.fallback and "frozen defaults" in r.message and not r.tuned
    assert r.selection == {"rule": "fake"} and r.latency.tune > 0 and r.latency.fit == 0.0


def test_control_range_error_is_public():
    """docs/guide/controls.md names it; it must be importable from the package (tutorial 06)."""
    import sindy.controls
    assert sindy.controls.ControlRangeError is sindy.controls.ControlRangeError
    assert issubclass(sindy.controls.ControlRangeError, ValueError)
