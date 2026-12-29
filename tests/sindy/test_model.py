"""M3 gate fixtures: analytic linear and nonlinear systems, held-out rollout, model API."""
import io as _io
import json

import numpy as np
import pytest
from scipy.linalg import expm

import sindy

cap = pytest.mark.cap

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])           # damped linear oscillator x' = A x


def linear_traj(x0, t):
    return np.stack([expm(A * ti) @ x0 for ti in t])


MU, LAM = -0.1, -1.0                                   # x' = MU x, y' = LAM (y - x^2)


def slow_manifold(x0, y0, t):
    c = LAM * x0 ** 2 / (LAM - 2 * MU)
    x = x0 * np.exp(MU * t)
    y = (y0 - c) * np.exp(LAM * t) + c * np.exp(2 * MU * t)
    return np.stack([x, y], 1)


def slow_manifold_true():
    xi = np.zeros((6, 2))          # terms: 1 x y x^2 xy y^2
    xi[1, 0] = MU
    xi[2, 1], xi[3, 1] = LAM, -LAM
    return xi


# ------------------------------------------------------------------ gate: analytic fixtures
@cap("MOD-01", "MOD-02", "MOD-04", "PR-07", "PR-20")
def test_linear_analytic_exact_derivatives():
    t = np.arange(0, 10, 0.01)
    x = linear_traj(np.array([2.0, 0.0]), t)
    m = sindy.fit(x, dt=0.01, x_dot=x @ A.T, library=sindy.Polynomial(1),
                  optimizer=sindy.STLSQ(threshold=0.05))
    np.testing.assert_allclose(m.coefficients(), np.vstack([[0, 0], A.T]), atol=1e-11)
    assert m.term_names == ["1", "x0", "x1"] and m.coefficients().shape == (3, 2)


@cap("MOD-02", "DIF-03")
def test_linear_analytic_finite_difference():
    t = np.arange(0, 10, 0.01)
    x = linear_traj(np.array([2.0, 0.0]), t)
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(x, dt=0.01)
    true = np.zeros((6, 2)); true[1:3] = A.T
    np.testing.assert_allclose(m.coefficients(), true, atol=1e-6)
    np.testing.assert_array_equal(m.support(), true != 0)


@cap("MOD-02", "LIB-07", "OPT-08")
def test_nonlinear_analytic_slow_manifold():
    t = np.arange(0, 8, 0.005)
    x = slow_manifold(1.5, -0.5, t)
    # alpha small: with the default ridge alpha=0.05 the ridge spreads weight onto the 1 and x
    # columns (correlated with x^2 near the slow manifold) and keeps them in the support, while
    # the unbiased refit sets them to ~1e-11. PySINDy behaves identically (same algorithm).
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.02, alpha=1e-6),
                    sindy.FiniteDifference(order=4)).fit(x, dt=0.005)
    np.testing.assert_array_equal(m.support(), slow_manifold_true() != 0)
    np.testing.assert_allclose(m.coefficients(), slow_manifold_true(), atol=1e-6)


@cap("MOD-02", "OPT-12", "OPT-28")
def test_nonlinear_sr3_and_linear_lasso():
    """SR3-L0 recovers the nonlinear system. Lasso is checked on the linear system: near the slow
    manifold y ~ x^2, so the L1 irrepresentable condition fails and Lasso support recovery is not
    expected there (a property of the method, verified separately)."""
    t = np.arange(0, 8, 0.005)
    x = slow_manifold(1.5, -0.5, t)
    xd = np.stack([MU * x[:, 0], LAM * (x[:, 1] - x[:, 0] ** 2)], 1)
    m = sindy.SINDy(sindy.Polynomial(2), sindy.SR3(lam=sindy.SR3.l0_weight(0.02), max_iter=500,
                                                   unbias=True)).fit(x, dt=0.005, x_dot=xd)
    assert np.max(np.abs(m.coefficients() - slow_manifold_true())) < 1e-6
    t = np.arange(0, 10, 0.01)
    xl = linear_traj(np.array([2.0, 0.0]), t)
    m = sindy.SINDy(sindy.Polynomial(2), sindy.Lasso(alpha=1e-3, tol=1e-8, unbias=True))
    m.fit(xl, dt=0.01, x_dot=xl @ A.T)
    true = np.zeros((6, 2)); true[1:3] = A.T
    np.testing.assert_array_equal(m.support(), true != 0)
    np.testing.assert_allclose(m.coefficients(), true, atol=1e-10)


# ------------------------------------------------------------------ gate: held-out rollout
@cap("SIM-01", "PR-08", "PR-14")
def test_held_out_initial_condition_rollout_linear():
    t = np.arange(0, 10, 0.01)
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(linear_traj(np.array([2.0, 0.0]), t), dt=0.01)
    x0 = np.array([-0.7, 1.3])                                  # not in training data
    f = m._rollout(x0, steps=1000)
    truth = linear_traj(x0, 0.01 * np.arange(1, 1001))
    assert f.status.ok and f.states.shape == (1000, 2)
    np.testing.assert_allclose(f.t, 0.01 * np.arange(1, 1001))
    assert np.max(np.abs(f.states - truth)) < 1e-5


@cap("SIM-01", "PR-08")
def test_held_out_initial_condition_rollout_nonlinear():
    t = np.arange(0, 8, 0.005)
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.02, alpha=1e-6),
                    sindy.FiniteDifference(order=4)).fit(slow_manifold(1.5, -0.5, t), dt=0.005)
    tt = np.linspace(0, 10, 201)
    f = m._rollout([-0.8, 2.0], t=tt, include_initial=True)
    assert f.status.ok and np.max(np.abs(f.states - slow_manifold(-0.8, 2.0, tt))) < 1e-5
    f4 = m._rollout([-0.8, 2.0], t=tt, method="rk4", include_initial=True)
    assert np.max(np.abs(f4.states - slow_manifold(-0.8, 2.0, tt))) < 1e-4


@cap("PR-12", "SIM-01", "C5")
def test_forecast_failure_is_reported_not_truncated():
    """x' = x^2 from x0=1 blows up at t=1; PySINDy returns silently truncated output (CA-5.1)."""
    t = np.linspace(0, 0.5, 501)
    x = (1 / (1 - t))[:, None]
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.1)).fit(x, t=t, x_dot=x ** 2)
    f = m._rollout([1.0], t=np.linspace(0, 2, 41))
    assert not f.status.ok and f.status.t_last_valid < 1.0
    assert f.states.shape == (40, 1) and np.isnan(f.states[-1, 0])
    assert np.all(np.isfinite(f.states[:f.status.n_valid]))
    assert np.all(np.isnan(f.states[f.status.n_valid:]))


@cap("PR-14", "MOD-03")
def test_sparse_rhs_matches_predict_derivative():
    rng = np.random.default_rng(0)
    for lib in (sindy.Polynomial(3), sindy.Polynomial(2) + sindy.Fourier(1)):
        m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.0))
        x = rng.standard_normal((80, 3))
        m.fit(x, dt=0.1, x_dot=rng.standard_normal((80, 3)))
        f = m.rhs()
        pred = m.predict_derivative(x)
        np.testing.assert_allclose(np.array([f(0.0, xi) for xi in x]), pred, rtol=1e-11, atol=1e-11)


# ------------------------------------------------------------------ model API
@cap("PRT-01", "PRT-02", "MOD-05", "LIB-16")
def test_equations_and_print_format():
    t = np.arange(0, 10, 0.01)
    m = sindy.fit(linear_traj(np.array([2.0, 0.0]), t), dt=0.01, x_dot=linear_traj(
        np.array([2.0, 0.0]), t) @ A.T, library=sindy.Polynomial(1), feature_names=["x", "y"],
        optimizer=sindy.STLSQ(threshold=0.05))   # |true coefficient| 0.1 must not sit at the threshold
    assert m.equations() == ["-0.100 x +  2.000 y", "-2.000 x + -0.100 y"]
    buf = _io.StringIO()
    m.print(file=buf)
    assert buf.getvalue() == "x' = -0.100 x +  2.000 y\ny' = -2.000 x + -0.100 y\n"
    buf = _io.StringIO()
    m.print(lhs=["dx/dt", "dy/dt"], precision=1, file=buf)
    assert buf.getvalue().startswith("dx/dt = -0.1 x +  2.0 y")
    assert m.feature_names == ["x", "y"]


@cap("PR-16", "PRT-01", "DIA-01", "C5")
def test_summary_reports_hidden_terms_and_status():
    x = np.random.default_rng(0).standard_normal((100, 2))
    xd = x @ np.array([[1.0, 0.0001], [0.0, -2.0]])
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.0)).fit(x, dt=0.1, x_dot=xd)
    s = m.summary()
    assert "hidden by rounding" in s and "converged" in s and "rank" in s
    assert m.status.ok and m.status.derivatives_supplied


@cap("MOD-09")
def test_not_fitted_errors():
    m = sindy.SINDy()
    for attr in ("terms", "term_names", "status", "complexity"):
        with pytest.raises(sindy.NotFittedError):
            getattr(m, attr)
    for method in (m.coefficients, m.support):
        with pytest.raises(sindy.NotFittedError):
            method()
    with pytest.raises(sindy.NotFittedError):
        m.equations()
    with pytest.raises(sindy.NotFittedError):
        m.predict_derivative(np.ones((3, 2)))
    # M7-R20: the simulate/forecast side of the guard (upstream: simulate, predict, coefficients)
    for call in (lambda: m._rollout([0.1, 0.2], steps=5), lambda: m.rhs(0.0, [0.1, 0.2]),
                 lambda: m.rollout_error(np.ones((5, 2)), dt=0.1),
                 lambda: m.score(np.ones((5, 2)), dt=0.1), m.summary):
        with pytest.raises(sindy.NotFittedError):
            call()
    from sindy.compat import pysindy as ps
    p = ps.SINDy()
    for call in (lambda: p.simulate([0.1, 0.2], t=np.linspace(0, 1, 5)),
                 lambda: p.predict(np.ones((3, 2))), p.coefficients):
        with pytest.raises(sindy.NotFittedError):
            call()


@cap("DAT-02", "DAT-03", "DIF-05", "MOD-02", "C1")
def test_time_arguments():
    t = np.linspace(0, 1, 101)
    x = np.stack([t, t ** 2], 1)
    a = sindy.fit(x, dt=0.01).coefficients()
    b = sindy.fit(x, t=t).coefficients()
    np.testing.assert_allclose(a, b, atol=1e-10)
    with pytest.raises(ValueError, match="need the sampling"):
        sindy.fit(x)
    with pytest.raises(ValueError, match="exactly one"):
        sindy.fit(x, dt=0.01, t=t)
    stretched = t ** 1.5                     # irregular grid (M4): accepted, never "uniform"
    m = sindy.fit(x, t=stretched)
    assert m.dt is None and m.status.irregular == (0,)


@cap("DAT-01", "DAT-08", "C1")
def test_input_validation():
    with pytest.raises(ValueError, match="non-finite"):
        sindy.fit(np.array([[1.0, np.nan], [2, 3], [4, 5]]), dt=1.0)
    with pytest.raises(NotImplementedError, match="DAT-09"):
        sindy.fit(np.ones((2, 4, 5, 2)), dt=1.0)                # PDE layout (M5)
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0)).fit(np.arange(10.0), dt=1.0)
    assert m.coefficients().shape == (2, 1)                       # 1-D input = one state variable
    with pytest.raises(ValueError, match="feature_names"):
        sindy.fit(np.ones((10, 2)) * np.arange(10)[:, None], dt=1.0, feature_names=["a"])


@cap("DAT-06")
def test_supplied_derivatives_validated_and_skip_smoothing():
    x = np.random.default_rng(1).standard_normal((50, 2))
    with pytest.raises(ValueError, match="shape"):
        sindy.fit(x, dt=0.1, x_dot=np.ones((49, 2)))
    m = sindy.SINDy(differentiation=sindy.SmoothedFiniteDifference()).fit(x, dt=0.1, x_dot=x)
    assert not m.status.regressed_on_smoothed and m.status.derivatives_supplied


@cap("DAT-07", "Q-12")
def test_smoothed_state_regression_is_recorded():
    t = np.arange(0, 10, 0.01)
    x = linear_traj(np.array([2.0, 0.0]), t) + 1e-3 * np.random.default_rng(2).standard_normal((1000, 2))
    m = sindy.SINDy(differentiation=sindy.SmoothedFiniteDifference()).fit(x, dt=0.01)
    assert m.status.regressed_on_smoothed and "smoothed state" in m.summary()


@cap("MOD-07", "PR-30")
def test_score_and_rollout_error():
    t = np.arange(0, 10, 0.01)
    x = linear_traj(np.array([2.0, 0.0]), t)
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(x, dt=0.01)
    assert m.score(x, dt=0.01) > 0.999999
    assert m.score(x, dt=0.01, x_dot=x @ A.T) > 0.999999
    xv = linear_traj(np.array([0.3, -1.0]), t)
    e = m.rollout_error(xv, dt=0.01)
    assert e["ok"] and e["rmse"] < 1e-5 and e["n_valid"] == 1000
    assert sindy.model.r2_score([[1.0], [2.0], [3.0]], [[1.0], [2.0], [3.0]]) == 1.0
    assert sindy.model.rmse(np.zeros((2, 2)), np.ones((2, 2))) == 1.0


@cap("DAT-04", "DAT-05", "C3", "C4")
def test_pooled_trajectories_equal_stacked_regression():
    """Early M3 delivery of the pooled `shared` mode: derivatives within each trajectory."""
    t1, t2 = np.arange(0, 5, 0.01), np.arange(0, 3, 0.02)
    x1, x2 = linear_traj(np.array([2.0, 0.0]), t1), linear_traj(np.array([-1.0, 1.0]), t2)
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.05)).fit([x1, x2], dt=[0.01, 0.02])
    fd = sindy.FiniteDifference()
    theta = np.vstack([sindy.Polynomial(2).transform(x) for x in (x1, x2)])
    y = np.vstack([fd(x1, 0.01), fd(x2, 0.02)])
    ref = sindy.STLSQ(threshold=0.05).fit(theta, y).coef
    np.testing.assert_array_equal(m.coefficients(), ref)
    assert m.status.n_trajectories == 2 and m.status.n_samples == len(t1) + len(t2)
    m2 = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.05)).fit([x1, x2], t=[t1, t2])
    np.testing.assert_allclose(m2.coefficients(), ref, atol=1e-9)


@cap("PR-17", "INT-07", "C8")
def test_save_load_round_trip(tmp_path):
    t = np.arange(0, 8, 0.005)
    x = slow_manifold(1.5, -0.5, t)
    for lib in (sindy.Polynomial(2), sindy.Polynomial(2) + sindy.Fourier(2)):
        for opt in (sindy.STLSQ(threshold=0.02), sindy.SR3(lam=1e-4), sindy.Lasso(alpha=1e-5)):
            m = sindy.SINDy(lib, opt, sindy.FiniteDifference(order=4)).fit(x, dt=0.005, time_unit="s")
            p = sindy.save(m, tmp_path / "m.json")
            m2 = sindy.load(p)
            np.testing.assert_array_equal(m2.coefficients(), m.coefficients())       # bit-exact
            assert m2.terms == m.terms and m2.term_names == m.term_names
            np.testing.assert_array_equal(m2.predict_derivative(x[:50]), m.predict_derivative(x[:50]))
            assert m2.equations() == m.equations()
            assert json.dumps(m2.status.as_dict()) == json.dumps(m.status.as_dict())
            assert m2.optimizer == m.optimizer and m2.dt == m.dt


@cap("PR-17", "C8")
def test_load_custom_library_requires_library(tmp_path):
    lib = sindy.Custom([np.sin])
    x = np.random.default_rng(3).standard_normal((40, 2))
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0)).fit(x, dt=0.1, x_dot=np.sin(x))
    p = sindy.save(m, tmp_path / "c.json")
    with pytest.raises(ValueError, match="library="):
        sindy.load(p)
    m2 = sindy.load(p, library=lib)
    np.testing.assert_array_equal(m2.coefficients(), m.coefficients())
    with pytest.raises(ValueError, match="terms do not match"):
        sindy.load(p, library=sindy.Custom([np.sin, np.cos]))


@cap("PR-08")
def test_forecast_argument_errors():
    m = sindy.fit(np.random.default_rng(0).standard_normal((30, 2)), dt=0.1)
    assert m._rollout(np.ones((3, 2)), steps=3).states.shape == (3, 3, 2)   # batched (M4)
    with pytest.raises(ValueError):
        m._rollout(np.ones(2))
    with pytest.raises(ValueError):
        m._rollout(np.ones(3), steps=3)


@cap("INT-01", "MOD-08")
def test_params_and_fitted_metadata():
    m = sindy.SINDy(sindy.Polynomial(3), sindy.SR3(lam=0.1), sindy.FiniteDifference(order=4))
    p = m.params()
    assert p["library"]["degree"] == 3 and p["optimizer"]["lam"] == 0.1
    m.fit(np.random.default_rng(0).standard_normal((30, 2)), dt=0.1)
    assert m.dt == 0.1 and len(m.terms) == 10 and m.coefficients().shape == (10, 2)
    c = m.coefficients()
    c[:] = 99.0
    assert not np.any(m.coefficients() == 99.0)                    # returned copies


@pytest.mark.cap("PR-19", "OPT-03")
def test_normalization_exposed_and_equations_in_physical_units():
    """Column norms are reported on the status; coefficients and equations are in physical units;
    the time unit is recorded and printed."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((400, 2)) * np.array([100.0, 0.01])
    xi = np.array([[0.0, 0.0], [0.5, 0.0], [0.0, -300.0]])        # x0' = 0.5 x0, x1' = -300 x1
    lib = sindy.Polynomial(1)
    x_dot = lib.transform(x) @ xi
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=1e-3, alpha=0.0, normalize_columns=True)).fit(
        x, dt=0.1, x_dot=x_dot, time_unit="s")
    theta = lib.transform(x)
    np.testing.assert_allclose(m.status.solver.column_scale, np.linalg.norm(theta, axis=0))
    np.testing.assert_allclose(m.coefficients(), xi, atol=1e-9)
    assert m.equations() == [" 0.500 x0", "-300.000 x1"]     # upstream sign padding
    assert m.time_unit == "s" and "dt=0.1 s" in m.summary()


@pytest.mark.cap("SIM-01", "PR-12", "C4", "C5")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("method", ["LSODA", "RK45", "RK23", "DOP853", "Radau", "BDF", "rk4"])
def test_simulate_non_finite_rhs_reports_failure_without_hanging(method):
    """Review M3-M-2: NaN at x0 (log of a negative state) and NaN mid-run (sqrt past zero)."""
    t = np.linspace(0, 1, 11)
    f = sindy.simulate.simulate(lambda _t, x: np.log(x), [-1.0], t, method=method)
    assert not f.status.ok and f.status.n_valid == 1 and f.status.t_last_valid == 0.0
    assert f.states[0, 0] == -1.0 and np.all(np.isnan(f.states[1:]))
    g = sindy.simulate.simulate(lambda _t, x: -np.sqrt(x), [0.2], np.linspace(0, 2, 21), method=method)
    assert not g.status.ok and 1 <= g.status.n_valid < 21
    assert np.all(np.isfinite(g.states[: g.status.n_valid])) and np.all(np.isnan(g.states[g.status.n_valid:]))
    assert g.status.t_last_valid == g.t[g.status.n_valid - 1]


@pytest.mark.cap("SIM-01")
def test_simulate_rejects_x0_beyond_bound():
    with pytest.raises(ValueError, match="max_abs"):
        sindy.simulate.simulate(lambda _t, x: -x, [1e11], np.linspace(0, 1, 5))


@pytest.mark.cap("INT-07", "PR-07", "C8")
def test_load_never_substitutes_differentiation_and_checks_shapes(tmp_path):
    """Review M3-M-3."""
    import json
    t = np.arange(0, 5, 0.01)
    x = np.stack([np.sin(t), np.cos(t)], 1)
    sfd = sindy.SmoothedFiniteDifference(smoother=lambda v: v)
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.1), sfd).fit(x, dt=0.01)
    p = sindy.save(m, tmp_path / "m.json")
    with pytest.raises(ValueError, match="differentiation="):
        sindy.load(p)
    assert sindy.load(p, differentiation=sfd).differentiation is sfd
    doc = json.loads(p.read_text())
    doc["differentiation"] = {"type": "spectral"}
    (tmp_path / "s.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="spectral"):
        sindy.load(tmp_path / "s.json")
    doc = json.loads(p.read_text())
    doc["coefficients"] = doc["coefficients"][:-1]
    (tmp_path / "c.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="do not match"):
        sindy.load(tmp_path / "c.json", differentiation=sfd)


@pytest.mark.cap("SIM-01")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("method", ["RK45", "DOP853", "LSODA"])
def test_simulate_completes_when_only_trial_stages_are_non_finite(method):
    """Review M3-M-2b: a NaN *trial* stage must be left to SciPy's step rejection (solve_ivp
    completes these), not abort the rollout."""
    from scipy.integrate import solve_ivp
    t = np.linspace(0, 1, 21)
    for rhs in (lambda _t, x: -50 * np.exp(np.log(x)), lambda _t, x: -10 * x + 0 * np.sqrt(x)):
        ref = solve_ivp(rhs, (0, 1), [1.0], t_eval=t, method=method, rtol=1e-8, atol=1e-10)
        f = sindy.simulate.simulate(rhs, [1.0], t, method=method, rtol=1e-8, atol=1e-10)
        if ref.success:
            assert f.status.ok, f.status.message
            np.testing.assert_allclose(f.states[:, 0], ref.y[0], rtol=1e-12, atol=1e-14)


@pytest.mark.cap("SIM-01", "C4")
def test_simulate_propagates_user_rhs_errors():
    """Review M3-m-9: a bug in the rhs raises instead of being reported as a rollout failure."""
    bad = lambda _t, x: np.ones(3) @ np.ones((2, 2))  # noqa: E731 - shape error
    for method in ("RK45", "Radau", "rk4"):
        with pytest.raises(ValueError):
            sindy.simulate.simulate(bad, [1.0, 2.0], np.linspace(0, 1, 5), method=method)
