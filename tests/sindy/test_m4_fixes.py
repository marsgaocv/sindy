"""Regression tests for M4 findings: D-0011 gate (results/reports/m4_d0011_verify.md),
CI-1..CI-5 of research/upstream/REPLAY_RECONCILIATION_M4.md."""
import warnings

import numpy as np
import pytest

import sindy
from sindy import optimizers as O
from sindy.compat import pysindy as ps


@pytest.mark.cap("OPT-03", "C5")
def test_d0011_rank_knife_edge_goes_to_svd():
    # exact κ(Θ_S) = 10000.00001 > 1e4: the old gate took Cholesky (criterion D1)
    rng = np.random.default_rng(100)
    u, _ = np.linalg.qr(rng.standard_normal((300, 6)))
    v, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    A = (u * np.r_[np.logspace(0, -3, 5), 1e-4 / (1 + 1e-9)]) @ v.T
    y = A @ np.ones((6, 1))
    assert O._solve_block(A, y, O._gram(A, y), np.ones(6, bool), [0], 0.05)[3] == "svd"


@pytest.mark.cap("OPT-03", "C5")
def test_d0011_cond_knife_edge_goes_to_svd():
    # exact cond(G) = 1e6·(1 + 1e-14) at α = 0, N = k = 3 (criterion D1)
    rng = np.random.default_rng(0)
    u, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    v, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    B = (u * np.logspace(0, -3, 3)) @ v.T
    y = B @ np.ones((3, 1))
    assert O._solve_block(B, y, O._gram(B, y), np.ones(3, bool), [0], 0.0)[3] == "svd"


@pytest.mark.cap("OPT-03", "C5")
def test_d0011_well_conditioned_still_uses_cholesky():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((500, 5))
    y = A @ np.arange(1.0, 6.0)[:, None]
    x, r, c, m = O._solve_block(A, y, O._gram(A, y), np.ones(5, bool), [0], 0.0)
    assert m == "gram-cholesky" and r == 5
    np.testing.assert_allclose(x[:, 0], np.arange(1.0, 6.0), rtol=0, atol=1e-13)


@pytest.mark.cap("OPT-03", "DSC-01", "C5")
def test_ci5_gram_path_accuracy_logistic_map():
    """Upstream test_simulate_discrete_time: the plain Gram solve was ~1e-12 off and the
    97-step chaotic rollout missed 0.874363 by 2.7e-5; refinement restores SVD accuracy."""
    x = np.empty(100)
    x[0] = 0.5
    for k in range(99):
        x[k + 1] = 3.6 * x[k] * (1 - x[k])
    m = sindy.model.DiscreteSINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.1)).fit(x[:, None])
    assert m.status.solver.solve_method == ("gram-cholesky",) or \
        list(m.status.solver.solve_method) == ["gram-cholesky"]      # the fast path is exercised
    np.testing.assert_allclose(np.asarray(m.coefficients())[:, 0], [0, 3.6, -3.6], atol=1e-14)
    f = m._rollout(np.array([0.5]), steps=99, include_initial=True).states[:, 0]
    assert np.isclose(f[97], 0.874363)


@pytest.mark.cap("OPT-07")
def test_ci1_compat_optimizer_sample_weight():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 3))
    y = X @ [1.0, 0.0, 2.0] + 0.01 * rng.standard_normal(40)
    w = np.r_[np.full(20, 2.0), np.ones(20)]
    a = ps.STLSQ().fit(X, y, sample_weight=w).coef_
    b = ps.STLSQ().fit(np.r_[X[:20], X], np.r_[y[:20], y]).coef_
    np.testing.assert_allclose(a, b, atol=1e-12)
    ps.SR3(max_iter=200).fit(X, y, sample_weight=w)


@pytest.mark.cap("DAT-02")
@pytest.mark.parametrize("t", ["1", True])
def test_ci2_compat_rejects_non_numeric_t(t):
    x = np.cumsum(np.random.default_rng(0).standard_normal((30, 2)), axis=0)
    with pytest.raises(ValueError):
        ps.SINDy().fit(x, t=t)


@pytest.mark.cap("DAT-04")
def test_ci3_compat_none_t_in_list_is_value_error():
    x = np.cumsum(np.random.default_rng(0).standard_normal((30, 2)), axis=0)
    with pytest.raises(ValueError):
        ps.SINDy().fit([x, x], t=[None, np.arange(30.0)])


@pytest.mark.cap("OPT-03")
def test_ci4_compat_attribute_reassignment_is_used_at_fit():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 3))
    y = X @ [1.0, 0.0, 2.0]
    o = ps.STLSQ(threshold=0.1)
    o.threshold = 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o.fit(X, y)
    assert not np.any(o.coef_)
    o.threshold = 0.1
    o.fit(X, y)
    np.testing.assert_allclose(o.coef_[0], [1, 0, 2], atol=1e-12)


# ----------------------------------------------------------------------------- review M4 fixes
@pytest.mark.cap("PR-02")
def test_m5_group_rule_is_rms_over_trajectories():
    """Exact x_dot, α = 0: the first ridge solve is the exact per-trajectory coefficients.
    Term A (x0 -> out 0) is [0.3, 0.3, 0, 0] across 4 trajectories: RMS 0.212, mean 0.15.
    Term B (x1 -> out 0) is [0.25, 0, 0, 0]: RMS 0.125, max 0.25 = sqrt-sum. Threshold 0.18:
    RMS keeps A and drops B; max or sqrt-sum would keep B, mean would drop A."""
    rng = np.random.default_rng(3)
    A = [0.3, 0.3, 0.0, 0.0]
    Bc = [0.25, 0.0, 0.0, 0.0]
    xs, xds = [], []
    for b in range(4):
        x = rng.standard_normal((80, 2))
        xd = np.c_[A[b] * x[:, 0] + Bc[b] * x[:, 1], 1.0 * x[:, 1]]
        xs.append(x)
        xds.append(xd)
    t = np.linspace(0, 1, 80)
    m = sindy.SINDy(sindy.Polynomial(1, include_bias=False),
                    sindy.STLSQ(threshold=0.18, alpha=0.0)).fit(xs, t=[t] * 4, x_dot=xds,
                                                               mode="shared_support")
    sup = np.asarray(m.support())
    assert sup.shape == (4, 2, 2) and all(np.array_equal(sup[0], sb) for sb in sup)  # shared
    sup = sup[0]
    assert sup[0, 0] and not sup[1, 0] and sup[1, 1] and not sup[0, 1]
    c = np.asarray(m.coefficients())
    np.testing.assert_allclose(c[1:, 0, 0], A[1:], atol=1e-12)  # per-trajectory refit on support
    ls0 = np.linalg.lstsq(xs[0][:, :1], xds[0][:, 0], rcond=None)[0][0]   # B absorbed (dropped)
    np.testing.assert_allclose(c[0, 0, 0], ls0, rtol=1e-12)
    np.testing.assert_allclose(c[:, 1, 0], 0.0, atol=0)


def _diverging_model(lib):
    t = np.linspace(0, 2, 201)
    x = np.c_[np.exp(t), np.cos(t)]
    return sindy.SINDy(lib, sindy.STLSQ(threshold=1e-3)).fit(x, t=t)


@pytest.mark.cap("PR-08", "SIM-01")
@pytest.mark.parametrize("make", [lambda: sindy.Polynomial(2) + sindy.Fourier(1),
                                  lambda: sindy.Polynomial(1) * sindy.Polynomial(1),
                                  lambda: sindy.Polynomial(2).on([0, 1])])
@pytest.mark.cap("C3")
@pytest.mark.standard
def test_m1_batch_member_isolation_any_library(make):
    m = _diverging_model(make())
    tt = np.linspace(0, 5, 501)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = m._rollout(np.array([[1e9, 1.0], [1.0, 1.0]]), t=tt, method="rk4")
        g = m._rollout(np.array([1.0, 1.0]), t=tt, method="rk4")
        one = m._rollout(np.array([1e9, 1.0]), t=tt, method="rk4")      # m-10: status, no raise
    assert not f.status[0].ok and f.status[1].ok
    np.testing.assert_allclose(f.states[1], g.states, rtol=1e-12, atol=0)
    assert not one.status.ok


@pytest.mark.cap("DSC-04")
def test_m1_discrete_batch_member_isolation():
    d = np.empty((60, 1))
    d[0] = 0.5
    for k in range(59):
        d[k + 1] = 3.6 * d[k] * (1 - d[k])
    m = sindy.model.DiscreteSINDy(sindy.Polynomial(2) + sindy.Fourier(1),
                            sindy.STLSQ(threshold=1e-3)).fit(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = m._rollout(np.array([[1e6], [0.5]]), steps=50)
    assert not f.status[0].ok and f.status[1].ok
    np.testing.assert_allclose(f.states[1], m._rollout(np.array([0.5]), steps=50).states,
                               rtol=0, atol=1e-9)     # chaotic map: rounding grows ~3.6^k


@pytest.mark.cap("CTL-05")
@pytest.mark.parametrize("method", ["rk4", "LSODA", "RK45"])
def test_m2_zoh_forecast_exact_oracle(method):
    """x' = u with zero-order-hold samples: the exact solution is a cumulative sum."""
    t = np.linspace(0, 2, 201)
    u = np.sin(3 * t)[:, None]
    m = sindy.SINDy(sindy.Polynomial(1, include_bias=False),
                    sindy.STLSQ(threshold=1e-6, alpha=0)).fit(np.cos(t)[:, None], t=t,
                                                              x_dot=u, u=u)
    tf = np.linspace(0, 2, 41)
    uf = np.sign(np.sin(5 * tf))[:, None] + 0.3
    exact = np.r_[0.0, np.cumsum(uf[:-1, 0] * np.diff(tf))] + 1.0
    f = m._rollout(np.array([1.0]), t=tf, u=uf, control="zoh", method=method,
                   include_initial=True)
    b = m._rollout(np.array([[1.0], [1.0]]), t=tf, u=uf, control="zoh", method=method,
                   include_initial=True)
    assert f.status.ok
    np.testing.assert_allclose(f.states[:, 0], exact, atol=1e-10)
    np.testing.assert_allclose(b.states[:, :, 0], np.vstack([exact, exact]), atol=1e-10)


@pytest.mark.cap("MOD-06")
def test_m3_score_per_trajectory_model_needs_full_list_or_trajectory():
    rng = np.random.default_rng(0)
    xs = [rng.standard_normal((50, 2)) for _ in range(2)]
    xds = [x @ np.array([[1.0, 0], [0, 2.0]]) for x in xs]
    t = np.linspace(0, 1, 50)
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.1)).fit(
        xs, t=[t, t], x_dot=xds, mode="independent")
    with pytest.raises(ValueError, match="trajectory"):
        m.score(xs[1], t=t, x_dot=xds[1])
    assert m.score(xs[1], t=t, x_dot=xds[1], trajectory=1) > 0.999999
    assert m.score(xs, t=[t, t], x_dot=xds) > 0.999999


@pytest.mark.cap("DSC-04", "PR-27")
def test_m4_compat_discrete_simulate_no_bound_and_warns():
    x = np.empty(100)
    x[0] = 0.5
    for k in range(99):
        x[k + 1] = 3.6 * x[k] * (1 - x[k])
    d = ps.DiscreteSINDy()
    d.fit(x[:, None], t=1)
    with pytest.warns(UserWarning, match="non-finite"):
        y = d.simulate(np.array([2.0]), 70, stop_condition=lambda z: False)
    assert y.shape == (70, 1)                       # no truncation (upstream returns t rows)
    assert np.isfinite(y[:9]).all() and abs(y[5, 0]) > 1e10      # beyond the native bound


@pytest.mark.cap("PR-19", "C8")
def test_m6_reads_format_v1_written_by_m3():
    """tests/sindy/data/model_v1_m3.json was written by the M3 package (checkpoint/m3-verified,
    format_version 1); the M4 reader (version 2) must load it with identical coefficients."""
    from pathlib import Path
    from sindy import io
    d = Path(__file__).parent / "data"
    m = io.load(d / "model_v1_m3.json")
    np.testing.assert_array_equal(np.asarray(m.coefficients()),
                                  np.load(d / "model_v1_m3_expected_coef.npy"))
    f = m._rollout(np.array([2.0, 0.0]), steps=10)
    assert f.status.ok


@pytest.mark.cap("OPT-07", "DAT-M1")
def test_m1_trajectory_weights_with_sample_weights_equal_totals():
    """weights="trajectories" + sample_weight: equivalent to explicit weights whose per-trajectory
    totals are equal (sample weights only redistribute within a trajectory)."""
    rng = np.random.default_rng(5)
    xs = [rng.standard_normal((n, 2)) for n in (40, 200)]
    xds = [x @ np.array([[1.0, 0.2], [0.0, -1.0]]) + 0.1 * rng.standard_normal(x.shape) for x in xs]
    sw = [rng.random(40) + 0.5, rng.random(200) + 0.5]
    ts = [np.linspace(0, 1, x.shape[0]) for x in xs]
    opt = sindy.STLSQ(threshold=1e-6, alpha=0.0)
    a = sindy.SINDy(sindy.Polynomial(1), opt).fit(xs, t=ts, x_dot=xds, sample_weight=sw,
                                                 weights="trajectories")
    n_tot = 240
    eq = [w * (n_tot / 2) / w.sum() for w in sw]
    b = sindy.SINDy(sindy.Polynomial(1), opt).fit(xs, t=ts, x_dot=xds, sample_weight=eq)
    np.testing.assert_allclose(np.asarray(a.coefficients()), np.asarray(b.coefficients()), atol=1e-12)


# --- re-review findings (research/upstream/reviews/M4.md, "Re-review") -----------------------

def _integrator_model():
    t = np.linspace(0, 2, 201)
    u = np.sin(3 * t)[:, None]
    return sindy.SINDy(sindy.Polynomial(1, include_bias=False),
                       sindy.STLSQ(threshold=1e-6, alpha=0)).fit(np.cos(t)[:, None], t=t,
                                                                 x_dot=u, u=u)


@pytest.mark.cap("CTL-05")
@pytest.mark.parametrize("method", ["rk4", "LSODA", "DOP853"])
def test_nr1_zoh_callable_on_grid_keeps_hold(method):
    """N-R1: an interpolate_control(..., "zoh") callable is held like sampled zoh."""
    m = _integrator_model()
    tf = np.linspace(0, 2, 41)
    uv = np.sign(np.sin(5 * tf))[:, None] + 0.3
    exact = np.r_[0.0, np.cumsum(uv[:-1, 0] * np.diff(tf))] + 1.0
    uc = sindy.controls.interpolate(tf, uv, "zoh")
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # knots on the grid: no warning
        f = m._rollout(np.array([1.0]), t=tf, u=uc, method=method, include_initial=True)
        b = m._rollout(np.array([[1.0], [1.0]]), t=tf, u=uc, method=method,
                       include_initial=True)
    np.testing.assert_allclose(f.states[:, 0], exact, atol=1e-10)
    np.testing.assert_allclose(b.states[:, :, 0], np.vstack([exact, exact]), atol=1e-10)


@pytest.mark.cap("CTL-05")
@pytest.mark.parametrize("method", ["LSODA", "RK45", "DOP853"])
def test_nr1_zoh_callable_off_grid_adaptive_exact(method):
    """N-R1: control sample times between forecast times; adaptive methods restart there."""
    m = _integrator_model()
    tk = np.linspace(0, 2, 23)                    # knots not on the forecast grid
    uv = np.cos(7 * tk)[:, None]
    tf = np.linspace(0, 2, 9)
    integral = np.r_[0.0, np.cumsum(uv[:-1, 0] * np.diff(tk))]   # exact at the knots
    exact = 1.0 + np.array([np.interp(s, tk, integral) for s in tf])  # piecewise linear
    f = m._rollout(np.array([1.0]), t=tf, u=sindy.controls.interpolate(tk, uv, "zoh"),
                   method=method, include_initial=True)
    assert f.status.ok and f.status.n_valid == tf.size
    np.testing.assert_allclose(f.states[:, 0], exact, atol=1e-9)


@pytest.mark.cap("CTL-05")
def test_nr1_zoh_callable_off_grid_rk4_warns():
    m = _integrator_model()
    tk = np.linspace(0, 2, 23)
    uc = sindy.controls.interpolate(tk, np.cos(7 * tk), "zoh")
    with pytest.warns(RuntimeWarning, match="zero-order-hold"):
        m._rollout(np.array([1.0]), t=np.linspace(0, 2, 9), u=uc, method="rk4")
    with pytest.warns(RuntimeWarning, match="zero-order-hold"):
        m._rollout(np.array([[1.0], [2.0]]), t=np.linspace(0, 2, 9), u=uc, method="rk4")


def test_nr2_m2_compat_lasso_sample_weight_matches_upstream():
    """m-2 regression: values from PySINDy 2.1.0 (sindy-ref env) on the same data."""
    sklearn = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    Y = X @ np.array([[1.0], [0.3], [0], [0.05]]) + 0.01 * rng.normal(size=(200, 1))
    o = ps.WrappedOptimizer(sklearn.Lasso(alpha=0.05, fit_intercept=False), unbias=False)
    o.fit(X, Y, sample_weight=np.full(200, 3.0))
    np.testing.assert_allclose(o.coef_, [[0.98219968, 0.28226755, 0.0, 0.03518487]],
                               atol=1e-7)
    s = ps.STLSQ(threshold=0.1)
    s.fit(X, Y, sample_weight=2.0)                # scalar weight accepted, as upstream
    np.testing.assert_allclose(s.coef_, [[1.00015639, 0.30151814, 0.0, 0.0]], atol=1e-7)


def test_nr2_n3_iterate_counts_evaluations_per_member():
    from sindy.simulate import iterate
    states, st = iterate(lambda k, x: x * np.array([[2.0], [0.5]]), np.array([[1.0], [1.0]]),
                         10, max_abs=100.0)
    assert st[0].n_valid == 7 and not st[0].ok     # 2^7 = 128 > 100 at step 7
    assert st[0].nfev == 7 and st[1].nfev == 10 and st[1].ok


@pytest.mark.cap("CTL-05")
@pytest.mark.parametrize("method", ["LSODA", "RK45", "DOP853", "rk4"])
@pytest.mark.parametrize("shift", [0.0, 1e-14, -1e-14])
def test_nr3_zoh_knots_within_rounding_of_grid(method, shift):
    """N-R3: knots that equal forecast times only up to rounding (cumsum vs linspace, or a
    few ulps either side) must not make an interval read the previous sample."""
    m = _integrator_model()
    tf = np.linspace(0, 2, 41)
    tk = np.r_[0.0, np.cumsum(np.full(40, 0.05))] + shift
    tk[0] = 0.0
    uv = np.sign(np.sin(5 * tk))[:, None] + 0.3
    exact = np.r_[0.0, np.cumsum(uv[:-1, 0] * np.diff(tf))] + 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # within rounding counts as on the grid
        f = m._rollout(np.array([1.0]), t=tf, u=sindy.controls.interpolate(tk, uv, "zoh"),
                       method=method, include_initial=True)
    assert f.status.ok
    np.testing.assert_allclose(f.states[:, 0], exact, atol=1e-8)
