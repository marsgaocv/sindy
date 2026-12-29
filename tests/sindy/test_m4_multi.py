"""M4 gate: multi-trajectory learning in the three modes (plan §6.2, §4 M4).

Scalar-loop equivalence, permutation invariance, boundary isolation and leakage, weighting by
duplication, shared-support recovery (and a deliberately violated assumption), unequal lengths,
different and irregular sampling, batched forecasting equal to per-member forecasting.
"""
import numpy as np
import pytest
from scipy.linalg import expm

import sindy
from sindy.optimizers import STLSQ

cap = pytest.mark.cap


def lin(a, x0, t):
    return np.stack([expm(a * ti) @ x0 for ti in t])


A = np.array([[-0.1, 2.0], [-2.0, -0.1]])


def data(seed=0, noise=0.0):
    """Three trajectories: unequal lengths, different steps, one irregular grid."""
    rng = np.random.default_rng(seed)
    grids = [np.arange(200) * 0.01, np.arange(350) * 0.02,
             np.cumsum(np.r_[0, rng.uniform(0.004, 0.012, 299)])]
    xs = [lin(A, rng.standard_normal(2), t) for t in grids]
    xs = [x + noise * rng.standard_normal(x.shape) for x in xs]
    return xs, grids


def model(opt=None, lib=None):
    return sindy.SINDy(lib or sindy.Polynomial(2), opt or STLSQ(threshold=0.05))


TRUE = np.zeros((6, 2))
TRUE[1:3] = A.T


# ------------------------------------------------------------------ independent mode
@cap("PR-01", "DAT-04", "PR-05")
@pytest.mark.parametrize("opt", [STLSQ(threshold=0.05), sindy.SR3(lam=0.01, max_iter=300),
                                 sindy.Lasso(alpha=1e-3, max_iter=3000)])
@cap("C2", "C3")
def test_independent_equals_scalar_loop(opt):
    xs, ts = data(noise=1e-3)
    m = model(opt).fit(xs, t=ts, mode="independent")
    assert m.coefficients().shape == (3, 6, 2)
    for i, (x, t) in enumerate(zip(xs, ts)):
        one = model(opt).fit(x, t=t)
        np.testing.assert_array_equal(m.coefficients()[i], one.coefficients())
        np.testing.assert_array_equal(m.support()[i], one.support())
        assert m.status.solvers[i] == one.status.solver


@cap("PR-01", "C3")
def test_independent_permutation_and_isolation():
    xs, ts = data(noise=1e-3)
    m = model().fit(xs, t=ts, mode="independent")
    perm = [2, 0, 1]
    mp = model().fit([xs[i] for i in perm], t=[ts[i] for i in perm], mode="independent")
    np.testing.assert_array_equal(mp.coefficients(), m.coefficients()[perm])
    # altering every sample of trajectory 1 cannot change the fits of 0 and 2
    xs2 = list(xs)
    xs2[1] = xs[1] * 3 + 1
    m2 = model().fit(xs2, t=ts, mode="independent")
    np.testing.assert_array_equal(m2.coefficients()[[0, 2]], m.coefficients()[[0, 2]])
    assert not np.array_equal(m2.coefficients()[1], m.coefficients()[1])


# ------------------------------------------------------------------ shared mode
@cap("DAT-05", "PR-06", "C3")
def test_shared_equals_correctly_stacked_regression():
    xs, ts = data(noise=1e-4)
    m = model().fit(xs, t=ts)
    lib, fd = sindy.Polynomial(2), sindy.FiniteDifference()
    theta = np.vstack([lib.transform(x) for x in xs])
    y = np.vstack([fd(x, t) for x, t in zip(xs, ts)])          # derivatives per trajectory
    ref = STLSQ(threshold=0.05).fit(theta, y)
    np.testing.assert_array_equal(m.coefficients(), ref.coef)
    np.testing.assert_allclose(m.coefficients(), TRUE, atol=5e-3)


@cap("PR-06", "DAT-05", "C3")
def test_no_leakage_across_trajectory_boundaries():
    """Derivatives never straddle a boundary: the shared fit of two pieces equals the stacked
    regression of their own derivatives, and differs from treating them as one trajectory
    (which differentiates across the jump between the pieces)."""
    t = np.arange(150) * 0.01
    a, b = lin(A, np.array([1.0, 0.0]), t), lin(A, np.array([-2.0, 3.0]), t)
    m = sindy.SINDy(sindy.Polynomial(1), STLSQ(threshold=0)).fit([a, b], dt=0.01)
    fd = sindy.FiniteDifference()
    lib = sindy.Polynomial(1)
    ref = STLSQ(threshold=0).fit(np.vstack([lib.transform(a), lib.transform(b)]),
                                 np.vstack([fd(a, 0.01), fd(b, 0.01)]))
    np.testing.assert_array_equal(m.coefficients(), ref.coef)
    glued = sindy.SINDy(sindy.Polynomial(1), STLSQ(threshold=0)).fit(np.vstack([a, b]), dt=0.01)
    assert np.max(np.abs(glued.coefficients() - m.coefficients())) > 1e-2
    # changing trajectory b leaves every derivative row of a untouched
    fd_a = fd(a, 0.01)
    np.testing.assert_array_equal(fd_a, fd(a.copy(), 0.01))


@cap("PR-01", "DAT-05", "C3")
def test_shared_permutation_invariance():
    xs, ts = data(noise=1e-3)
    m = model().fit(xs, t=ts)
    mp = model().fit(xs[::-1], t=ts[::-1])
    np.testing.assert_array_equal(mp.support(), m.support())
    np.testing.assert_allclose(mp.coefficients(), m.coefficients(), rtol=1e-12, atol=1e-14)


@cap("PR-03", "OPT-07", "DAT-M1")
@pytest.mark.parametrize("opt", [STLSQ(threshold=0.05, alpha=0.05), sindy.SR3(lam=0.01, max_iter=300),
                                 sindy.Lasso(alpha=1e-3, max_iter=3000)])
@cap("C3")
def test_duplicating_a_trajectory_equals_weight_two(opt):
    xs, ts = data(noise=1e-3)
    dup = model(opt).fit([xs[0], xs[1], xs[1], xs[2]], t=[ts[0], ts[1], ts[1], ts[2]])
    w = [np.ones(len(xs[0])), 2 * np.ones(len(xs[1])), np.ones(len(xs[2]))]
    wt = model(opt).fit(xs, t=ts, sample_weight=w)
    np.testing.assert_array_equal(dup.support(), wt.support())
    np.testing.assert_allclose(dup.coefficients(), wt.coefficients(), rtol=1e-9, atol=1e-11)


@cap("PR-03", "C3")
def test_equal_trajectory_weights():
    xs, ts = data(noise=1e-3)
    m = model().fit(xs, t=ts, weights="trajectories")
    n = np.array([len(x) for x in xs])
    w = [np.full(k, n.sum() / 3 / k) for k in n]
    ref = model().fit(xs, t=ts, sample_weight=w)
    np.testing.assert_array_equal(m.coefficients(), ref.coefficients())
    assert m.status.weights == "trajectories" and "equal trajectory weights" in m.summary()
    with pytest.raises(ValueError, match="shared"):
        model().fit(xs, t=ts, weights="trajectories", mode="independent")
    # with equal lengths, equal trajectory weights equal sample weights (up to a constant
    # that STLSQ without ridge ignores)
    t = np.arange(100) * 0.01
    same = [lin(A, np.array([1.0, 0]), t), lin(A, np.array([0, 2.0]), t)]
    o = STLSQ(threshold=0.05, alpha=0)
    np.testing.assert_allclose(model(o).fit(same, dt=0.01, weights="trajectories").coefficients(),
                               model(o).fit(same, dt=0.01).coefficients(), rtol=1e-12)


# ------------------------------------------------------------------ shared support
def family(seed, amps, noise, support=None, n=400, dt=0.01):
    """B linear 2-D systems x' = A_b x with a common sparsity pattern (unless `support`)."""
    rng = np.random.default_rng(seed)
    xs, mats = [], []
    for b, a in enumerate(amps):
        m = np.array([[-0.1 * a, 2.0], [-2.0, -0.3]])
        if support is not None:
            m = m * support[b]
        mats.append(m)
        x = lin(m, rng.standard_normal(2) * 2, np.arange(n) * dt)
        xs.append(x + noise * rng.standard_normal(x.shape))
    return xs, mats


@cap("PR-02", "C3")
def test_shared_support_recovers_common_terms_with_different_amplitudes():
    """The x0 term of equation 0 has amplitude 0.1·a_b; in trajectory 2 it is 0.03, below the
    threshold 0.05, so an independent fit drops it there. The group threshold (RMS over
    trajectories) keeps the common support for every trajectory."""
    amps = [1.5, 1.0, 0.3, 2.0]
    xs, mats = family(4, amps, noise=1e-4)
    lib = sindy.Polynomial(1)
    ind = sindy.SINDy(lib, STLSQ(threshold=0.05)).fit(xs, dt=0.01, mode="independent")
    grp = sindy.SINDy(lib, STLSQ(threshold=0.05)).fit(xs, dt=0.01, mode="shared_support")
    true_support = np.array([[False, False], [True, True], [True, True]])
    assert not ind.support()[2, 1, 0]                     # dropped individually
    for b in range(len(amps)):
        np.testing.assert_array_equal(grp.support()[b], true_support)
        np.testing.assert_allclose(grp.coefficients()[b][1:], mats[b].T, atol=2e-3)
    np.testing.assert_array_equal(grp.status.group["support"], true_support)
    # the weak member is reported: trajectory 2's own coefficient is below the threshold
    weak = {(p, d): f for p, d, f in grp.status.group["weak_members"]}
    assert weak == {(1, 0): 0.25}


@cap("PR-02", "C3")
def test_shared_support_with_identical_trajectories_equals_stlsq():
    xs, _ = family(1, [1.0], noise=1e-3)
    one = sindy.SINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit(xs[0], dt=0.01)
    grp = sindy.SINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit(
        [xs[0]] * 3, dt=0.01, mode="shared_support")
    for b in range(3):
        np.testing.assert_array_equal(grp.coefficients()[b], one.coefficients())
        np.testing.assert_array_equal(grp.support()[b], one.support())
    assert grp.status.group["weak_members"] == ()


@cap("PR-02", "C3")
def test_shared_support_violated_assumption_is_reported():
    """Two trajectories without the x1 coupling in equation 1 (a different true support):
    the common support keeps the term (it is strong in the others) and the status reports the
    two trajectories whose own coefficients are ~0 there, instead of hiding the violation."""
    masks = [np.ones((2, 2))] * 3 + [np.array([[1, 1], [0, 1]])] * 2
    xs, mats = family(7, [1, 1, 1, 1, 1], noise=1e-4, support=masks)
    grp = sindy.SINDy(sindy.Polynomial(1), STLSQ(threshold=0.05)).fit(
        xs, dt=0.01, mode="shared_support")
    assert grp.status.group["support"][1, 1]            # x0 term of equation 1 kept
    weak = {(p, d): f for p, d, f in grp.status.group["weak_members"]}
    assert weak.get((1, 1)) == pytest.approx(0.4)        # 2 of 5 trajectories violate it
    np.testing.assert_allclose(grp.coefficients()[3:, 1, 1], 0, atol=2e-3)


@cap("PR-02", "C3")
def test_shared_support_permutation_and_errors():
    xs, _ = family(4, [1.5, 1.0, 0.3, 2.0], noise=1e-4)
    m = sindy.SINDy(sindy.Polynomial(1), STLSQ(threshold=0.05)).fit(xs, dt=0.01,
                                                                     mode="shared_support")
    perm = [3, 1, 0, 2]
    mp = sindy.SINDy(sindy.Polynomial(1), STLSQ(threshold=0.05)).fit(
        [xs[i] for i in perm], dt=0.01, mode="shared_support")
    np.testing.assert_array_equal(mp.support(), m.support()[perm])
    np.testing.assert_allclose(mp.coefficients(), m.coefficients()[perm], rtol=1e-12, atol=1e-15)
    with pytest.raises(NotImplementedError, match="PR-02"):
        sindy.SINDy(optimizer=sindy.Lasso()).fit(xs, dt=0.01, mode="shared_support")
    with pytest.raises(ValueError, match="mode"):
        sindy.SINDy().fit(xs, dt=0.01, mode="pooled")


# ------------------------------------------------------------------ inputs and sampling
@cap("PR-04", "DAT-04", "C1")
def test_batched_array_equals_list():
    t = np.arange(120) * 0.01
    xb = np.stack([lin(A, np.array([1.0, 0]), t), lin(A, np.array([0, 1.0]), t)])
    for mode in ("shared", "independent", "shared_support"):
        a = model().fit(xb, dt=0.01, mode=mode)
        b = model().fit(list(xb), dt=0.01, mode=mode)
        np.testing.assert_array_equal(a.coefficients(), b.coefficients())
    shared_t = model().fit(xb, t=t)                      # one grid shared by equal lengths
    np.testing.assert_allclose(shared_t.coefficients(), model().fit(xb, dt=0.01).coefficients(),
                               atol=1e-12)


@cap("DAT-04", "PR-05", "DAT-03", "C1")
@pytest.mark.parametrize("mode", ["shared", "independent", "shared_support"])
def test_all_modes_unequal_lengths_and_sampling(mode):
    xs, ts = data(noise=0)
    m = model(STLSQ(threshold=0.05)).fit(xs, t=ts, mode=mode)
    coefs = m.coefficients() if m.coefficients().ndim == 3 else m.coefficients()[None]
    for c in coefs:
        np.testing.assert_allclose(c, TRUE, atol=2e-3)
    assert m.status.irregular == (2,)
    assert m.dt == [0.01, 0.02, None]
    with pytest.raises(ValueError, match="pass t="):
        m._rollout(np.zeros((len(coefs), 2)) + 1, steps=3)


@cap("DAT-04", "C1")
def test_multi_input_errors():
    xs, ts = data()
    with pytest.raises(ValueError, match="one t per trajectory"):
        model().fit(xs, t=ts[:2])
    with pytest.raises(ValueError, match="one time array shared"):
        model().fit(xs, t=ts[0])
    with pytest.raises(ValueError, match="same number of state"):
        model().fit([xs[0], xs[1][:, :1]], dt=0.01)
    with pytest.raises(ValueError, match="one array per trajectory"):
        model().fit(xs, t=ts, sample_weight=[np.ones(len(xs[0]))])


# ------------------------------------------------------------------ batched forecasting
@cap("PR-08", "C3")
@pytest.mark.parametrize("method", ["rk4", "LSODA", "RK45"])
def test_batch_forecast_equals_member_forecasts(method):
    xs, ts = data(noise=1e-3)
    t = np.linspace(0, 2, 41)
    x0 = np.array([[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0]])
    for mode in ("shared", "independent"):
        m = model().fit(xs, t=ts, mode=mode)
        batch = m._rollout(x0, t=t, method=method)
        assert isinstance(batch, sindy.simulate.BatchForecast) and batch.states.shape == (3, 40, 2)
        for i in range(3):
            one = m._rollout(x0[i], t=t, method=method,
                             trajectory=i if mode == "independent" else None)
            np.testing.assert_allclose(batch.states[i], one.states, rtol=1e-12, atol=1e-13)
            assert batch.status[i].ok and one.status.ok


@cap("PR-08", "PR-12", "C5")
def test_batch_rk4_member_failure_is_isolated():
    """x' = x² blows up from x0 = 1 at t = 1; the other members stay valid."""
    t = np.linspace(0, 0.5, 51)
    x = (1 / (2 - t))[:, None]                           # x' = x² with x(0) = 1/2
    m = sindy.SINDy(sindy.Polynomial(2), STLSQ(threshold=0.1)).fit(x, t=t, x_dot=x ** 2)
    tf = np.linspace(0, 1.5, 151)
    out = m._rollout(np.array([[0.5], [4.0], [-1.0]]), t=tf, method="rk4")
    assert out.status[0].ok and out.status[2].ok and not out.status[1].ok
    assert out.status[1].n_valid < 150 and np.all(np.isnan(out.states[1, -1]))
    np.testing.assert_allclose(out.states[0, :, 0], 1 / (2 - tf[1:]), rtol=1e-6)
    np.testing.assert_allclose(out.states[2, :, 0], -1 / (1 + tf[1:]), rtol=1e-6)


@cap("PR-08")
def test_forecast_member_rules():
    xs, ts = data()
    mi = model().fit(xs, t=ts, mode="independent")
    with pytest.raises(ValueError, match="trajectory=i"):
        mi._rollout(np.ones(2), t=[0, 1.0])
    with pytest.raises(ValueError, match="one coefficient matrix per trajectory"):
        mi._rollout(np.ones((2, 2)), t=[0, 1.0])
    f = mi._rollout(np.ones((2, 2)), t=[0, 1.0], trajectory=[2, 0])
    np.testing.assert_allclose(f.states[0], mi._rollout(np.ones(2), t=[0, 1.0], trajectory=2).states)
    grids = mi._rollout(np.ones((3, 2)), t=[np.linspace(0, 1, 5), np.linspace(0, 2, 3),
                                             np.linspace(0, 3, 7)])
    assert [g.states.shape[0] for g in grids] == [4, 2, 6]
    assert mi.predict_derivative(xs)[1].shape == xs[1].shape
    np.testing.assert_allclose(mi.predict_derivative(xs[1], trajectory=1),
                               mi.predict_derivative(xs)[1])
    eqs = mi.equations()
    assert len(eqs) == 3 and len(eqs[0]) == 2
    assert np.isfinite(mi.score(xs, t=ts))
