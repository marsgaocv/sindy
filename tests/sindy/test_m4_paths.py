"""M4 gate: irregular time, controlled systems, discrete-time models, tensor/subset libraries,
threshold units and per-sample weights (plan §4 M4, §6.2, §7.1; D-0014)."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy
from sindy.differentiation import SavitzkyGolay, finite_difference, fornberg_weights
from sindy.optimizers import STLSQ

cap = pytest.mark.cap


def ivp(f, x0, t):
    return solve_ivp(f, (t[0], t[-1]), x0, t_eval=t, rtol=1e-12, atol=1e-12).y.T


# ------------------------------------------------------------------ irregular time
def jittered(n, rng, span=2.0, j=0.3):
    t = np.linspace(0, span, n)
    t[1:-1] += (span / (n - 1)) * j * rng.uniform(-1, 1, n - 2)
    return t


@cap("DIF-04", "DAT-03", "PR-05")
@pytest.mark.parametrize("order,d,expected", [(2, 1, 2), (4, 1, 4), (2, 2, 1), (4, 2, 3)])
def test_irregular_fd_convergence_order(order, d, expected):
    """Interior accuracy order on a jittered grid: `order` for odd d, `order - 1` for even d
    (the stencil has 2*((d+1)//2) - 1 + order points; symmetric cancellation needs uniformity).
    The same jitter pattern is used at every resolution so the observed order is stable."""
    errs = []
    for n in (101, 201, 401, 801):
        t = jittered(n, np.random.default_rng(n))
        x = np.sin(3 * t)[:, None]
        ex = (3 * np.cos(3 * t) if d == 1 else -9 * np.sin(3 * t))[:, None]
        errs.append(np.max(np.abs(finite_difference(x, t=t, order=order, d=d) - ex)[6:-6]))
    rates = -np.diff(np.log2(errs))
    assert np.median(rates) > expected - 0.6, rates


@cap("DIF-04")
def test_irregular_fd_is_exact_on_polynomials_and_matches_uniform():
    rng = np.random.default_rng(0)
    t = np.sort(np.r_[0, rng.uniform(0, 1, 60), 1])
    x = np.stack([t ** 2, 1 - 3 * t], 1)
    np.testing.assert_allclose(finite_difference(x, t=t), np.stack([2 * t, -3 + 0 * t], 1),
                               atol=1e-9)
    tu = np.linspace(0, 1, 50) * (1 + 1e-9 * np.arange(50) ** 0)  # uniform to round-off
    xu = np.sin(tu)[:, None]
    np.testing.assert_allclose(finite_difference(xu, t=tu), finite_difference(xu, dt=tu[1]),
                               rtol=1e-12)
    # vectorized Fornberg rows equal the scalar recursion
    z = rng.uniform(-2, 2, (5, 4))
    for r in range(5):
        np.testing.assert_allclose(fornberg_weights(z, 1)[r], fornberg_weights(z[r], 1))


@cap("DIF-13")
def test_savitzky_golay_local_polynomial_derivative():
    t = np.linspace(0, 1, 101)
    x = np.stack([t ** 3 - t, np.sin(5 * t)], 1)
    sg = SavitzkyGolay(left=0.05, right=0.05, order=3)
    np.testing.assert_allclose(sg(x, t)[:, 0], 3 * t ** 2 - 1, atol=1e-11)   # exact on cubics
    assert np.max(np.abs(sg(x, t)[:, 1] - 5 * np.cos(5 * t))) < 1e-3
    np.testing.assert_allclose(sg(x, 0.01), sg(x, t), atol=1e-11)            # dt == uniform t
    rng = np.random.default_rng(1)
    ti = np.sort(np.r_[0, rng.uniform(0, 1, 120), 1])
    np.testing.assert_allclose(sg(np.stack([ti ** 3 - ti], 1), ti)[:, 0], 3 * ti ** 2 - 1,
                               atol=1e-9)
    # centred fit: a large time offset does not destroy the derivative (reference fits in
    # absolute t, which cancels catastrophically)
    np.testing.assert_allclose(sg(x, t + 1e4)[:, 0], 3 * t ** 2 - 1, atol=1e-6)
    m = sindy.SINDy(sindy.Polynomial(1), STLSQ(threshold=0.05), sg).fit(
        ivp(lambda tt, y: [-0.5 * y[0]], [2.0], ti), t=ti)
    np.testing.assert_allclose(m.coefficients()[:, 0], [0, -0.5], atol=1e-4)
    with pytest.raises(ValueError, match="window"):
        SavitzkyGolay(left=0.001, right=0.001, order=3)(x, t)


@cap("DIF-09", "PR-05", "C1", "C7")
def test_smoothing_refuses_irregular_grid():
    rng = np.random.default_rng(2)
    t = np.sort(rng.uniform(0, 3, 80))
    with pytest.raises(ValueError, match="uniform sampling"):
        sindy.SINDy(differentiation=sindy.SmoothedFiniteDifference()).fit(np.c_[t, t], t=t)


@cap("PR-05", "DAT-03", "C1")
def test_irregular_fit_recovers_system_and_forecasts_on_requested_times():
    rng = np.random.default_rng(3)
    t = np.sort(np.r_[0, rng.uniform(0, 8, 1500), 8])
    f = lambda tt, y: [y[1], -y[0] - 0.2 * y[1] - y[0] ** 3]
    x = ivp(f, [1.0, 0.0], t)
    m = sindy.SINDy(sindy.Polynomial(3), STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(x, t=t)
    want = np.zeros((10, 2))
    want[2, 0], want[1, 1], want[2, 1], want[6, 1] = 1, -1, -0.2, -1
    np.testing.assert_allclose(m.coefficients(), want, atol=1e-3)
    tq = np.sort(rng.uniform(0, 2, 30))
    tq = np.r_[0, tq]
    fc = m._rollout([0.5, 0.5], t=tq)
    np.testing.assert_allclose(fc.states, ivp(f, [0.5, 0.5], tq)[1:], atol=2e-3)


# ------------------------------------------------------------------ controls
def forced(t, x, u):
    return [-0.5 * x[0] + 2 * x[1], -x[0] - 0.3 * x[1] + x[0] * u(t)[0] + u(t)[1]]


U = lambda t: np.array([np.sin(2 * t), np.cos(3 * t)])


def control_data(t, x0):
    return ivp(lambda tt, y: forced(tt, y, U), x0, t), np.array([U(tt) for tt in t])


TRUE_C = np.zeros((15, 2))                        # Polynomial(2) on [x0, x1, u0, u1]
TRUE_C[1, 0], TRUE_C[2, 0] = -0.5, 2                       # x0, x1
TRUE_C[1, 1], TRUE_C[2, 1], TRUE_C[4, 1], TRUE_C[7, 1] = -1, -0.3, 1, 1   # x0, x1, u1, x0 u0


@cap("CTL-01", "CTL-02", "CTL-03")
def test_controlled_system_recovery_and_names():
    t = np.arange(0, 10, 0.002)
    x, u = control_data(t, [1.0, -1.0])
    m = sindy.SINDy(sindy.Polynomial(2), STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(x, dt=0.002, u=u)
    assert m.term_names[7] == "x0 u0" and m.control_names == ["u0", "u1"]
    np.testing.assert_allclose(m.coefficients(), TRUE_C, atol=2e-4)
    assert "controls: u0, u1" in m.summary()
    m2 = sindy.SINDy(sindy.Polynomial(1)).fit(x, dt=0.002, u=u, feature_names=["p", "q"],
                                             control_names=["F", "G"])
    assert m2.term_names == ["1", "p", "q", "F", "G"]
    with pytest.raises(ValueError, match="differ"):
        sindy.SINDy().fit(x, dt=0.002, u=u, feature_names=["a", "b"], control_names=["a", "c"])
    with pytest.raises(ValueError, match="samples"):
        sindy.SINDy().fit(x, dt=0.002, u=u[:-1])
    with pytest.raises(ValueError, match="pass u="):
        m.predict_derivative(x)
    with pytest.raises(ValueError, match="without controls"):
        sindy.fit(x, dt=0.002).predict_derivative(x, u=u)


@cap("CTL-04", "CTL-05", "PR-13")
@pytest.mark.standard
def test_control_forecast_interpolation_kinds_and_no_extrapolation():
    t = np.arange(0, 10, 0.002)
    x, u = control_data(t, [1.0, -1.0])
    m = sindy.SINDy(sindy.Polynomial(2), STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(x, dt=0.002, u=u)
    tf = np.linspace(0, 3, 301)
    ref = ivp(lambda tt, y: forced(tt, y, U), [0.5, 0.5], tf)[1:]
    by_fn = m._rollout([0.5, 0.5], t=tf, u=U)
    assert by_fn.states.shape == (300, 2)                    # no dropped output point
    lin = m._rollout([0.5, 0.5], t=tf, u=np.array([U(s) for s in tf]))
    cub = m._rollout([0.5, 0.5], t=tf, u=np.array([U(s) for s in tf]), control="cubic")
    zoh = m._rollout([0.5, 0.5], t=tf, u=np.array([U(s) for s in tf]), control="zoh")
    err = {k: np.max(np.abs(f.states - ref)) for k, f in
           dict(fn=by_fn, lin=lin, cub=cub, zoh=zoh).items()}
    assert err["fn"] < 1e-3 and err["cub"] < 1e-3 and err["lin"] < 5e-3 and err["zoh"] < 5e-2
    assert err["cub"] < err["lin"] < err["zoh"]
    with pytest.raises(ValueError, match="pass u="):
        m._rollout([0.5, 0.5], t=tf)
    with pytest.raises(ValueError, match="one row per forecast time"):
        m._rollout([0.5, 0.5], t=tf, u=np.zeros((10, 2)))
    with pytest.raises(sindy.controls.ControlRangeError, match="no extrapolation"):
        f = sindy.controls.interpolate(tf[:100], np.zeros((100, 2)))
        m._rollout([0.5, 0.5], t=tf, u=f)
    with pytest.raises(ValueError, match="returned shape"):
        m._rollout([0.5, 0.5], t=tf, u=lambda s: [1.0])


@cap("CTL-05", "PR-13")
def test_interpolate_control_semantics():
    tu = np.array([0.0, 1.0, 2.0, 3.0])
    v = np.array([[0.0], [10.0], [20.0], [0.0]])
    lin, zoh = sindy.controls.interpolate(tu, v), sindy.controls.interpolate(tu, v, "zoh")
    assert lin(0.5)[0] == 5.0 and zoh(0.5)[0] == 0.0 and zoh(1.0)[0] == 10.0
    assert zoh(3.0)[0] == 0.0 and lin(3.0)[0] == 0.0
    cub = sindy.controls.interpolate(tu, v, "cubic")
    from scipy.interpolate import interp1d
    assert cub(1.7)[0] == pytest.approx(float(interp1d(tu, v[:, 0], kind="cubic")(1.7)), rel=1e-12)
    with pytest.raises(ValueError, match="at least 4"):
        sindy.controls.interpolate(tu[:3], v[:3], "cubic")
    with pytest.raises(ValueError, match="one of"):
        sindy.controls.interpolate(tu, v, "nearest")


@cap("CTL-01", "PR-08", "PR-13", "C1")
def test_multi_trajectory_controls_and_batched_controlled_forecast():
    xs, us, ts = [], [], []
    for x0, n in (([1.0, -1.0], 3000), ([-0.5, 0.8], 2000)):
        t = np.arange(n) * 0.002
        x, u = control_data(t, x0)
        xs.append(x); us.append(u); ts.append(t)
    m = sindy.SINDy(sindy.Polynomial(2), STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(xs, dt=0.002, u=us)
    np.testing.assert_allclose(m.coefficients(), TRUE_C, atol=3e-4)
    tf = np.linspace(0, 1, 101)
    ua = np.array([U(s) for s in tf])
    batch = m._rollout(np.array([[0.5, 0.5], [1.0, 0.0]]), t=tf, u=[ua, ua * 0], method="rk4")
    for i, ui in enumerate([ua, ua * 0]):
        one = m._rollout(batch.states[i, 0] * 0 + [[0.5, 0.5], [1.0, 0.0]][i], t=tf, u=ui,
                         method="rk4")
        np.testing.assert_allclose(batch.states[i], one.states, rtol=1e-12, atol=1e-13)
    with pytest.raises(ValueError, match="every trajectory or for none"):
        sindy.SINDy().fit(xs, dt=0.002, u=[us[0], None])


@cap("CTL-01")
def test_control_lag_is_detected():
    """Negative control: controls shifted by one sample relative to the states (a lag bug) give a
    measurably worse fit than correctly aligned controls."""
    t = np.arange(0, 10, 0.01)
    x, u = control_data(t, [1.0, -1.0])
    good = sindy.SINDy(sindy.Polynomial(2), STLSQ(threshold=0.05),
                       sindy.FiniteDifference(order=4)).fit(x, dt=0.01, u=u)
    lagged = sindy.SINDy(sindy.Polynomial(2), STLSQ(threshold=0.05),
                         sindy.FiniteDifference(order=4)).fit(x[1:], dt=0.01, u=u[:-1])
    e_good = np.max(np.abs(good.coefficients() - TRUE_C))
    e_lag = np.max(np.abs(lagged.coefficients() - TRUE_C))
    assert e_good < 1e-3 and e_lag > 10 * e_good


# ------------------------------------------------------------------ discrete time
def henon(n, x0=(0.1, 0.1), a=1.4, b=0.3):
    x = np.empty((n, 2))
    x[0] = x0
    for k in range(n - 1):
        x[k + 1] = [1 - a * x[k, 0] ** 2 + x[k, 1], b * x[k, 0]]
    return x


@cap("DSC-01", "DSC-02", "DSC-03", "PRT-03")
def test_discrete_recovery_prediction_and_equations(capsys):
    x = henon(400)
    m = sindy.model.DiscreteSINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit(x)
    want = np.zeros((6, 2))
    want[0, 0], want[3, 0], want[2, 0], want[1, 1] = 1, -1.4, 1, 0.3
    np.testing.assert_allclose(m.coefficients(), want, atol=1e-10)
    np.testing.assert_allclose(m.predict_next(x[:-1]), x[1:], atol=1e-10)
    m.print()
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "x0[k+1] =  1.000 1 +  1.000 x1[k] + -1.400 x0[k]^2"
    assert out[1] == "x1[k+1] =  0.300 x0[k]"
    assert m.score(x) == pytest.approx(1.0)
    assert "discrete" in m.summary() and "next states" in m.summary()
    explicit = sindy.model.DiscreteSINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit(
        x[:-1], x_next=x[1:])
    np.testing.assert_allclose(explicit.coefficients(), m.coefficients(), atol=1e-12)


@cap("DSC-04", "PR-08")
def test_discrete_forecast_batch_and_stop():
    x = henon(400)
    m = sindy.model.DiscreteSINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit(x)
    f = m._rollout(x[0], steps=20)
    assert f.states.shape == (20, 2) and f.status.ok
    np.testing.assert_allclose(f.states, x[1:21], atol=1e-8)
    assert m._rollout(x[0], steps=20, include_initial=True).states.shape == (21, 2)
    b = m._rollout(np.array([x[0], x[5]]), steps=10)
    np.testing.assert_allclose(b.states[1], x[6:16], atol=1e-8)
    blow = m._rollout(np.array([[0.1, 0.1], [5.0, 5.0]]), steps=50)
    assert blow.status[0].ok and not blow.status[1].ok and "bound" in blow.status[1].message
    s = m._rollout(x[0], steps=50, stop=lambda v: v[0] < -1.0)
    k = s.status.n_valid
    assert "stop condition" in s.status.message and s.states[k - 1, 0] < -1.0
    assert np.all(np.isnan(s.states[k:]))
    with pytest.raises(ValueError, match="positive integer"):
        m._rollout(x[0], steps=0)


@cap("DSC-02", "DAT-04", "PR-06", "C3")
def test_discrete_multi_trajectory_boundaries_and_modes():
    a, b = henon(100, (0.1, 0.1)), henon(80, (-0.2, 0.05))
    m = sindy.model.DiscreteSINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit([a, b])
    glued = sindy.model.DiscreteSINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit(np.vstack([a, b]))
    assert m.status.n_samples == 99 + 79                      # no pair across the boundary
    assert np.max(np.abs(m.coefficients() - glued.coefficients())) > 1e-3
    ind = sindy.model.DiscreteSINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit(
        [a, b], mode="independent")
    np.testing.assert_array_equal(
        ind.coefficients()[1],
        sindy.model.DiscreteSINDy(sindy.Polynomial(2), STLSQ(threshold=0.05)).fit(b).coefficients())


@cap("DSC-01", "CTL-01")
def test_discrete_with_controls():
    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, (300, 1))
    x = np.zeros((300, 1))
    for k in range(299):
        x[k + 1] = 0.8 * x[k] + 0.5 * u[k] - 0.1 * x[k] * u[k]
    m = sindy.model.DiscreteSINDy(sindy.Polynomial(2), STLSQ(threshold=0.02)).fit(x, u=u)
    assert m.term_names == ["1", "x0[k]", "u0[k]", "x0[k]^2", "x0[k] u0[k]", "u0[k]^2"]
    np.testing.assert_allclose(m.coefficients()[:, 0], [0, 0.8, 0.5, 0, -0.1, 0], atol=1e-10)
    f = m._rollout(x[0], steps=20, u=u[:20])
    np.testing.assert_allclose(f.states, x[1:21], atol=1e-10)
    g = m._rollout(x[0], steps=20, u=lambda k: u[k])
    np.testing.assert_allclose(g.states, f.states)
    with pytest.raises(ValueError, match="shape"):
        m._rollout(x[0], steps=20, u=u[:10])


# ------------------------------------------------------------------ libraries
@cap("LIB-04")
def test_tensor_library_order_names_and_columns():
    x = np.random.default_rng(0).standard_normal((7, 2))
    a, b = sindy.Polynomial(1, include_bias=False), sindy.Fourier(1)
    lib = a * b
    ta, tb = a.transform(x), b.transform(x)
    want = np.stack([ta[:, i] * tb[:, j] for i in range(2) for j in range(4)], 1)
    np.testing.assert_allclose(lib.transform(x), want)
    assert lib.names(["p", "q"])[:2] == ["p sin(1 p)", "p cos(1 p)"]
    np.testing.assert_allclose(lib.transform(x, [5, 1]), want[:, [5, 1]])
    three = a * b * sindy.Polynomial(1, include_bias=False)
    assert isinstance(three, sindy.libraries.Tensor) and len(three.libraries) == 3
    np.testing.assert_allclose((a * (b * a)).transform(x), three.transform(x))
    with pytest.raises(ValueError):
        sindy.libraries.Tensor((a,))


@cap("LIB-04", "LIB-05")
def test_subset_and_generalized_combination():
    x = np.random.default_rng(1).standard_normal((9, 3))
    p = sindy.Polynomial(2, include_bias=False).on([2, 0])
    assert p.names(["a", "b", "c"]) == ["c", "a", "c^2", "c a", "a^2"]
    np.testing.assert_allclose(p.transform(x)[:, 3], x[:, 2] * x[:, 0])
    gen = sindy.Polynomial(1).on([0]) + sindy.Fourier(1).on([1, 2]) + \
        sindy.Polynomial(1, include_bias=False).on([0]) * sindy.Fourier(1).on([2])
    th = gen.transform(x)
    assert th.shape == (9, 2 + 4 + 2) and gen.names(["a", "b", "c"])[-1] == "a cos(1 c)"
    with pytest.raises(ValueError, match="duplicates"):
        sindy.Polynomial(1).on([0, 0])
    with pytest.raises(ValueError, match="out of range"):
        sindy.Polynomial(1).on([5]).transform(x)


@cap("LIB-04", "PR-14", "PR-17", "C8")
def test_tensor_library_fit_forecast_and_round_trip(tmp_path):
    t = np.arange(0, 20, 0.005)
    f = lambda tt, y: [y[1], -np.sin(y[0]) - 0.1 * y[1] + 0.3 * y[1] * np.cos(y[0])]
    x = ivp(f, [1.0, 0.0], t)
    lib = sindy.Polynomial(1, include_bias=False) + sindy.Polynomial(1) * sindy.Fourier(1).on([0])
    m = sindy.SINDy(lib, STLSQ(threshold=0.05), sindy.FiniteDifference(order=4)).fit(x, dt=0.005)
    names = dict(zip(m.term_names, m.coefficients()[:, 1]))
    assert names["1 sin(1 x0)"] == pytest.approx(-1, abs=1e-3)
    assert names["x1 cos(1 x0)"] == pytest.approx(0.3, abs=1e-3)
    fc = m._rollout([0.5, 0.0], t=np.linspace(0, 5, 101))
    np.testing.assert_allclose(fc.states, ivp(f, [0.5, 0.0], np.linspace(0, 5, 101))[1:],
                               atol=2e-3)
    sindy.save(m, tmp_path / "m.json")
    back = sindy.load(tmp_path / "m.json")
    assert back.terms == m.terms and back.term_names == m.term_names
    np.testing.assert_array_equal(back.predict_derivative(x), m.predict_derivative(x))


# ------------------------------------------------------------------ optimizer options
@cap("Q-08", "OPT-08")
def test_threshold_units():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 2)) * [1.0, 100.0]
    theta = sindy.Polynomial(2).transform(x)
    xi = np.zeros((6, 2))
    xi[1, 0], xi[2, 0], xi[5, 1], xi[4, 1] = 1.0, 0.03, 2e-3, 0.5
    y = theta @ xi
    plain = STLSQ(threshold=0.01, alpha=0).fit(theta, y)
    phys = STLSQ(threshold=0.01, alpha=0, normalize_columns=True,
                 threshold_units="physical").fit(theta, y)
    norm = STLSQ(threshold=0.01, alpha=0, normalize_columns=True).fit(theta, y)
    np.testing.assert_array_equal(phys.support, plain.support)        # scale-free selection
    np.testing.assert_allclose(phys.coef, plain.coef, rtol=1e-9, atol=1e-12)
    assert not np.array_equal(norm.support, plain.support)            # normalized semantics differ
    default = STLSQ(threshold=0.01, alpha=0, normalize_columns=True,
                    threshold_units="normalized").fit(theta, y)
    np.testing.assert_array_equal(default.coef, norm.coef)            # default unchanged (D-0014)
    with pytest.raises(ValueError, match="threshold_units"):
        STLSQ(threshold_units="si")


@cap("OPT-07")
@pytest.mark.parametrize("opt", [STLSQ(threshold=0.05), sindy.SR3(lam=0.01, max_iter=200),
                                 sindy.Lasso(alpha=1e-3, max_iter=5000)])
def test_integer_sample_weights_equal_row_duplication(opt):
    rng = np.random.default_rng(1)
    theta = rng.standard_normal((80, 5))
    y = theta @ rng.standard_normal((5, 2)) + 0.01 * rng.standard_normal((80, 2))
    w = rng.integers(0, 4, 80).astype(float)
    rows = np.repeat(np.arange(80), w.astype(int))
    a, b = opt.fit(theta, y, sample_weight=w), opt.fit(theta[rows], y[rows])
    np.testing.assert_array_equal(a.support, b.support)
    np.testing.assert_allclose(a.coef, b.coef, rtol=1e-8, atol=1e-10)
    with pytest.raises(ValueError, match="sample_weight"):
        opt.fit(theta, y, sample_weight=-w)
