"""Regression tests for the upstream bug registry (research/upstream/bugs/BUGS.md).

One test per M3-scope registry entry: each asserts that the package does NOT reproduce the
upstream defect. Entries that cannot arise by construction are listed in NOT_APPLICABLE with
the reason, so every M3-scope entry is accounted for (test_registry_accounting).
"""
import io as _io
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import sindy
from sindy.compat import pysindy as ps
from sindy.differentiation import fornberg_weights
from sindy.optimizers import penalty, prox

ROOT = Path(__file__).resolve().parents[2]
cap = pytest.mark.cap

NOT_APPLICABLE = {
    "BUG-0005": "no per-operator axis: time is always axis 0 of (T, D); other ranks raise (C1)",
    "BUG-0008": "same: smoothing is along the time axis by construction",
    "BUG-0016": "no axis attribute exists to mutate; configs are frozen dataclasses",
    "BUG-0019": "no time grid is built from dt (time_step only validates)",
    "BUG-0035": "no scikit-learn estimator API (Q-04); GridSearchCV cannot be used silently",
}
TESTED = set()


def _tested(bug_id):
    TESTED.add(bug_id)
    return cap(bug_id)


def _lorenz_model():
    t = np.arange(0, 2, 0.002)
    from scipy.integrate import solve_ivp
    x = solve_ivp(lambda _t, v: [10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]],
                  (0, t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12).y.T
    return sindy.fit(x, dt=0.002), x


@_tested("BUG-0001")
def test_bug0001_no_silent_truncation():
    t = np.linspace(0, 0.5, 201)
    x = (1 / (1 - t))[:, None]
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.1)).fit(x, t=t, x_dot=x ** 2)
    f = m._rollout([1.0], t=np.linspace(0, 2, 21))
    assert f.states.shape == (20, 1) and not f.status.ok and np.isnan(f.states[-1, 0])


@_tested("BUG-0002")
@_tested("BUG-0003")
@pytest.mark.cap("SIM-02")
def test_bug0002_0003_compat_odeint_is_explicit():
    t = np.linspace(0, 0.5, 201)
    x = (1 / (1 - t))[:, None]
    m = ps.SINDy(feature_library=ps.PolynomialLibrary(2), optimizer=ps.STLSQ(threshold=0.1))
    m.fit(x, t=t, x_dot=x ** 2)
    with pytest.warns(UserWarning) as rec:
        out = m.simulate([1.0], np.linspace(0, 2, 21), integrator="odeint")
    msgs = " ".join(str(w.message) for w in rec)
    assert "odeint" in msgs and "simulation failed" in msgs
    assert out.shape == (21, 1) and np.isnan(out[-1, 0])          # never finite non-solutions


@_tested("BUG-0004")
def test_bug0004_sr3_small_max_iter():
    theta = np.random.default_rng(0).standard_normal((50, 4))
    for k in range(1, 10):
        sindy.SR3(max_iter=k).fit(theta, theta[:, :2])


@_tested("BUG-0006")
def test_bug0006_even_d_odd_order_refused():
    with pytest.raises(ValueError):
        sindy.FiniteDifference(order=3, d=2)


@_tested("BUG-0007")
def test_bug0007_non_uniform_t_never_assumed_uniform():
    # M3 refused irregular grids; M4 differentiates on the actual times. x0 = t, x1 = t²
    # gives x0' = 1, x1' = 2 x0 exactly (3-point stencils are exact for quadratics on any grid);
    # treating the grid as uniform would not.
    t = np.linspace(0, 1, 50) ** 2
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.1)).fit(np.stack([t, t * t], 1), t=t)
    np.testing.assert_allclose(m.coefficients(), [[1, 0], [0, 2], [0, 0]], atol=1e-9)
    assert m.dt is None and m.status.irregular == (0,)


@_tested("BUG-0009")
def test_bug0009_no_shared_mutable_defaults():
    a, b = sindy.SmoothedFiniteDifference(), sindy.SmoothedFiniteDifference(window_length=5)
    assert a.window_length == 11 and b.window_length == 5
    ps.SmoothedFiniteDifference(smoother_kws={"window_length": 5})
    assert ps.SmoothedFiniteDifference().native.window_length == 11
    kws = {"window_length": 7}
    ps.SmoothedFiniteDifference(smoother_kws=kws)
    assert kws == {"window_length": 7}                             # caller's dict not mutated


@_tested("BUG-0010")
def test_bug0010_zero_column_normalization_actionable():
    theta = np.random.default_rng(0).standard_normal((30, 3))
    theta[:, 1] = 0
    with pytest.raises(ValueError, match="identically zero"):
        sindy.STLSQ(normalize_columns=True).fit(theta, theta[:, :1])


@_tested("BUG-0011")
@pytest.mark.parametrize("dt", [np.float32(0.01), np.int64(1), np.float16(0.5)])
def test_bug0011_numpy_scalar_dt(dt):
    x = np.random.default_rng(0).standard_normal((30, 2))
    assert sindy.fit(x, dt=dt).dt == float(dt)


@_tested("BUG-0012")
def test_bug0012_complexity_threshold_zero():
    x = np.random.default_rng(0).standard_normal((40, 2))
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.0)).fit(x, dt=0.1, x_dot=x)
    assert m.complexity == int(np.count_nonzero(m.coefficients())) == 6


@_tested("BUG-0013")
def test_bug0013_rows_with_any_nan_dropped_and_counted():
    t = np.arange(30) * 0.1
    x = np.stack([np.sin(t), np.cos(t)], 1)
    m = sindy.SINDy(differentiation=sindy.FiniteDifference(boundary="drop")).fit(x, dt=0.1)
    assert m.status.n_dropped == 2 and m.status.n_samples == 28
    with pytest.raises(ValueError, match="non-finite"):                # partial NaN input refused
        sindy.fit(np.where(np.arange(60).reshape(30, 2) == 5, np.nan, x), dt=0.1)


@_tested("BUG-0014")
def test_bug0014_score_uses_regression_state():
    rng = np.random.default_rng(0)
    t = np.arange(0, 10, 0.01)
    x = np.stack([np.sin(t), np.cos(t)], 1) + 0.02 * rng.standard_normal((1000, 2))
    m = sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0.1),
                    sindy.SmoothedFiniteDifference()).fit(x, dt=0.01)
    dx, used = m.differentiation.apply(x, 0.01)
    assert m.score(x, dt=0.01) == pytest.approx(sindy.model.r2_score(dx, m.predict_derivative(used)))


@_tested("BUG-0015")
def test_bug0015_custom_arity():
    lib = sindy.Custom([np.add, lambda a, scale=3.0: scale * a])
    assert lib.arities == (2, 1)
    assert lib.transform(np.ones((2, 2))).shape == (2, 3)


@_tested("BUG-0020")
@_tested("BUG-0021")
def test_bug0020_0021_conditioning_reported_not_silenced():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((100, 3))
    theta = np.column_stack([a, a[:, 0] + 1e-13 * rng.standard_normal(100)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = sindy.STLSQ(threshold=0.0, alpha=0.0, max_iter=1).fit(theta, a[:, :1])
    assert r.status.cond[0] > 1e10                                   # reported, no warning spam


@_tested("BUG-0022")
def test_bug0022_replace_validates():
    with pytest.raises(ValueError):
        sindy.STLSQ().replace(max_iter=0)
    with pytest.raises(ValueError):
        sindy.SR3().replace(nu=-1.0)


@_tested("BUG-0023")
def test_bug0023_initial_guess_in_physical_units():
    rng = np.random.default_rng(0)
    theta = rng.standard_normal((200, 4)) * np.array([1.0, 100.0, 0.01, 10.0])
    xi = np.array([[1.0], [0.02], [50.0], [0.0]])
    y = theta @ xi
    r = sindy.SR3(lam=0.0, regularizer="l1", normalize_columns=True, initial_guess=xi,
                  max_iter=1).fit(theta, y)
    np.testing.assert_allclose(r.coef, xi, rtol=1e-8, atol=1e-10)    # already optimal: unchanged


@_tested("BUG-0024")
def test_bug0024_feature_names_length():
    with pytest.raises(ValueError, match="feature_names"):
        sindy.fit(np.random.rand(20, 3), dt=0.1, feature_names=["a", "b"])


@_tested("BUG-0025")
def test_bug0025_prox_numpy_scalar_weights():
    x = np.array([-1.0, 0.2, 2.0])
    for w in (np.float32(0.5), np.int64(1), 0.5):
        prox("l1", x, w)
        penalty("l0", x, w)


@_tested("BUG-0026")
def test_bug0026_configs_copy_and_round_trip():
    lib = sindy.Custom([np.sin], names=["sin({})"])
    lib2 = lib.replace(include_bias=True)
    assert lib2.include_bias and lib2.functions == lib.functions and not lib.include_bias
    assert sindy.Polynomial(3).replace(degree=2) == sindy.Polynomial(2)


@_tested("BUG-0028")
def test_bug0028_integer_input():
    x = np.arange(20).reshape(10, 2)
    assert sindy.differentiation.finite_difference(x, 1).dtype == np.float64
    out = sindy.Custom([lambda a: a / 2]).transform(x)
    np.testing.assert_allclose(out[:, 0], x[:, 0] / 2)


@_tested("BUG-0029")
def test_bug0029_drop_semantics_match_docs():
    assert "NaN" in sindy.differentiation.finite_difference.__doc__
    dx = sindy.differentiation.finite_difference(np.arange(10.0)[:, None], 1.0, boundary="drop")
    assert np.isnan(dx[0, 0]) and np.isnan(dx[-1, 0]) and np.all(dx[1:-1] == 1.0)
    with pytest.raises(ValueError, match="at least 3 samples"):
        sindy.differentiation.finite_difference(np.ones((2, 1)), 1.0)


@_tested("BUG-0030")
def test_bug0030_weights_accurate_to_a_few_eps():
    from fractions import Fraction
    exact = [Fraction(1, 280), Fraction(-4, 105), Fraction(1, 5), Fraction(-4, 5), 0,
             Fraction(4, 5), Fraction(-1, 5), Fraction(4, 105), Fraction(-1, 280)]
    w = fornberg_weights(range(-4, 5), 1)
    assert np.max(np.abs(w - np.array([float(e) for e in exact]))) <= 4 * np.finfo(float).eps


@_tested("BUG-0031")
def test_bug0031_coefficient_shape_documented_correctly():
    m = sindy.fit(np.random.rand(20, 3), dt=0.1)
    assert m.coefficients().shape == (len(m.terms), 3)
    assert "(P, D)" in type(m).coefficients.__doc__


@_tested("BUG-0032")
def test_bug0032_sr3_objective_is_f():
    rng = np.random.default_rng(1)
    theta, y = rng.standard_normal((40, 5)), rng.standard_normal((40, 2))
    opt = sindy.SR3(lam=0.1, regularizer="l1", nu=0.5, max_iter=1)
    r = opt.fit(theta, y)
    w0 = np.linalg.lstsq(theta, y, rcond=None)[0]
    xi = np.linalg.solve(theta.T @ theta + np.eye(5) / 0.5, theta.T @ y + w0 / 0.5)
    w = prox("l1", xi, 0.05)
    f = 0.5 * np.sum((y - theta @ xi) ** 2) + 0.1 * np.sum(np.abs(w)) + np.sum((xi - w) ** 2)
    assert r.status.objective[0] == pytest.approx(f, rel=1e-10)


@_tested("BUG-0033")
def test_bug0033_list_targets():
    theta = np.random.default_rng(0).standard_normal((10, 2))
    r = sindy.STLSQ(threshold=0).fit(theta.tolist(), theta[:, 0].tolist())
    np.testing.assert_allclose(r.coef[:, 0], [1, 0], atol=1e-12)


@_tested("BUG-0034")
def test_bug0034_lasso_not_silently_refit():
    rng = np.random.default_rng(0)
    theta = rng.standard_normal((100, 3))
    y = theta @ np.array([[1.0], [0.5], [0.0]])
    lasso = sindy.Lasso(alpha=0.1, tol=1e-10).fit(theta, y).coef
    ols = np.linalg.lstsq(theta[:, :2], y, rcond=None)[0]
    assert abs(lasso[0, 0] - ols[0, 0]) > 0.05                       # shrunk, not the OLS refit


@_tested("BUG-0043")
def test_bug0043_nested_list_is_refused_not_misread():
    rows = np.random.default_rng(0).standard_normal((20, 2)).tolist()
    with pytest.raises(TypeError, match="np.asarray"):
        sindy.fit(rows, dt=0.1)
    sindy.fit(np.asarray(rows), dt=0.1)


@_tested("BUG-0082")
def test_bug0082_no_warning_on_1d_input():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sindy.SINDy(sindy.Polynomial(1), sindy.STLSQ(threshold=0)).fit(np.sin(np.arange(20.0)), dt=1.0)


@_tested("BUG-0083")
def test_bug0083_compat_predict_uses_reported_coefficients():
    class Lasso:
        def get_params(self):
            return dict(alpha=0.5, max_iter=1000, tol=1e-4, fit_intercept=False)
    x = np.random.default_rng(0).standard_normal((200, 2))
    m = ps.SINDy(optimizer=ps.WrappedOptimizer(Lasso(), unbias=True))
    m.fit(x, t=0.1, x_dot=x @ np.array([[1.0, 0.3], [-0.4, 2.0]]))
    theta = sindy.Polynomial(2).transform(x)
    np.testing.assert_allclose(m.predict(x), theta @ m.coefficients().T, rtol=1e-12, atol=1e-12)
    # M6.5c (repro/BUG-0083.py, M6-R12): upstream also predicts on the normalized columns
    # (1.4e4 off at a derivative scale of 200). A NumPy ridge regressor stands in for
    # sklearn's Ridge (sklearn is not a dependency).
    class Ridge:
        def __init__(self, alpha=1e-3):
            self.alpha = alpha

        def get_params(self, deep=True):
            return {"alpha": self.alpha}

        def set_params(self, **kw):
            self.alpha = kw.get("alpha", self.alpha)
            return self

        def fit(self, x, y):
            self.coef_ = np.linalg.solve(x.T @ x + self.alpha * np.eye(x.shape[1]), x.T @ y)
            self.intercept_ = 0.0
            return self

        def predict(self, x):
            return x @ self.coef_
    from scipy.linalg import expm
    a = np.array([[-0.1, 2.0], [-2.0, -0.1]])
    step = expm(a * 0.01)
    x = np.empty((1000, 2))
    x[0] = [2.0, 0.0]
    for k in range(999):
        x[k + 1] = step @ x[k]
    x = x * [1.0, 50.0]
    for opt in (ps.WrappedOptimizer(Ridge(), normalize_columns=True),
                ps.WrappedOptimizer(Ridge(), unbias=True)):
        m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1, include_bias=False),
                     optimizer=opt)
        m.fit(x, t=0.01)
        coef = np.asarray(m.coefficients())
        np.testing.assert_allclose(m.predict(x), x @ coef.T, rtol=1e-12, atol=1e-9)
        assert np.abs(coef - a * [[1.0, 1 / 50.0], [50.0, 1.0]]).max() < 0.05


def test_registry_accounting():
    """Every confirmed M3-scope registry entry is either tested here or explicitly N/A."""
    reg = [json.loads(line) for line in (ROOT / "research/upstream/bugs/registry.jsonl").open()]
    m3 = {r["id"] for r in reg if r.get("m3_scope") and r["status"] == "confirmed"}
    m3 -= {"BUG-0017", "BUG-0018", "BUG-0027"}   # cvxpy/main-only/TensoredLibrary: no M3 code path
    missing = m3 - TESTED - set(NOT_APPLICABLE)
    assert not missing, sorted(missing)
