"""PySINDy-v2.1.0-shaped compatibility layer (PR-27, INT-06). PySINDy is never imported."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy
from sindy.compat import pysindy as ps

cap = pytest.mark.cap


def _lorenz(t, v):
    return [10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]]


@pytest.fixture(scope="module")
def lorenz():
    t = np.arange(0, 2, 0.002)
    return solve_ivp(_lorenz, (0, t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12).y.T, 0.002


class Lasso:
    """Stand-in carrying scikit-learn's Lasso name and get_params (sklearn is not a dependency)."""

    def __init__(self, alpha=1.0, max_iter=1000, tol=1e-4, fit_intercept=True):
        self.p = dict(alpha=alpha, max_iter=max_iter, tol=tol, fit_intercept=fit_intercept,
                      positive=False, selection="cyclic")

    def get_params(self):
        return dict(self.p)


@cap("PR-27")
def test_coefficients_are_targets_by_terms_and_match_native(lorenz):
    x, dt = lorenz
    m = ps.SINDy().fit(x, t=dt)
    n = sindy.fit(x, dt=dt)
    assert m.coefficients().shape == (3, 10)
    np.testing.assert_array_equal(m.coefficients(), n.coefficients.T)
    assert m.get_feature_names()[:4] == ["1", "x0", "x1", "x2"]
    assert m.optimizer.coef_.shape == (3, 10)


@cap("PR-27")
def test_print_format_is_upstream(lorenz, capsys):
    x, dt = lorenz
    ps.SINDy().fit(x, t=dt).print()
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("(x0)' = -10.000 x0 +  10.000 x1")


@cap("PR-27", "SIM-01")
def test_simulate_includes_initial_row(lorenz):
    x, dt = lorenz
    m = ps.SINDy().fit(x, t=dt)
    t = np.arange(0, 0.5, dt)
    s = m.simulate(x[0], t)
    assert s.shape == (len(t), 3) and np.array_equal(s[0], x[0])
    assert np.max(np.abs(s - x[: len(t)])) < 1e-2


@cap("INT-06")
def test_library_fit_transform_and_names():
    lib = ps.PolynomialLibrary(degree=2)
    x = np.random.default_rng(0).standard_normal((7, 2))
    theta = lib.fit_transform(x)
    assert theta.shape == (7, 6) and lib.n_output_features_ == 6
    assert lib.get_feature_names() == ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2"]
    assert lib.get_feature_names(["a", "b"])[-1] == "b^2"
    assert [t.shape for t in lib.transform([x, x[:3]])] == [(7, 6), (3, 6)]


@cap("OPT-06", "OPT-27")
def test_raw_lasso_is_not_unbiased_but_wrapped_is(lorenz):
    """Upstream fits a raw sklearn Lasso as-is; WrappedOptimizer defaults to unbias=True."""
    x, dt = lorenz
    raw = ps.SINDy(optimizer=Lasso(alpha=2, fit_intercept=False)).fit(x, t=dt).coefficients()
    native = sindy.SINDy(optimizer=sindy.Lasso(alpha=2)).fit(x, dt=dt).coefficients.T
    np.testing.assert_array_equal(raw, native)
    wrapped = ps.SINDy(optimizer=ps.WrappedOptimizer(Lasso(alpha=2, fit_intercept=False)))
    native_u = sindy.SINDy(optimizer=sindy.Lasso(alpha=2, unbias=True)).fit(x, dt=dt)
    np.testing.assert_array_equal(wrapped.fit(x, t=dt).coefficients(), native_u.coefficients.T)
    with pytest.raises(ValueError, match="fit_intercept"):
        ps.WrappedOptimizer(Lasso())


@cap("PR-27", "OPT-11")
def test_verbose_warns_instead_of_silently_ignoring():
    with pytest.warns(UserWarning, match="OPT-11"):
        ps.STLSQ(verbose=True)
    with pytest.warns(UserWarning, match="OPT-11"):
        ps.SR3(verbose=True)


@cap("PR-27")
@pytest.mark.parametrize("name,capid", [("SSR", "OPT-23"), ("EnsembleOptimizer", "ENS-01"),
                                        ("WeakPDELibrary", "PDE-08"), ("AxesArray", "UTL-01")])
def test_unavailable_upstream_names_name_their_capability(name, capid):
    with pytest.raises(NotImplementedError, match=capid):
        getattr(ps, name)
    with pytest.raises(AttributeError):
        ps.NoSuchThing  # noqa: B018


@cap("PR-27", "LIB-04")
def test_tensor_product_is_explicitly_unsupported():
    with pytest.raises(NotImplementedError, match="LIB-04"):
        ps.PolynomialLibrary() * ps.FourierLibrary()


@cap("PR-27")
def test_v1_keywords_raise_with_hint():
    with pytest.raises(TypeError, match="relax_coeff_nu"):
        ps.SR3(nu=1.0)
    with pytest.raises(TypeError, match="feature_names"):
        ps.SINDy(feature_names=["a"])
    with pytest.raises(NotImplementedError, match="CTL-01"):
        ps.SINDy().fit(np.ones((10, 2)), t=0.1, u=np.ones((10, 1)))


@cap("PR-27", "DIF-01")
def test_private_differentiate_hook_used_by_upstream_examples():
    x = np.arange(10.0)[:, None] ** 2
    fd = ps.FiniteDifference()
    np.testing.assert_array_equal(fd._differentiate(x, 1.0), fd(x, 1.0))


@cap("PR-27", "UTL-09")
def test_prox_utilities_shape_checked_and_numpy_scalars_accepted():
    x = np.array([[-1.0, 0.2], [2.0, -0.05]])
    np.testing.assert_array_equal(ps.get_prox("l1")(x, 0.1), np.sign(x) * np.maximum(np.abs(x) - 0.1, 0))
    w = np.full_like(x, 0.1)
    assert ps.get_regularization("weighted_l0")(x, w) == pytest.approx(0.4)
    assert ps.get_regularization("l0")(x, np.float32(0.5)) == pytest.approx(2.0)   # BUG-0025 class
    with pytest.raises(ValueError, match="shape"):
        ps.get_prox("l2")(x, np.ones(3))


@cap("PR-27", "DIF-01")
def test_differentiation_keeps_1d_shape_and_sets_smoothed_x():
    x = np.sin(np.linspace(0, 3, 50))
    fd = ps.FiniteDifference()
    assert fd(x, 0.1).shape == (50,) and np.array_equal(fd.smoothed_x_, x)
    sfd = ps.SmoothedFiniteDifference()
    sfd(x, 0.1)
    assert sfd.smoothed_x_.shape == (50,) and not np.array_equal(sfd.smoothed_x_, x)


@cap("PR-27", "LIB-01")
def test_library_width_checked_and_size():
    lib = ps.PolynomialLibrary().fit(np.ones((4, 2)))
    assert lib.size == 6
    with pytest.raises(ValueError, match="features"):
        lib.transform(np.ones((4, 3)))
    with pytest.raises(sindy.NotFittedError):
        ps.FourierLibrary().get_feature_names()
    with pytest.raises(ValueError):
        ps.ConcatLibrary([])


@cap("PR-27", "OPT-29")
def test_unsupported_wrapped_regressor_defers_refusal_to_fit():
    class ElasticNet:
        pass
    opt = ps.WrappedOptimizer(ElasticNet())
    with pytest.raises(NotImplementedError, match="OPT-29"):
        opt.fit(np.ones((5, 2)), np.ones(5))
    with pytest.raises(sindy.NotFittedError):
        ps.STLSQ().complexity


@cap("PR-27")
def test_stlsq_eliminating_all_terms_warns_and_score_accepts_1d_x_dot():
    t = np.linspace(0, 1, 100)
    x = np.exp(-t)
    with pytest.warns(UserWarning, match="eliminated all"):
        ps.SINDy(optimizer=ps.STLSQ(threshold=100)).fit(x, t=t[1] - t[0])
    m = ps.SINDy().fit(x, t=t[1] - t[0])
    assert m.score(x, t=t[1] - t[0], x_dot=-x) > 0.999


@cap("PR-27", "OPT-02")
def test_non_convergence_warns_natively_and_in_compat():
    """Review M3-M-4: max_iter stops are warned (ConvergenceWarning) and recorded in status."""
    rng = np.random.default_rng(0)
    theta = rng.standard_normal((100, 6))
    y = theta @ np.array([[1.0], [0.3], [0.12], [0.0], [0.0], [0.0]]) + 0.05 * rng.standard_normal((100, 1))
    with pytest.warns(sindy.ConvergenceWarning, match="did not converge"):
        m = sindy.SINDy(sindy.Polynomial(1, include_bias=False), sindy.SR3(max_iter=1, tol=1e-12)).fit(
            theta, dt=0.1, x_dot=np.repeat(y, 6, axis=1))
    assert m.status.solver.state == "max_iter"
    with pytest.warns(sindy.ConvergenceWarning):
        ps.SR3(max_iter=1, tol=1e-12).fit(theta, y)
