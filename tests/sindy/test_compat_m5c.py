"""PySINDy-shaped M5c variant wrappers in sindy.compat.pysindy (PR-27; OPT-10, OPT-13, OPT-17,
ENS-01..03, LIB-17, UTL-11): each wrapper must reproduce the native call it maps to exactly
(thin mappings, no numerics of their own) and refuse what the native API lacks."""
import warnings

import numpy as np
import pytest

import sindy
from sindy import optimizers as nopt
from sindy.compat import pysindy as ps

cap = pytest.mark.cap
RNG = np.random.default_rng(0)


def _data(n=120, d=3):
    x = RNG.standard_normal((n, d))
    theta = sindy.Polynomial(2).transform(x)
    xi = np.zeros((theta.shape[1], d))
    xi[1, 0], xi[2, 1], xi[4, 2], xi[0, 1] = 1.5, -2.0, 0.7, 0.3
    return theta, theta @ xi + 1e-3 * RNG.standard_normal((n, d))


@cap("OPT-17", "PR-27")
@pytest.mark.parametrize("order", ["target", "feature"])
def test_constrained_sr3_is_native_with_upstream_output(order):
    theta, y = _data()
    p, d = theta.shape[1], y.shape[1]
    c = np.zeros((2, p * d))
    c[0, 3], c[1, p + 1 if order == "target" else d + 1] = 1.0, 1.0
    rhs = np.array([0.25, -1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = ps.ConstrainedSR3(reg_weight_lam=0.01, relax_coeff_nu=0.5, constraint_lhs=c,
                                constraint_rhs=rhs, constraint_order=order, max_iter=200)
        got.fit(theta, y)
    ref = nopt.ConstrainedSR3(lam=0.01, nu=0.5, max_iter=200, constraint_lhs=c,
                              constraint_rhs=rhs, constraint_order=order,
                              project_output=False).fit(theta, y)
    np.testing.assert_array_equal(got.coef_, ref.coef.T)
    assert got.constraint_order == order                           # passed explicitly


@cap("OPT-17", "OPT-13", "PR-27")
def test_constrained_sr3_without_constraints_is_native_sr3_and_weights_map():
    theta, y = _data()
    got = ps.ConstrainedSR3(reg_weight_lam=0.02).fit(theta, y)
    ref = nopt.SR3(lam=0.02).fit(theta, y)
    np.testing.assert_array_equal(got.coef_, ref.coef.T)
    w = RNG.uniform(0.0, 0.05, (y.shape[1], theta.shape[1]))     # upstream (D, P)
    for reg in ("weighted_l1", "l1"):                              # array + plain name too
        got = ps.SR3(reg_weight_lam=w, regularizer=reg).fit(theta, y)
        ref = nopt.SR3(lam=1.0, regularizer="weighted_l1", weights=w.T).fit(theta, y)
        np.testing.assert_array_equal(got.coef_, ref.coef.T)


@cap("OPT-13", "OPT-18", "PR-27")
def test_sr3_parameter_checks_and_refusals():
    with pytest.raises(ValueError, match="2d array"):
        ps.SR3(regularizer="weighted_l1", reg_weight_lam=0.1)
    with pytest.raises(ValueError, match="negative"):
        ps.ConstrainedSR3(reg_weight_lam=-np.ones((2, 2)))
    with pytest.raises(ValueError, match="between 0 and 1"):
        ps.SR3(trimming_fraction=2)
    with pytest.raises(NotImplementedError, match="OPT-14"):
        ps.ConstrainedSR3(trimming_fraction=0.1)
    c, d = np.zeros((1, 30)), np.zeros(1)
    with pytest.raises(ValueError, match="convex"):
        ps.ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, inequality_constraints=True)
    with pytest.raises(ValueError, match="requires constraint_lhs"):
        ps.ConstrainedSR3(inequality_constraints=True, regularizer="l1")
    with pytest.raises(NotImplementedError, match="pysindy_ref"):
        ps.ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, inequality_constraints=True,
                          regularizer="l1")
    with pytest.raises(ValueError, match="unbias"):
        ps.ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, unbias=True)
    with pytest.warns(UserWarning, match="Assuming equality"):
        ps.ConstrainedSR3(constraint_lhs=c, constraint_rhs=d)


@cap("OPT-10", "PR-27")
def test_stlsq_sparse_ind_splits_native_coefficients():
    theta, y = _data()
    s = [4, 1, 7]
    got = ps.STLSQ(threshold=0.1, alpha=0.05, sparse_ind=s).fit(theta, y)
    ref = nopt.STLSQ(threshold=0.1, alpha=0.05, sparse_ind=tuple(s)).fit(theta, y)
    rest = [i for i in range(theta.shape[1]) if i not in s]
    np.testing.assert_array_equal(got.coef_, ref.coef[s].T)
    np.testing.assert_array_equal(got.optvar_non_sparse_, ref.coef[rest].T)
    np.testing.assert_array_equal(got.ind_non_sparse_, ref.support[rest].T)
    np.testing.assert_array_equal(got.predict(theta), theta @ ref.coef)
    m = ps.SINDy(optimizer=ps.STLSQ(sparse_ind=[1, 2])).fit(RNG.standard_normal((50, 2)), t=0.1)
    assert m.coefficients().shape == (2, 6)                          # full Ξ for the model
    assert m.optimizer.coef_.shape == (2, 2)


@cap("ENS-01", "ENS-02", "ENS-03", "PR-27")
def test_ensemble_maps_arguments_seed_and_aggregator():
    theta, y = _data()
    seen = []

    def agg(models):
        seen.append(models)
        return np.mean(models, axis=0)

    np.random.seed(7)
    got = ps.EnsembleOptimizer(ps.STLSQ(threshold=0.05), bagging=True, library_ensemble=True,
                               n_models=6, n_subset=80, replace=False,
                               ensemble_aggregator=agg).fit(theta, y)
    np.random.seed(7)
    seed = int(np.random.randint(0, 2**31 - 1))
    ref = sindy.Ensemble(nopt.STLSQ(threshold=0.05), bagging=True, library_ensemble=True,
                         n_models=6, n_subset=80, with_replacement=False,
                         aggregator="mean", seed=seed).fit(theta, y)
    np.testing.assert_array_equal(got.coef_, ref.coef.T)
    assert len(got.coef_list) == 6 and got.coef_list[0].shape == (y.shape[1], theta.shape[1])
    np.testing.assert_array_equal(np.array(got.coef_list), ref.coef_list.transpose(0, 2, 1))
    assert isinstance(seen[0], list) and seen[0][0].shape == (y.shape[1], theta.shape[1])
    np.random.seed(7)
    again = ps.EnsembleOptimizer(ps.STLSQ(threshold=0.05), bagging=True).fit(theta, y)
    np.random.seed(7)
    np.testing.assert_array_equal(
        again.coef_, ps.EnsembleOptimizer(ps.STLSQ(threshold=0.05), bagging=True)
        .fit(theta, y).coef_)
    with pytest.raises(ValueError, match="use another optimizer"):
        ps.EnsembleOptimizer(ps.STLSQ())


@cap("ENS-01", "PR-27")
def test_ensemble_in_sindy_sets_coef_list():
    x = RNG.standard_normal((80, 2))
    m = ps.SINDy(optimizer=ps.EnsembleOptimizer(ps.STLSQ(), bagging=True, n_models=4))
    m.fit(x, t=0.1)
    assert len(m.optimizer.coef_list) == 4
    np.testing.assert_array_equal(m.optimizer.coef_, m.coefficients())


@cap("LIB-17", "PR-27")
def test_parameterized_library_is_native_parameterized():
    lib = ps.ParameterizedLibrary(parameter_library=ps.PolynomialLibrary(1),
                                  feature_library=ps.PolynomialLibrary(2),
                                  num_parameters=1, num_features=2)
    ref = sindy.libraries.parameterized(sindy.Polynomial(2), sindy.Polynomial(1), 2, 1)
    x = RNG.standard_normal((30, 3))
    np.testing.assert_array_equal(lib.fit_transform(x), ref.transform(x))
    assert lib.get_feature_names(["a", "b", "c"]) == ref.names(["a", "b", "c"])
    for bad in (dict(num_parameters=0), dict(feature_library=None)):
        with pytest.raises(ValueError):
            ps.ParameterizedLibrary(**bad)
    field = ps.PDELibrary(function_library=ps.PolynomialLibrary(1, include_bias=False),
                          derivative_order=2, spatial_grid=np.linspace(0, 1, 8))
    with pytest.raises(NotImplementedError, match="PDE-01"):
        ps.ParameterizedLibrary(feature_library=field, num_parameters=1, num_features=1)


@cap("UTL-11", "PR-27")
def test_reorder_constraints_any_dtype_two_d():
    tgt = np.array([f"t{i}f{j}" for i in range(2) for j in range(3)])
    feat = np.array([f"t{i}f{j}" for j in range(3) for i in range(2)])
    out = ps.reorder_constraints(tgt, 3, "feature")
    assert out.shape == (1, 6)
    np.testing.assert_array_equal(out[0], feat)
    np.testing.assert_array_equal(ps.reorder_constraints(feat, 3, "target")[0], tgt)
    c = RNG.standard_normal((4, 12))
    np.testing.assert_array_equal(ps.reorder_constraints(c, 4, "target"),
                                  sindy.optimizers.reorder_constraints(c, 4, "target"))


@cap("OPT-29", "PR-27")
def test_unsupported_wrapped_regressor_is_refused_in_sindy():
    class ElasticNet:
        def get_params(self):
            return {}

    with pytest.raises(ps.InvalidParameterError, match="implementing 'fit' and 'predict'"):
        ps.SINDy(optimizer=ps.WrappedOptimizer(ElasticNet())).fit(RNG.standard_normal((20, 2)),
                                                                  t=0.1)
    with pytest.raises(ps.NotFittedError):
        ps.STLSQ().predict(np.ones((1, 3)))
