"""Regression tests for M4 findings: D-0011 gate (results/reports/m4_d0011_verify.md),
CI-1..CI-5 of research/upstream/REPLAY_RECONCILIATION_M4.md."""
import warnings

import numpy as np
import pytest

import sindy
from sindy import optimizers as O
from sindy.compat import pysindy as ps


@pytest.mark.cap("OPT-03")
def test_d0011_rank_knife_edge_goes_to_svd():
    # exact κ(Θ_S) = 10000.00001 > 1e4: the old gate took Cholesky (criterion D1)
    rng = np.random.default_rng(100)
    u, _ = np.linalg.qr(rng.standard_normal((300, 6)))
    v, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    A = (u * np.r_[np.logspace(0, -3, 5), 1e-4 / (1 + 1e-9)]) @ v.T
    y = A @ np.ones((6, 1))
    assert O._solve_block(A, y, O._gram(A, y), np.ones(6, bool), [0], 0.05)[3] == "svd"


@pytest.mark.cap("OPT-03")
def test_d0011_cond_knife_edge_goes_to_svd():
    # exact cond(G) = 1e6·(1 + 1e-14) at α = 0, N = k = 3 (criterion D1)
    rng = np.random.default_rng(0)
    u, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    v, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    B = (u * np.logspace(0, -3, 3)) @ v.T
    y = B @ np.ones((3, 1))
    assert O._solve_block(B, y, O._gram(B, y), np.ones(3, bool), [0], 0.0)[3] == "svd"


@pytest.mark.cap("OPT-03")
def test_d0011_well_conditioned_still_uses_cholesky():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((500, 5))
    y = A @ np.arange(1.0, 6.0)[:, None]
    x, r, c, m = O._solve_block(A, y, O._gram(A, y), np.ones(5, bool), [0], 0.0)
    assert m == "gram-cholesky" and r == 5
    np.testing.assert_allclose(x[:, 0], np.arange(1.0, 6.0), rtol=0, atol=1e-13)


@pytest.mark.cap("OPT-03", "DSC-01")
def test_ci5_gram_path_accuracy_logistic_map():
    """Upstream test_simulate_discrete_time: the plain Gram solve was ~1e-12 off and the
    97-step chaotic rollout missed 0.874363 by 2.7e-5; refinement restores SVD accuracy."""
    x = np.empty(100)
    x[0] = 0.5
    for k in range(99):
        x[k + 1] = 3.6 * x[k] * (1 - x[k])
    m = sindy.DiscreteSINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.1)).fit(x[:, None])
    assert m.status.solver.solve_method == ("gram-cholesky",) or \
        list(m.status.solver.solve_method) == ["gram-cholesky"]      # the fast path is exercised
    np.testing.assert_allclose(np.asarray(m.coefficients)[:, 0], [0, 3.6, -3.6], atol=1e-14)
    f = m.forecast(np.array([0.5]), steps=99, include_initial=True).states[:, 0]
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
