"""Sparse regression: exact recovery, status, rank reporting, prox table, KKT conditions."""
import numpy as np
import pytest

import sindy
from sindy.optimizers import lstsq_svd, penalty, prox

cap = pytest.mark.cap


def _problem(n=200, p=8, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    theta = rng.standard_normal((n, p))
    xi = np.zeros((p, 3))
    xi[1, 0], xi[4, 0], xi[2, 1], xi[7, 2], xi[0, 2] = 2.0, -1.5, 0.8, 3.0, -0.6
    return theta, theta @ xi + noise * rng.standard_normal((n, 3)), xi


@cap("OPT-08", "OPT-01", "OPT-06", "C4")
def test_stlsq_exact_recovery():
    theta, y, xi = _problem()
    r = sindy.STLSQ(threshold=0.3).fit(theta, y)
    np.testing.assert_allclose(r.coef, xi, atol=1e-12)
    np.testing.assert_array_equal(r.support, xi != 0)
    assert r.status.ok and r.status.state == "converged"
    assert r.status.rank == r.status.n_columns == (2, 1, 2)


@cap("OPT-08")
def test_stlsq_ridge_without_unbias_matches_closed_form():
    theta, y, xi = _problem(noise=0.01)
    r = sindy.STLSQ(threshold=0.0, alpha=0.7, unbias=False).fit(theta, y)
    ref = np.linalg.solve(theta.T @ theta + 0.7 * np.eye(theta.shape[1]), theta.T @ y)
    np.testing.assert_allclose(r.coef, ref, rtol=1e-10, atol=1e-12)


@cap("MOD-06", "OPT-08")
def test_complexity_threshold_zero_not_off_by_one():
    """STLSQ.complexity at threshold 0 counts the zero intercept upstream (OP-B-20)."""
    theta, y, _ = _problem()
    m = sindy.SINDy(sindy.libraries.FunctionLibrary(lambda x: theta, tuple(f"c{i}" for i in range(8))),
                    sindy.STLSQ(threshold=0.0))
    m.fit(np.zeros((200, 3)), dt=1.0, x_dot=y)
    assert m.complexity == 24


@cap("OPT-08", "DIA-01", "C5")
def test_stlsq_eliminates_everything_and_max_iter():
    theta, y, _ = _problem()
    r = sindy.STLSQ(threshold=100.0).fit(theta, y)
    assert not r.coef.any() and not r.support.any() and "eliminated" in r.status.message
    r = sindy.STLSQ(threshold=0.3, max_iter=1).fit(theta, y)
    assert r.status.state == "max_iter" and not r.status.ok


@cap("OPT-08", "PR-18", "C5")
def test_rank_deficiency_is_reported():
    """Duplicate columns: LU-based solves do not flag this (H-0003); the SVD path does."""
    theta, y, _ = _problem()
    theta = np.column_stack([theta, theta[:, 1]])
    r = sindy.STLSQ(threshold=0.0, alpha=0.0, unbias=False).fit(theta, y)
    assert r.status.rank_deficient and r.status.rank == (8, 8, 8) and r.status.n_columns == (9, 9, 9)
    assert np.isinf(r.status.cond[0]) or r.status.cond[0] > 1e14
    np.testing.assert_allclose(theta @ r.coef, y, atol=1e-10)  # still a least-squares solution


@cap("OPT-08", "C5")
def test_svd_solve_accurate_when_normal_equations_fail():
    """cond(Θ) ~ 1e9: normal equations square it (1e18 > 1/eps); the SVD solve stays accurate."""
    rng = np.random.default_rng(3)
    u, _ = np.linalg.qr(rng.standard_normal((300, 4)))
    v, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    a = u @ np.diag([1.0, 1e-3, 1e-6, 1e-9]) @ v.T
    x_true = np.array([[1.0], [-2.0], [0.5], [3.0]])
    b = a @ x_true
    x, rank, cond = lstsq_svd(a, b)
    assert rank == 4 and 1e8 < cond < 1e10
    assert np.max(np.abs(x - x_true)) < 1e-5
    x_ne = np.linalg.solve(a.T @ a, a.T @ b)
    assert np.max(np.abs(x_ne - x_true)) > 100 * np.max(np.abs(x - x_true))


@cap("OPT-03")
def test_normalize_columns_semantics_and_zero_column():
    theta, y, xi = _problem()
    scale = np.array([1, 10, 100, 1, 1000, 1, 1, 0.1])
    r = sindy.STLSQ(threshold=0.3, normalize_columns=True).fit(theta * scale, y)
    np.testing.assert_allclose(r.coef * scale[:, None], xi, atol=1e-10)
    assert r.status.column_scale is not None
    bad = theta.copy()
    bad[:, 3] = 0
    with pytest.raises(ValueError, match=r"identically zero"):
        sindy.STLSQ(normalize_columns=True).fit(bad, y)


@cap("OPT-04", "OPT-02")
def test_initial_guess_and_max_iter_validation():
    theta, y, xi = _problem()
    with pytest.raises(ValueError, match="initial_guess"):
        sindy.SR3(initial_guess=np.zeros((3, 8))).fit(theta, y)
    r = sindy.SR3(lam=0.01, initial_guess=xi).fit(theta, y)
    assert r.status.iterations <= 2
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            sindy.STLSQ(max_iter=bad)


@cap("UTL-09")
def test_prox_and_penalty_reference_table():
    x = np.array([-2.0, -0.5, 0.0, 0.3, 1.5])
    np.testing.assert_array_equal(prox("l0", x, 0.5), [-2.0, 0, 0, 0, 1.5])     # thr sqrt(1)=1
    np.testing.assert_allclose(prox("l1", x, 0.4), [-1.6, -0.1, 0, 0, 1.1])
    np.testing.assert_allclose(prox("l2", x, 0.5), x / 2)
    assert penalty("l0", x, 2.0) == 8.0
    assert penalty("l1", x, 1.0) == pytest.approx(4.3)
    assert penalty("l2", x, 1.0) == pytest.approx(6.59)


@cap("OPT-12", "OPT-16", "OPT-11")
@pytest.mark.parametrize("reg", ["l0", "l1", "l2"])
def test_sr3_converges_with_small_max_iter(reg):
    """max_iter < 10 crashes upstream with ZeroDivisionError (OP-B-1)."""
    theta, y, xi = _problem()
    r = sindy.SR3(lam=0.02, regularizer=reg, max_iter=5).fit(theta, y)
    assert r.status.iterations <= 5 and len(r.status.objective) == r.status.iterations
    r = sindy.SR3(lam=0.02, regularizer=reg, max_iter=2000, tol=1e-12).fit(theta, y)
    assert r.status.ok
    obj = np.array(r.status.objective)
    if reg != "l0":  # convex: the true objective decreases monotonically
        assert np.all(np.diff(obj) <= 1e-9 * abs(obj[0]))


@cap("OPT-12", "OPT-15")
def test_sr3_l0_recovers_support_and_weight_conversion():
    theta, y, xi = _problem()
    lam = sindy.SR3.l0_weight(0.3, nu=1.0)
    assert lam == pytest.approx(0.045)
    r = sindy.SR3(lam=lam, regularizer="l0", max_iter=200, unbias=True).fit(theta, y)
    np.testing.assert_array_equal(r.support, xi != 0)
    np.testing.assert_allclose(r.coef, xi, atol=1e-10)


@cap("OPT-12")
def test_sr3_underdetermined_solve_exact():
    rng = np.random.default_rng(4)
    theta, y = rng.standard_normal((5, 12)), rng.standard_normal((5, 2))
    r = sindy.SR3(lam=0.0, regularizer="l1", nu=0.5, max_iter=1).fit(theta, y)
    w0 = np.linalg.lstsq(theta, y, rcond=None)[0]
    ref = np.linalg.solve(theta.T @ theta + np.eye(12) / 0.5, theta.T @ y + w0 / 0.5)
    np.testing.assert_allclose(r.coef, ref, rtol=1e-9, atol=1e-12)


@cap("OPT-28")
def test_lasso_orthogonal_design_is_soft_threshold():
    n = 64
    q, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((n, 4)))
    theta = q * np.sqrt(n)                 # ΘᵀΘ/N = I
    w = np.array([[1.0], [-0.05], [0.4], [0.0]])
    y = theta @ w
    r = sindy.Lasso(alpha=0.1, tol=1e-12, max_iter=10000).fit(theta, y)
    np.testing.assert_allclose(r.coef[:, 0], [0.9, 0.0, 0.3, 0.0], atol=1e-10)


@cap("OPT-28")
def test_lasso_kkt():
    theta, y, _ = _problem(noise=0.05)
    alpha = 0.05
    r = sindy.Lasso(alpha=alpha, tol=1e-10, max_iter=100000).fit(theta, y)
    g = theta.T @ (y - theta @ r.coef) / theta.shape[0]
    on = r.coef != 0
    np.testing.assert_allclose(g[on], alpha * np.sign(r.coef[on]), atol=1e-6)
    assert np.all(np.abs(g[~on]) <= alpha + 1e-6)
    assert r.status.ok


@cap("OPT-01", "C1")
def test_inputs_not_mutated_and_validated():
    theta, y, _ = _problem()
    t0, y0 = theta.copy(), y.copy()
    for opt in (sindy.STLSQ(), sindy.SR3(), sindy.Lasso(alpha=0.01)):
        opt.fit(theta, y)
        np.testing.assert_array_equal(theta, t0)
        np.testing.assert_array_equal(y, y0)
    with pytest.raises(ValueError):
        sindy.STLSQ().fit(theta, y[:-1])
    bad = theta.copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        sindy.STLSQ().fit(bad, y)


@cap("OPT-13")
def test_weighted_sr3_is_actionable_error():
    with pytest.raises(NotImplementedError, match="OPT-13"):
        sindy.SR3(regularizer="weighted_l1")


@cap("INT-01")
def test_params_replace_round_trip():
    o = sindy.STLSQ(threshold=0.2)
    o2 = o.replace(alpha=0.1)
    assert o.alpha == 0.05 and o2.alpha == 0.1 and o2.threshold == 0.2
    from sindy.optimizers import from_params
    for opt in (o2, sindy.SR3(lam=0.3, regularizer="l1"), sindy.Lasso(alpha=0.2)):
        assert from_params(opt.params()) == opt


@pytest.mark.cap("OPT-08", "DIA-01", "C5")
def test_gram_gate_uses_svd_when_ill_conditioned_and_matches_it_when_not():
    """Normal equations only below GRAM_COND_MAX; result equals the SVD path to ~eps·cond."""
    from sindy.optimizers import GRAM_COND_MAX, lstsq_svd
    rng = np.random.default_rng(7)
    good = rng.standard_normal((500, 6))
    y = good @ rng.standard_normal((6, 2))
    r = sindy.STLSQ(threshold=0.0, alpha=0.0).fit(good, y)
    assert r.status.solve_method == ("gram-cholesky", "gram-cholesky")
    np.testing.assert_allclose(r.coef, lstsq_svd(good, y)[0], rtol=1e-12, atol=1e-13)
    u, _ = np.linalg.qr(rng.standard_normal((500, 6)))
    bad = u * np.logspace(0, -5, 6)                       # cond(Θ)=1e5 → cond(G)=1e10 > gate
    assert 1e10 > GRAM_COND_MAX
    r = sindy.STLSQ(threshold=0.0, alpha=0.0).fit(bad, bad @ np.ones((6, 1)))
    assert r.status.solve_method == ("svd",)
    np.testing.assert_allclose(r.coef, np.ones((6, 1)), rtol=1e-9)
    assert r.status.cond[0] == pytest.approx(1e5, rel=1e-6)


@pytest.mark.cap("OPT-08", "DIA-01", "C5")
@pytest.mark.parametrize("seed", range(40))
def test_gram_gate_never_certifies_rank_deficient_ridge_block(seed):
    """Review M3-M-1: duplicated columns with α > 0 must go to the SVD and report deficiency."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((300, 4))
    theta = np.column_stack([a, a[:, :2] @ rng.standard_normal(2)])      # exact dependence
    r = sindy.STLSQ(threshold=0.0, alpha=0.05, unbias=False).fit(theta, a @ np.ones((4, 1)))
    assert r.status.solve_method == ("svd",) and r.status.rank_deficient


@pytest.mark.cap("OPT-08", "DIA-01", "C5")
def test_poly_plus_identity_reports_rank_deficiency():
    x = np.random.default_rng(0).standard_normal((200, 2))
    lib = sindy.Polynomial(2) + sindy.Polynomial(1, include_bias=False)
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.0, unbias=False)).fit(x, dt=0.1, x_dot=x)
    st = m.status.solver
    assert st.rank_deficient and set(st.solve_method) == {"svd"} and max(st.rank) < 8
