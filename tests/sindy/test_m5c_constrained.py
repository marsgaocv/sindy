"""M5c: equality-constrained SR3 (OPT-17), constraint ordering (UTL-11), feasibility checks,
inequality constraints refused (OPT-18). Closed-form fixtures and recorded PySINDy 2.1.0 values."""
import warnings

import numpy as np
import pytest
import scipy.linalg as sl

import sindy
from sindy import optimizers as opt

cap = pytest.mark.cap


def problem(n=200, p=6, d=3, m=4, seed=0):
    rng = np.random.default_rng(seed)
    th = rng.standard_normal((n, p))
    y = th @ rng.standard_normal((p, d)) + 0.1 * rng.standard_normal((n, d))
    return th, y, rng.standard_normal((m, p * d)), rng.standard_normal(m)


def constrained_lstsq(th, y, c, d):
    """Independent closed form: min ||Y - ΘΞ||² s.t. C·vec(Ξ) = d by the null-space method
    (vec(Ξ) = Ξ.ravel(), "feature" order)."""
    p, k = th.shape[1], y.shape[1]
    a = np.kron(th, np.eye(k))                      # a @ Ξ.ravel() == (Θ Ξ).ravel()
    x0 = np.linalg.lstsq(c, d, rcond=None)[0]
    z = sl.null_space(c)
    w = np.linalg.lstsq(a @ z, y.ravel() - a @ x0, rcond=None)[0]
    return (x0 + z @ w).reshape(p, k)


def exact(c, d, **kw):
    """lam = 0: the SR3 fixed point is the constrained least-squares solution."""
    return sindy.ConstrainedSR3(lam=0.0, nu=100.0, tol=1e-14, max_iter=5000, constraint_lhs=c,
                                constraint_rhs=d, **kw)


def violation(coef, c, d):
    """The checker used by the tests and the mutation control: max |C·vec(Ξ) - d|."""
    return float(np.max(np.abs(c @ coef.ravel() - d)))


@cap("OPT-17")
def test_matches_closed_form_constrained_least_squares():
    th, y, c, d = problem()
    ref = constrained_lstsq(th, y, c, d)
    r = exact(c, d).fit(th, y)
    assert r.status.ok
    np.testing.assert_allclose(r.coef, ref, atol=1e-12)
    assert violation(r.coef, c, d) < 1e-12
    assert r.status.constraint_residual == pytest.approx(violation(r.coef, c, d), abs=1e-15)
    assert "constraint_residual" in r.status.as_dict()


@cap("OPT-17", "UTL-11")
def test_target_order_and_reorder_constraints():
    th, y, c, d = problem()
    ct = sindy.optimizers.reorder_constraints(c, 6, output_order="target")
    np.testing.assert_array_equal(sindy.optimizers.reorder_constraints(ct, 6, output_order="feature"), c)
    r = exact(ct, d, constraint_order="target").fit(th, y)
    np.testing.assert_allclose(r.coef, constrained_lstsq(th, y, c, d), atol=1e-12)
    # PySINDy 2.1.0 utils.reorder_constraints(np.arange(12.)[None], 4, output_order=...)
    a = np.arange(12.0)[None]
    assert sindy.optimizers.reorder_constraints(a, 4, "feature").tolist() == \
        [[0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]]
    assert sindy.optimizers.reorder_constraints(a, 4, "target").tolist() == \
        [[0.0, 3.0, 6.0, 9.0, 1.0, 4.0, 7.0, 10.0, 2.0, 5.0, 8.0, 11.0]]
    assert sindy.optimizers.reorder_constraints(a[0], 4, "feature").shape == (12,)
    with pytest.raises(ValueError):
        sindy.optimizers.reorder_constraints(a, 5)
    with pytest.raises(ValueError):
        sindy.optimizers.reorder_constraints(a, 4, "rows")


@cap("OPT-17")
def test_constraints_act_on_physical_coefficients_with_normalization():
    th, y, c, d = problem()
    th = th * np.array([1e-2, 1, 10, 3, 0.5, 100])
    r = exact(c, d, normalize_columns=True).fit(th, y)
    np.testing.assert_allclose(r.coef, constrained_lstsq(th, y, c, d), rtol=1e-9, atol=1e-11)
    assert r.status.constraint_residual < 1e-11


@cap("OPT-17", "C5")
def test_inconsistent_constraints_rejected_with_ranks():
    th, y, c, d = problem()
    cc, dd = np.vstack([c, c[:1]]), np.r_[d, d[0] + 1.0]
    with pytest.raises(ValueError, match=r"rank\(C\) = 4 but rank\(\[C \| d\]\) = 5"):
        exact(cc, dd).fit(th, y)
    with pytest.raises(ValueError, match="zero"):
        exact(np.zeros((1, 18)), np.zeros(1)).fit(th, y)


@cap("OPT-17")
def test_redundant_rows_warn_and_give_the_same_solution():
    th, y, c, d = problem()
    cc, dd = np.vstack([c, 2 * c[:1] - c[1:2]]), np.r_[d, 2 * d[0] - d[1]]
    with pytest.warns(UserWarning, match="1 of 5 equality constraints are redundant"):
        r = exact(cc, dd).fit(th, y)
    np.testing.assert_allclose(r.coef, constrained_lstsq(th, y, c, d), atol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # independent rows: no warning
        exact(c, d).fit(th, y)


def sparse_problem():
    rng = np.random.default_rng(5)
    th = rng.standard_normal((60, 4))
    xi = np.array([[1.0, 0, 0.3], [0, -2, 0], [0.05, 0, 1], [0, 0.5, 0]])
    y = th @ xi + 0.01 * rng.standard_normal((60, 3))
    c = np.zeros((2, 12))
    c[0, 0] = c[0, 1] = 1.0          # Ξ[0,0] + Ξ[0,1] = 1
    c[1, 6] = 1.0                    # Ξ[2,0] = 0.05 (below the l0 threshold 0.2)
    return th, y, c, np.array([1.0, 0.05])


# PySINDy 2.1.0 ConstrainedSR3(reg_weight_lam=0.02, constraint_order="feature",
# equality_constraints=True, max_iter=100) on sparse_problem(): coef_.T (the sparse iterate)
REF_CSR3 = [[0.9993301640070026, 0.0, 0.29967653621851015],
            [-0.0, -2.0006497315814404, -0.0],
            [0.0, -0.0, 0.998930103641789],
            [0.0, 0.5017335620686346, 0.0]]


@cap("OPT-17")
def test_matches_pysindy_sparse_iterate_and_fixes_its_violation():
    th, y, c, d = sparse_problem()
    raw = sindy.ConstrainedSR3(lam=0.02, constraint_lhs=c, constraint_rhs=d, max_iter=100,
                               project_output=False).fit(th, y)
    np.testing.assert_allclose(raw.coef, REF_CSR3, atol=1e-13)
    assert raw.status.constraint_residual > 0.04            # PySINDy's coef_ violates (OP-B-12a)
    r = sindy.ConstrainedSR3(lam=0.02, constraint_lhs=c, constraint_rhs=d,
                             max_iter=100).fit(th, y)
    assert r.status.constraint_residual < 1e-13 and violation(r.coef, c, d) < 1e-13
    assert "plus the constrained coefficients" in r.status.message
    assert r.support[2, 0] and r.coef[2, 0] == pytest.approx(0.05)
    assert np.all(r.coef[~r.support] == 0)
    other = np.ones((4, 3), dtype=bool)
    other[2, 0] = False                                     # elsewhere a small correction
    np.testing.assert_allclose(r.coef[other], raw.coef[other], atol=2e-3)
    # when the support of w is already feasible, only that support is used
    r2 = sindy.ConstrainedSR3(lam=0.02, constraint_lhs=c[:1], constraint_rhs=d[:1],
                              max_iter=100).fit(th, y)
    assert "projected on the support of w" in r2.status.message
    assert np.array_equal(r2.support, r2.coef != 0) and violation(r2.coef, c[:1], d[:1]) < 1e-13


@cap("OPT-17", "OPT-13")
def test_weighted_regularizer_with_constraints():
    th, y, c, d = sparse_problem()
    w = np.ones((4, 3))
    w[0] = 0.0                                              # term 0 unpenalized
    r = sindy.ConstrainedSR3(lam=0.05, regularizer="weighted_l1", weights=w, constraint_lhs=c,
                             constraint_rhs=d, max_iter=300).fit(th, y)
    assert violation(r.coef, c, d) < 1e-12 and r.support[0].sum() >= 2


@cap("OPT-17", "MOD-01")
def test_in_sindy_model_and_save_load(tmp_path):
    from scipy.integrate import solve_ivp
    t = np.arange(0, 4, 0.002)
    x = solve_ivp(lambda _t, z: [10 * (z[1] - z[0]), z[0] * (28 - z[2]) - z[1],
                                 z[0] * z[1] - 8 / 3 * z[2]], (0, 4), [-8, 8, 27], t_eval=t,
                  rtol=1e-10, atol=1e-10).y.T
    lib = sindy.Polynomial(2)
    p, dd = lib.n_terms(3), 3
    names = lib.names(["x", "y", "z"])
    c = np.zeros((2, p * dd))
    c[0, names.index("x") * dd + 0] = c[0, names.index("y") * dd + 0] = 1.0   # σ couples x, y
    c[1, names.index("x z") * dd + 1] = c[1, names.index("x y") * dd + 2] = 1.0   # energy
    o = sindy.ConstrainedSR3(lam=sindy.SR3.l0_weight(0.5), constraint_lhs=c,
                             constraint_rhs=np.zeros(2), max_iter=200)
    m = sindy.SINDy(lib, o).fit(x, dt=0.002)
    xi = m.coefficients()
    assert violation(xi, c, np.zeros(2)) < 1e-10
    assert xi[names.index("x"), 0] == pytest.approx(-10, rel=1e-2)
    path = sindy.save(m, tmp_path / "m.json")
    m2 = sindy.load(path)
    np.testing.assert_array_equal(m2.coefficients(), xi)
    assert m2.status.solver.constraint_residual == m.status.solver.constraint_residual
    assert isinstance(m2.optimizer, sindy.ConstrainedSR3)
    np.testing.assert_array_equal(m2.optimizer.constraint_lhs, c)


@cap("OPT-18", "INT-10", "C7")
def test_inequality_constraints_name_the_adapter():
    with pytest.raises(NotImplementedError, match="OPT-18.*pysindy_ref.py"):
        sindy.ConstrainedSR3(constraint_lhs=np.ones((1, 4)), constraint_rhs=np.ones(1),
                             inequality_constraints=True)


@cap("OPT-17")
def test_argument_checks():
    c, d = np.ones((1, 4)), np.ones(1)
    with pytest.raises(ValueError, match="use SR3"):
        sindy.ConstrainedSR3()
    with pytest.raises(ValueError, match="unbias"):
        sindy.ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, unbias=True)
    with pytest.raises(ValueError, match="constraint_order"):
        sindy.ConstrainedSR3(constraint_lhs=c, constraint_rhs=d, constraint_order="row")
    with pytest.raises(ValueError, match=r"\(m, P·D\)"):
        sindy.ConstrainedSR3(constraint_lhs=c, constraint_rhs=np.ones(2))
    with pytest.raises(ValueError, match="P·D = 2·3 = 6"):
        sindy.ConstrainedSR3(constraint_lhs=c, constraint_rhs=d).fit(np.eye(4)[:, :2],
                                                                     np.ones((4, 3)))
    a = np.ones((1, 4))
    o = sindy.ConstrainedSR3(constraint_lhs=a, constraint_rhs=d)
    a[0, 0] = 5.0                                                  # configs hold a copy
    assert o.constraint_lhs[0, 0] == 1.0
    assert opt.from_params(o.params()).params() == o.params()


@cap("OPT-17", "C5")
def test_wide_curvature_range_is_not_reported_singular():
    """Regression (m5c-variants-v1, lorenz seed 37, csr3_projected, 0 % noise): with
    orthonormal constraint rows the Schur complement has eigenvalues in
    [1/(s_max² + 1/nu), nu]; a cond(S) above 1e8 is legitimate when the design has curvature
    from ~1 to ~1e9 (Lorenz quadratic terms) and must not raise (the v1 guard used 1e-8)."""
    rng = np.random.default_rng(3)
    th = rng.standard_normal((5000, 4)) * np.array([0.01, 1.0, 1.0, 1000.0])
    y = th @ rng.standard_normal((4, 2))
    c = np.zeros((2, 8))
    c[0, 0] = 1.0                                  # Ξ[0, 0]: the flattest column (s² ~ 0.5)
    c[1, 6] = 1.0                                  # Ξ[3, 0]: the steepest column (s² ~ 5e9)
    d = np.array([0.3, -0.2])
    r = sindy.ConstrainedSR3(lam=0.0, nu=1.0, tol=1e-14, max_iter=5000, constraint_lhs=c,
                             constraint_rhs=d).fit(th, y)
    assert "KKT cond" in r.status.message and float(
        r.status.message.split("KKT cond ")[1].split(")")[0]) > 1e8
    np.testing.assert_allclose(r.coef, constrained_lstsq(th, y, c, d), rtol=1e-7, atol=1e-9)
    assert r.status.constraint_residual < 1e-12


@cap("OPT-17", "PR-24")
@pytest.mark.filterwarnings("ignore:.*redundant")
def test_mutation_dropped_constraint_is_detected(monkeypatch):
    """Negative control: a solver that silently drops the last constraint row must fail the
    violation checker used above."""
    th, y, c, d = problem()
    real = opt._row_basis

    def drop_last(cc, dd, what="constraints"):
        return real(cc[:-1], dd[:-1], what)
    monkeypatch.setattr(opt, "_row_basis", drop_last)
    r = exact(c, d).fit(th, y)
    assert violation(r.coef, c, d) > 1e-3
    assert r.status.constraint_residual > 1e-3                 # the status reports it too
