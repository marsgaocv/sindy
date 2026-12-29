"""M5c: selective STLSQ thresholding, `sparse_ind` (OPT-10). The upstream sparse-subset tests,
group mode, the unchanged D-0016 solve path, checks."""
import numpy as np
import pytest

import sindy
from sindy import optimizers as opt

cap = pytest.mark.cap


@cap("OPT-10")
def test_upstream_sparse_subset_values():
    """PySINDy 2.1.0 test_sparse_subset_{multitarget,off_diagonal,unbias}, with the full-size
    coefficient matrix (PySINDy splits it into coef_ (sparse_ind columns) and
    optvar_non_sparse_; the 2.1.0 values below were produced in the sindy-ref env)."""
    b = np.array([[1, 1, 0.5, 1], [1, 1, 1, 0.5]]).T
    r = sindy.STLSQ(unbias=False, threshold=0.5, alpha=0.1, sparse_ind=[2, 3]).fit(np.eye(4), b)
    np.testing.assert_array_equal(r.coef[:2], np.ones((2, 2)))       # unpenalized: exactly 1
    np.testing.assert_allclose(r.coef[2:], [[0.0, 1 / 1.1], [1 / 1.1, 0.0]], rtol=1e-15)
    a, y = np.array([[1.0, 1], [0, 1]]), np.array([1.0, 1])
    r = sindy.STLSQ(unbias=False, threshold=0.1, alpha=0.1, sparse_ind=[1]).fit(a, y)
    np.testing.assert_allclose(r.coef[:, 0], [0.09090909090909094, 0.9090909090909091],
                               rtol=1e-14)
    r = sindy.STLSQ(unbias=True, threshold=0.1, alpha=0.1, sparse_ind=[1]).fit(a, y)
    np.testing.assert_allclose(r.coef[:, 0], [0.0, 1.0], atol=2e-16)


def data(seed=0, n=300):
    rng = np.random.default_rng(seed)
    th = rng.standard_normal((n, 5))
    xi = np.array([[1.0, 0.0], [0.02, -1.0], [0.0, 0.5], [0.03, 0.0], [0.0, 0.0]])
    return th, th @ xi + 1e-3 * rng.standard_normal((n, 2))


@cap("OPT-10")
def test_kept_columns_are_never_thresholded():
    th, y = data()
    r = sindy.STLSQ(threshold=0.1, sparse_ind=[0, 2, 4]).fit(th, y)
    assert r.support[[1, 3]].all()                      # 0.02 and 0.03 kept (unpenalized)
    assert not r.support[4].any() and not r.support[2, 0]
    plain = sindy.STLSQ(threshold=0.1).fit(th, y)
    assert not plain.support[1, 0] and not plain.support[3, 0]
    assert r.coef.shape == (5, 2)
    near = {(i, j) for i, j, _ in sindy.STLSQ(threshold=0.03, sparse_ind=[0, 2, 4]).fit(
        th, y).status.near_threshold}
    assert not near & {(1, 0), (3, 0)}                  # kept columns are not near-threshold


@cap("OPT-10", "C5")
def test_alpha_zero_and_all_columns_reduce_to_plain_stlsq():
    th, y = data(1)
    for kw in (dict(alpha=0.0), dict(alpha=0.0, normalize_columns=True)):
        a = sindy.STLSQ(threshold=0.1, **kw).fit(th, y)
        b = sindy.STLSQ(threshold=0.1, sparse_ind=range(5), **kw).fit(th, y)
        np.testing.assert_array_equal(a.coef, b.coef)       # identical arithmetic
        assert a.status == b.status
    a = sindy.STLSQ(threshold=0.1, alpha=0.05, unbias=False).fit(th, y)
    b = sindy.STLSQ(threshold=0.1, alpha=0.05, unbias=False, sparse_ind=range(5)).fit(th, y)
    np.testing.assert_allclose(b.coef, a.coef, rtol=1e-12, atol=1e-14)   # augmented ridge
    assert a.status.rank == b.status.rank and a.status.solve_method == b.status.solve_method
    np.testing.assert_allclose(b.status.cond, a.status.cond, rtol=1e-12)  # of Θ_S, not augmented


@cap("OPT-10", "PR-02")
def test_group_mode_keeps_unpenalized_columns_for_all_problems():
    pairs = [data(s) for s in range(3)]
    o = sindy.STLSQ(threshold=0.1, sparse_ind=[0, 2, 4])
    res, info = o.fit_group([p[0] for p in pairs], [p[1] for p in pairs])
    assert info["support"][[1, 3]].all() and not info["support"][4].any()
    assert all(np.array_equal(r.support, info["support"]) for r in res)
    xs = [np.cumsum(np.random.default_rng(s).standard_normal((80, 2)), 0) * 0.1 for s in range(3)]
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=10.0, sparse_ind=[3, 4, 5]))
    m.fit(xs, dt=0.1, mode="shared_support")
    assert m.support()[:, :3].all() and not m.support()[:, 3:].any()


@cap("OPT-10", "C7")
def test_sparse_ind_checks_and_round_trip(tmp_path):
    for bad in ([], [1, 1], [-1], [0.5], [True]):
        with pytest.raises(ValueError, match="OPT-10"):
            sindy.STLSQ(sparse_ind=bad)
    with pytest.raises(ValueError, match="out of range for 5"):
        sindy.STLSQ(sparse_ind=[5]).fit(*data())
    o = sindy.STLSQ(sparse_ind=np.array([3, 1]))
    assert o.sparse_ind == (3, 1)
    assert opt.from_params(o.params()) == o
    assert "sparse_ind" not in sindy.STLSQ().params()        # earlier documents unchanged
    x = np.cumsum(np.random.default_rng(0).standard_normal((60, 2)), 0) * 0.1
    m = sindy.SINDy(optimizer=o).fit(x, dt=0.1)
    m2 = sindy.load(sindy.save(m, tmp_path / "m.json"))
    np.testing.assert_array_equal(m2.coefficients(), m.coefficients())
    assert m2.optimizer == o
