"""M5c: ensembles (ENS-01 bagging, ENS-02 library ensemble, ENS-03 aggregators, PR-29 inclusion
probabilities, PR-21 explicit RNG). Resampling stays within trajectories (checked with a
recording optimizer, plus a mutation control); all three trajectory modes."""
from dataclasses import dataclass, field

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy
from sindy import ensemble as ens
from sindy import optimizers as opt

cap = pytest.mark.cap


def lorenz(x0, n=800, dt=0.005, noise=0.0, seed=0):
    t = np.arange(n) * dt
    x = solve_ivp(lambda _t, z: [10 * (z[1] - z[0]), z[0] * (28 - z[2]) - z[1],
                                 z[0] * z[1] - 8 / 3 * z[2]], (0, t[-1]), x0, t_eval=t,
                  rtol=1e-10, atol=1e-10).y.T
    return x + noise * np.random.default_rng(seed).standard_normal(x.shape)


@dataclass(frozen=True)
class Recorder:
    """Base optimizer that records the rows it is given (column 0 = trajectory id, column 1 =
    row index within the trajectory) and returns least squares."""
    log: list = field(default_factory=list, compare=False)

    def fit(self, theta, y, sample_weight=None):
        self.log.append(np.asarray(theta)[:, :2].copy())
        return opt.STLSQ(threshold=0.0, alpha=0.0).fit(theta, y)

    def params(self):
        return {"type": "recorder"}


def blocks(sizes, seed=0):
    rng = np.random.default_rng(seed)
    ths = [np.c_[np.full(n, b), np.arange(n), rng.standard_normal((n, 2))]
           for b, n in enumerate(sizes)]
    return ths, [th[:, 2:] @ np.array([[1.0], [-2.0]]) for th in ths]


def boundary_errors(log, sizes, counts):
    """Each bag must hold exactly counts[b] rows of trajectory b, all valid row indices of b."""
    errs = []
    for bag in log:
        for b, (n, k) in enumerate(zip(sizes, counts)):
            rows = bag[bag[:, 0] == b, 1]
            if rows.size != k or rows.size and (rows.max() >= n or rows.min() < 0):
                errs.append((b, rows.size, k))
    return errs


@cap("ENS-01", "PR-06")
def test_bags_are_drawn_within_trajectories():
    sizes = (50, 200, 30)
    ths, ys = blocks(sizes)
    rec = Recorder()
    e = sindy.Ensemble(rec, n_models=15, seed=3)
    r = e.fit_blocks(ths, ys)
    assert len(rec.log) == 15 and boundary_errors(rec.log, sizes, sizes) == []
    rec.log.clear()
    sindy.Ensemble(rec, n_models=5, n_subset=56, with_replacement=False, seed=3).fit_blocks(ths, ys)
    assert boundary_errors(rec.log, sizes, (10, 40, 6)) == []        # proportional
    assert all(np.unique(bag, axis=0).shape[0] == bag.shape[0] for bag in rec.log)
    rec.log.clear()
    sindy.Ensemble(rec, n_models=3, with_replacement=False, seed=3).fit_blocks(ths, ys)
    assert boundary_errors(rec.log, sizes, (30, 120, 18)) == []      # default int(0.6 N)
    assert r.coef_list.shape == (15, 4, 1)


@cap("ENS-01", "PR-24")
def test_mutation_pooled_resampling_is_detected(monkeypatch):
    """Negative control: drawing the bag from the pooled rows (crossing trajectory boundaries,
    as PySINDy does) must fail the boundary checker."""
    sizes = (50, 200, 30)
    ths, ys = blocks(sizes)

    def pooled(self, blks, rng, p):
        n = sum(b[0].shape[0] for b in blks)
        offs = np.cumsum([0] + [b[0].shape[0] for b in blks])
        for _ in range(self.n_models):
            idx = rng.choice(n, n, replace=True)
            yield [idx[(idx >= offs[i]) & (idx < offs[i + 1])] - offs[i]
                   for i in range(len(blks))], np.arange(p)
    monkeypatch.setattr(ens.Ensemble, "_draws", pooled)
    rec = Recorder()
    sindy.Ensemble(rec, n_models=10, seed=3).fit_blocks(ths, ys)
    assert boundary_errors(rec.log, sizes, sizes)


@cap("ENS-01", "PR-21", "C6")
def test_seeded_reproducible_and_no_global_rng():
    x = lorenz([-8, 8, 27], noise=0.05)
    before = np.random.get_state()[1].copy()
    a = sindy.SINDy(optimizer=sindy.Ensemble(sindy.STLSQ(), n_models=10, seed=7)).fit(x, dt=0.005)
    b = sindy.SINDy(optimizer=sindy.Ensemble(sindy.STLSQ(), n_models=10, seed=7)).fit(x, dt=0.005)
    c = sindy.SINDy(optimizer=sindy.Ensemble(sindy.STLSQ(), n_models=10, seed=8)).fit(x, dt=0.005)
    np.testing.assert_array_equal(np.random.get_state()[1], before)
    np.testing.assert_array_equal(a.ensemble["coef_list"], b.ensemble["coef_list"])
    assert not np.array_equal(a.ensemble["coef_list"], c.ensemble["coef_list"])
    d = sindy.SINDy(optimizer=sindy.Ensemble(sindy.STLSQ(), n_models=2)).fit(x, dt=0.005)
    seed = int(d.status.solver.message.split("seed=")[1].split(";")[0])
    e = sindy.SINDy(optimizer=sindy.Ensemble(sindy.STLSQ(), n_models=2, seed=seed))
    np.testing.assert_array_equal(e.fit(x, dt=0.005).coefficients(), d.coefficients())


@cap("ENS-01", "ENS-03", "PR-29")
def test_aggregates_inclusion_and_coef_list():
    x = lorenz([-8, 8, 27], noise=0.2)
    e = sindy.Ensemble(sindy.STLSQ(threshold=0.2), n_models=25, seed=1)
    m = sindy.SINDy(optimizer=e).fit(x, dt=0.005)
    cl, incl = m.ensemble["coef_list"], m.ensemble["inclusion"]
    assert cl.shape == (25, 10, 3) and incl.shape == (10, 3)
    np.testing.assert_array_equal(m.coefficients(), np.median(cl, axis=0))
    np.testing.assert_array_equal(incl, np.mean(cl != 0, axis=0))
    np.testing.assert_array_equal(m.support(), m.coefficients() != 0)
    for agg, f in (("mean", lambda c: c.mean(axis=0)),
                   (lambda c: np.percentile(c, 75, axis=0), lambda c: np.percentile(c, 75, 0))):
        m2 = sindy.SINDy(optimizer=e.replace(aggregator=agg)).fit(x, dt=0.005)
        np.testing.assert_array_equal(m2.ensemble["coef_list"], cl)        # same draws
        np.testing.assert_allclose(m2.coefficients(), f(cl), rtol=1e-15)
    with pytest.raises(ValueError, match=r"returned shape \(3,\)"):
        sindy.SINDy(optimizer=e.replace(aggregator=lambda c: c[0, 0])).fit(x, dt=0.005)
    truth = {(1, 0), (2, 0), (1, 1), (2, 1), (6, 1), (3, 2), (5, 2)}        # Lorenz terms
    assert all(incl[i, j] > 0.8 for i, j in truth)
    assert sindy.SINDy(optimizer=sindy.STLSQ()).fit(x, dt=0.005).ensemble is None


@cap("ENS-02")
def test_library_ensemble_drops_columns_and_reembeds():
    x = lorenz([-8, 8, 27])
    rec = []

    @dataclass(frozen=True)
    class Cols:
        def fit(self, theta, y, sample_weight=None):
            rec.append(theta.shape[1])
            return opt.STLSQ(threshold=0.5).fit(theta, y)

        def params(self):
            return {"type": "cols"}
    e = sindy.Ensemble(Cols(), bagging=False, library_ensemble=True, n_candidates_to_drop=2,
                       n_models=12, seed=2)
    m = sindy.SINDy(optimizer=e).fit(x, dt=0.005)
    assert rec == [8] * 12
    cl = m.ensemble["coef_list"]
    dropped = np.all(cl == 0, axis=2).sum(axis=1)
    assert np.all(dropped >= 2)
    both = sindy.SINDy(optimizer=e.replace(bagging=True, optimizer=sindy.STLSQ(threshold=0.5)))
    assert both.fit(x, dt=0.005).ensemble["coef_list"].shape == (12, 10, 3)


@cap("ENS-01", "PR-02", "PR-03")
def test_three_trajectory_modes():
    xs = [lorenz(x0, n=500, noise=0.05, seed=i) for i, x0 in
          enumerate(([-8, 8, 27], [1, 1, 20], [5, -5, 30]))]
    e = sindy.Ensemble(sindy.STLSQ(threshold=0.2), n_models=8, seed=4)
    shared = sindy.SINDy(optimizer=e).fit(xs, dt=0.005)
    assert shared.coefficients().shape == (10, 3) and shared.ensemble["coef_list"].shape == (8, 10, 3)
    ind = sindy.SINDy(optimizer=e).fit(xs, dt=0.005, mode="independent")
    assert ind.ensemble["coef_list"].shape == (3, 8, 10, 3)
    for i, xi in enumerate(xs):                   # independent == single-trajectory fits
        one = sindy.SINDy(optimizer=e).fit(xi, dt=0.005)
        np.testing.assert_array_equal(ind.coefficients()[i], one.coefficients())
    grp = sindy.SINDy(optimizer=e).fit(xs, dt=0.005, mode="shared_support")
    sup = grp.support()
    assert sup.shape == (3, 10, 3) and all(np.array_equal(s, sup[0]) for s in sup)
    assert grp.ensemble["coef_list"].shape == (3, 8, 10, 3)
    assert set(grp.status.group) == {"support", "weak_members"}
    with pytest.raises(NotImplementedError, match="PR-02"):
        sindy.SINDy(optimizer=sindy.Ensemble(sindy.SR3(), n_models=2)).fit(
            xs, dt=0.005, mode="shared_support")


@cap("ENS-01", "C7")
def test_checks_and_round_trip(tmp_path):
    with pytest.raises(ValueError, match="bagging=True and/or library_ensemble=True"):
        sindy.Ensemble(sindy.STLSQ(), bagging=False)
    with pytest.raises(ValueError, match="base optimizer"):
        sindy.Ensemble()
    for kw in (dict(n_models=0), dict(n_subset=0), dict(n_candidates_to_drop=0),
               dict(aggregator="mode"), dict(seed=1.5)):
        with pytest.raises(ValueError):
            sindy.Ensemble(sindy.STLSQ(), **kw)
    th, y = blocks((20,))
    with pytest.raises(ValueError, match="exceeds the 20 available rows"):
        sindy.Ensemble(sindy.STLSQ(), n_subset=21, with_replacement=False).fit(th[0], y[0])
    with pytest.raises(ValueError, match="smaller than the number of library columns"):
        sindy.Ensemble(sindy.STLSQ(), library_ensemble=True, n_candidates_to_drop=4).fit(
            th[0], y[0])
    with pytest.raises(ValueError, match="per-column settings"):
        sindy.Ensemble(sindy.STLSQ(sparse_ind=[1]), library_ensemble=True).fit(th[0], y[0])
    e = sindy.Ensemble(sindy.SR3(lam=0.01, max_iter=500), n_models=4, seed=0, aggregator="mean")
    assert opt.from_params(e.params()) == e
    x = lorenz([-8, 8, 27], n=300)
    m = sindy.SINDy(optimizer=e).fit(x, dt=0.005)
    m2 = sindy.load(sindy.save(m, tmp_path / "e.json"))
    np.testing.assert_array_equal(m2.coefficients(), m.coefficients())
    assert m2.ensemble is None and m2.optimizer == e
    with pytest.raises(ValueError, match="custom aggregator"):
        opt.from_params(e.replace(aggregator=np.max).params())
    w = sindy.SINDy(optimizer=e).fit(x, dt=0.005, sample_weight=np.linspace(1, 2, 300))
    assert w.coefficients().shape == (10, 3)
