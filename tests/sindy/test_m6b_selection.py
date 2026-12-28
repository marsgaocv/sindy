"""M6b gate: validation-based selection (MASTER_PLAN §7.2, plan docs/plans/M6.md section B).

Leakage (the gate): (i) samples after the training block never change a candidate's training
fit; (ii) the sealed future/test data never change the selection or the selected model;
(iii) validation data can change only the selection; (iv) purge-gap samples change nothing;
(v) differentiation/smoothing never read across a split boundary (instrumented); (vi) ground
truth is never an input. Plus splits, purge, pools, rules, report, budget, fallback, objectives.
"""
import inspect
import json

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy
from sindy import select as sel

cap = pytest.mark.cap

DT = 0.01


def vdp(t, x, mu=1.5):
    return [x[1], mu * (1 - x[0] ** 2) * x[1] - x[0]]


def weak(t, x):
    """Small coefficients (0.05, 0.08): below the default threshold 0.1."""
    return [-0.05 * x[0] + 2 * x[1], -2 * x[0] - 0.05 * x[1] + 0.08 * x[0] ** 3]


def traj(f=vdp, x0=(2.0, 0.0), n=1000, dt=DT):
    t = dt * np.arange(n)
    return solve_ivp(f, (0, t[-1]), list(x0), t_eval=t, rtol=1e-12, atol=1e-12).y.T


def noisy(x, level, seed=0):
    return x + level * np.std(x) * np.random.default_rng(seed).standard_normal(x.shape)


VDP = traj()
SMALL = dict(n_thresholds=5, degrees=(2, 3), n_bootstrap=3, horizons=(10, 25))


def tune(x, **kw):
    opts = {**SMALL, **kw}
    return sindy.fit(x, dt=opts.pop("dt", DT), tune=True, objective=opts.pop("objective",
                                                                             "discovery"), **opts)


def bump(x, rows, eps=1e-3):
    y = np.array(x, copy=True)
    y[rows] += eps * (1 + np.arange(y.shape[1]))
    return y


def segs(rep, key):
    return rep.split["folds"][-1][key]


def same_report(a, b):
    da, db = a.as_dict(), b.as_dict()
    for d in (da, db):
        d.pop("wall_time")
    assert json.dumps(da, sort_keys=True) == json.dumps(db, sort_keys=True)


def same_training(a, b):
    assert a.pool == b.pool
    assert len(a.coefficients) == len(b.coefficients)
    for ca, cb in zip(a.coefficients, b.coefficients):
        for fa, fb in zip(ca, cb):
            np.testing.assert_array_equal(fa, fb)


# ------------------------------------------------------------------ default path untouched
@cap("PR-20", "PR-15")
def test_tune_false_is_the_plain_fit():
    a = sindy.fit(VDP, dt=DT)
    b = sindy.SINDy().fit(VDP, dt=DT)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)
    assert a.selection is None and "selection:" not in a.summary()
    for kw in ({"objective": "discovery"}, {"validation": VDP}, {"budget": 5},
               {"horizons": (5,)}, {"refit": False}):
        with pytest.raises(ValueError, match="tune=True"):
            sindy.fit(VDP, dt=DT, **kw)


# ------------------------------------------------------------------ splits and purge
@cap("PR-15", "PR-06")
def test_block_split_ranges_and_sealed_tail():
    sp = sel.split([1000], valid_fraction=0.25, test_fraction=0.1, purge=7)
    (f,) = sp.folds
    (tr,), ((va,),) = f.train, f.valid
    te, = sp.test
    assert (te.start, te.stop) == (900, 1000)
    assert va.stop == 900 - 7 and va.n == 250 and tr == sel.Segment(0, 0, va.start - 7)
    covered = sorted([(s.start, s.stop) for s in (tr, va, te, *f.gap)])
    assert covered[0][0] == 0 and all(a[1] == b[0] for a, b in zip(covered, covered[1:]))
    assert sum(s.n for s in f.gap) == 14
    json.dumps(sp.as_dict())


@cap("PR-15")
def test_trajectory_rolling_explicit_and_blocks():
    sp = sel.split([100] * 6, valid_fraction=0.34, test_fraction=0.17)
    assert sp.kind == "trajectories" and [u[0].traj for u in sp.folds[0].valid] == [3, 4]
    assert [s.traj for s in sp.test] == [5] and [s.traj for s in sp.folds[0].train] == [0, 1, 2]
    sp = sel.split([1000], scheme="rolling", n_folds=3, purge=5)
    assert sp.n_units == 3
    for f in sp.folds:
        assert f.valid[0][0].start - f.train[0].stop == 5
    assert sp.folds[0].train[0].stop < sp.folds[2].train[0].stop
    sp = sel.split([300, 300, 200], n_explicit=1)
    assert sp.kind == "explicit" and sp.folds[0].valid[0][0].traj == 2 and sp.purge == 0
    sp = sel.split([1000], n_valid_blocks=3, purge=4)
    us = [u[0] for u in sp.folds[0].valid]
    assert len(us) == 3 and all(b.start - a.stop == 4 for a, b in zip(us, us[1:]))


@cap("PR-06")
def test_reach_and_purge_cover_every_candidate():
    assert sel.reach(sindy.FiniteDifference()) == 2           # one-sided boundary: d + order - 1
    assert sel.reach(sindy.FiniteDifference(order=4)) == 4
    assert sel.reach(sindy.SmoothedFiniteDifference(window_length=15)) == 14 + 2
    assert sel.reach(sindy.SavitzkyGolay(left=4, right=4, iwindow=True)) == 4
    assert sel.reach(sindy.SavitzkyGolay(left=0.05, right=0.05), h_min=0.01) == 6
    pool = [{"differentiation": sindy.FiniteDifference().params()},
            {"differentiation": sindy.SmoothedFiniteDifference(window_length=11).params()}]
    assert sel.purge_for(pool) == 10 + 2 + 1
    m = tune(VDP)
    assert m.selection.split["purge"] >= max(
        sel.reach(sel._build(c, "differentiation"), DT) for c in m.selection.pool) + 1


# ------------------------------------------------------------------ leakage gate
@cap("PR-15", "PR-06")
def test_leak_i_samples_after_training_never_change_training_fits():
    a = tune(VDP, test_fraction=0.1).selection
    tr_stop = segs(a, "train")[0]["stop"]
    b = tune(bump(VDP, slice(tr_stop, None), 0.05), test_fraction=0.1).selection
    same_training(a, b)
    assert a.split == b.split


@cap("PR-15", "PR-06")
def test_leak_i_validation_trajectories_never_change_training_fits():
    xs = [traj(x0=x0, n=600) for x0 in ((2, 0), (1, 1), (-1, 0.5), (0.5, -2))]
    a = tune(xs).selection
    held = a.split["folds"][0]["valid"][0][0]["traj"]
    ys = list(xs)
    ys[held] = bump(xs[held], slice(None), 0.05)
    b = tune(ys).selection
    same_training(a, b)


@cap("PR-15", "PR-06")
def test_leak_ii_sealed_future_never_changes_selection_or_model():
    a = tune(VDP, test_fraction=0.2)
    te = a.selection.split["test"][0]
    fut = bump(VDP, slice(te["start"] - 3, None), 1.0)    # the test tail and the gap before it
    b = tune(fut, test_fraction=0.2)
    same_report(a.selection, b.selection)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)
    # several trajectories: the sealed test trajectory
    xs = [traj(x0=x0, n=500) for x0 in ((2, 0), (1, 1), (-1, 0.5), (0.5, -2), (1.5, 1.5))]
    c = tune(xs, test_fraction=0.2, objective="forecasting")
    ys = xs[:4] + [bump(xs[4], slice(None), 1.0)]
    d = tune(ys, test_fraction=0.2, objective="forecasting")
    assert c.selection.split["test"][0]["traj"] == 4
    same_report(c.selection, d.selection)
    np.testing.assert_array_equal(c.coefficients, d.coefficients)


@cap("PR-15", "PR-06")
def test_leak_iii_validation_changes_only_the_selection():
    x = noisy(VDP, 0.01)
    a = tune(x, objective="forecasting").selection
    (va,), = segs(a, "valid")
    b = tune(bump(x, slice(va["start"], va["stop"]), 0.2), objective="forecasting").selection
    same_training(a, b)                                     # pool and every training fit
    assert a.table != b.table                               # the scores did see the change


@cap("PR-15", "PR-06")
def test_leak_iv_purge_gap_changes_nothing():
    a = tune(VDP, test_fraction=0.1)
    gap = segs(a.selection, "gap")
    assert sum(g["stop"] - g["start"] for g in gap) >= 2 * a.selection.split["purge"]
    x = VDP
    for g in gap:
        x = bump(x, slice(g["start"], g["stop"]), 1.0)
    b = tune(x, test_fraction=0.1)
    same_report(a.selection, b.selection)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)


class Spy:
    """Differentiation wrapper recording every array it is applied to."""
    def __init__(self, inner, log):
        self.inner, self.log = inner, log
        self.reach = sel.reach(inner, DT)

    def apply(self, x, dt):
        self.log.append(np.array(x, copy=True))
        return self.inner.apply(x, dt)

    def params(self):
        return {"type": "spy", "inner": self.inner.params()}


@cap("PR-06")
def test_leak_v_filters_never_read_across_split_boundaries():
    log = []
    smooth = Spy(sindy.SmoothedFiniteDifference(window_length=11), log)
    fd = Spy(sindy.FiniteDifference(), log)
    ref = Spy(sel.DEFAULT_REFERENCE, log)
    pool = [{"differentiation": d, "library": sindy.Polynomial(3).params(),
             "optimizer": sindy.STLSQ(threshold=th).params(), "sparsity": th}
            for d in (smooth, fd) for th in (0.05, 0.3)]
    m = sindy.fit(VDP, dt=DT, tune=True, objective="discovery", pool=pool, reference=ref,
                  test_fraction=0.1, n_bootstrap=2, horizons=(10,))
    f = m.selection.split["folds"][0]
    allowed = [(s["start"], s["stop"]) for s in f["train"] + [u[0] for u in f["valid"]]]
    assert log
    for arr in log:
        hits = [(a, b) for a, b in allowed if b - a == arr.shape[0]
                and np.array_equal(VDP[a:b], arr)]
        assert hits, f"a filter read an array of {arr.shape[0]} samples spanning a boundary"
    # boundary perturbation: the last training sample never changes a validation reference
    log2 = []
    tr_stop = f["train"][0]["stop"]
    pool2 = [dict(c, differentiation=Spy(c["differentiation"].inner, log2)) for c in pool]
    sindy.fit(bump(VDP, [tr_stop - 1], 1.0), dt=DT, tune=True, objective="discovery",
              pool=pool2, reference=Spy(sel.DEFAULT_REFERENCE, log2), test_fraction=0.1,
              n_bootstrap=2, horizons=(10,))
    va = f["valid"][0][0]
    refs1 = [a for a in log if a.shape[0] == va["stop"] - va["start"]]
    refs2 = [a for a in log2 if a.shape[0] == va["stop"] - va["start"]]
    assert refs1 and all(np.array_equal(r1, r2) for r1, r2 in zip(refs1, refs2))


@cap("PR-15")
def test_leak_vi_ground_truth_is_never_an_input():
    names = set(inspect.signature(sindy.fit).parameters) | \
        set(inspect.signature(sel.tune).parameters) | \
        set(inspect.signature(sel.select).parameters) | \
        set(inspect.signature(sel.evaluate).parameters)
    for bad in ("truth", "true", "oracle", "ground", "true_coef", "support_true"):
        assert not any(bad in n for n in names), names
    assert not any("oracle" in n.lower() for n in dir(sel))


# ------------------------------------------------------------------ functional
@cap("PR-15", "ENS-04")
def test_discovery_recovers_small_terms_the_default_misses():
    x = traj(weak, (1.0, 0.5))
    true = np.zeros((10, 2), dtype=bool)
    true[[1, 2], 0] = True                                  # x0, x1
    true[[1, 2, 6], 1] = True                               # x0, x1, x0^3
    default = sindy.fit(x, dt=DT, library=sindy.Polynomial(3))
    assert not np.array_equal(default.support, true)
    m = tune(x, degrees=(3,))
    assert np.array_equal(m.support, true)
    np.testing.assert_allclose(m.coefficients[[1, 2, 6], 1], [-2, -0.05, 0.08], atol=2e-3)


@cap("PR-15")
def test_discovery_under_noise_is_sparse_and_keeps_the_vdp_terms():
    m = tune(noisy(VDP, 0.01))
    assert m.selection.chosen != 0
    sup = m.support
    names = m.term_names
    assert sup[names.index("x1"), 0] and sup[names.index("x0"), 1]
    assert sup[names.index("x1"), 1] and sup[names.index("x0^2 x1"), 1]
    assert m.complexity <= 6


@cap("PR-15")
def test_forecasting_selection_beats_the_default_on_validation():
    x = noisy(traj(weak, (1.0, 0.5)), 0.01)
    m = tune(x, objective="forecasting", horizons=(50, 200))
    t = m.selection.table
    assert m.selection.criterion == "rollout"
    assert t[m.selection.chosen]["rollout"] < 0.6 * t[0]["rollout"]      # default drops damping
    assert t[0].get("base") is None and m.selection.pool[0]["base"] is True


@cap("PR-15")
def test_determinism_serialization_and_summary():
    a = tune(noisy(VDP, 0.01), objective="forecasting")
    b = tune(noisy(VDP, 0.01), objective="forecasting")
    same_report(a.selection, b.selection)
    np.testing.assert_array_equal(a.coefficients, b.coefficients)
    d = json.loads(json.dumps(a.selection.as_dict()))
    assert d["chosen"] == a.selection.chosen and len(d["table"]) == len(d["pool"])
    assert d["n_fits"] > len(d["pool"]) and d["wall_time"] > 0
    for k in ("derivative", "one_step", "rollout", "stability", "aic", "bic", "pareto"):
        assert k in d["table"][0]
    s = a.summary()
    assert "selection: objective=forecasting" in s and "chosen #" in s and "fits" in s
    a.fit(VDP, dt=DT)
    assert a.selection is None                              # a new fit drops the stale report


@cap("PR-15")
def test_budget_is_respected_and_recorded():
    m = tune(VDP, budget=7)
    assert len(m.selection.pool) <= 7 and m.selection.pool[0]["base"]
    assert any("truncated" in w for w in m.selection.warnings)
    m = tune(VDP, budget=9, scheme="rolling", n_folds=3)
    assert len(m.selection.pool) <= 3
    with pytest.raises(ValueError, match="budget"):
        tune(VDP, budget=0)


@cap("PR-15")
def test_short_series_falls_back_to_frozen_defaults():
    m = tune(VDP[:40])
    r = m.selection
    assert r.fallback and r.rule == "fallback" and r.chosen == 0
    assert any("frozen-default fallback" in w for w in r.warnings)
    np.testing.assert_array_equal(m.coefficients, sindy.fit(VDP[:40], dt=DT).coefficients)
    assert "warning: frozen-default fallback" in m.summary()


@cap("PR-15")
def test_explicit_validation_controls_and_refit_flag():
    t = DT * np.arange(1500)
    u = np.sin(2 * t)[:, None]
    x = solve_ivp(lambda s, z: [z[1], -z[0] - 0.2 * z[1] + np.sin(2 * s)], (0, t[-1]), [1, 0],
                  t_eval=t, rtol=1e-11, atol=1e-11).y.T
    m = tune(x[:1000], u=u[:1000], validation={"x": x[1000:], "u": u[1000:]},
             objective="forecasting", degrees=(1, 2))
    r = m.selection
    assert r.split["kind"] == "explicit" and r.refit["data"].startswith("train + validation")
    assert m.n_controls == 1
    names = m.term_names
    assert m.support[names.index("u0"), 1] and m.complexity == 4
    n = tune(x[:1000], u=u[:1000], validation={"x": x[1000:], "u": u[1000:]},
             objective="forecasting", degrees=(1, 2), refit=False)
    assert n.selection.refit["data"].startswith("training block only")
    with pytest.raises(ValueError, match="controls"):
        tune(x[:1000], u=u[:1000], validation=x[1000:])


@cap("PR-15")
def test_unsupported_inputs_are_refused():
    g = sindy.Grid(np.linspace(0, 1, 16))
    with pytest.raises(NotImplementedError, match="PDE"):
        sindy.fit(np.zeros((20, 16, 1)), dt=0.1, grid=g, tune=True, objective="discovery")
    with pytest.raises(ValueError, match="objective"):
        tune(VDP, objective="accuracy")
    with pytest.raises(NotImplementedError, match="mode"):
        tune(VDP, mode="independent")


# ------------------------------------------------------------------ selection rules
def _table(losses, terms, sparsity, units=None):
    return [{"index": i, "derivative": l, "derivative_units": (units[i] if units else [l]),
             "n_terms": k, "sparsity": s}
            for i, (l, k, s) in enumerate(zip(losses, terms, sparsity))]


@cap("PR-15")
def test_tolerance_rule_and_tie_break():
    t = _table([1.00, 1.04, 1.06, 1.04, 1.04], [5, 3, 1, 3, 3], [0.1, 0.2, 0.9, 0.3, 0.3])
    i, info = sel.select(t, "derivative")
    assert info["rule"] == "tolerance" and info["best_index"] == 0
    assert i == 3                    # fewest terms within 5 %, then larger threshold, then order
    assert sel.select(t, "derivative", rule="min")[0] == 0
    t[0]["failed"] = "boom"
    assert sel.select(t, "derivative")[1]["best_index"] == 1


@cap("PR-15")
def test_one_standard_error_rule():
    units = [[1.0, 1.2, 0.8], [1.0, 1.23, 1.1], [1.5, 1.6, 1.4]]
    t = _table([1.0, 1.11, 1.5], [6, 3, 1], [0.1, 0.2, 0.5], units)      # SE(best) = 0.115
    i, info = sel.select(t, "derivative")
    se = np.std(units[0], ddof=1) / np.sqrt(3)
    assert info["rule"] == "1se" and np.isclose(info["se"], se) and i == 1
    with pytest.raises(ValueError, match="independent"):
        sel.select(_table([1.0], [1], [0.1]), "derivative", rule="1se")


@cap("PR-15", "ENS-04")
def test_criteria_compare_on_one_pool():
    m = tune(noisy(VDP, 0.02), n_valid_blocks=3)
    r = m.selection
    assert r.split["n_units"] == 3 and r.rule == "1se"
    picks = {c: sel.select(r, c)[0] for c in sel.CRITERIA}
    assert picks["derivative"] == r.chosen
    assert all(p is None or 0 <= p < len(r.pool) for p in picks.values())
    row = r.table[r.chosen]
    assert len(row["derivative_units"]) == 3 and len(row["rollout_by_horizon"]) == 2
    assert any(x["pareto"] for x in r.table)
    for x in r.table:                         # AIC/BIC: a number exactly when applicable
        assert (x["aic"] == x["aic"]) == bool(x["ic_applicable"])


# ------------------------------------------------------------------ context hook (PR-10)
def ctx(kind, c, u=None, **kw):
    args = dict(kind=kind, dt=None if kind == "discrete" else DT, u=u,
                lags=4 if kind == "history" else None, library=None, optimizer=None,
                differentiation=None, fit_kw={})
    args.update(kw)
    return sel.tune_context(c, **args)


@cap("PR-10", "PR-15")
@pytest.mark.parametrize("kind", ["state", "history", "discrete"])
def test_context_hook_selects_inside_the_context_and_refits_on_all_of_it(kind):
    c = noisy(VDP[:600], 0.01)
    m, rep, msg = ctx(kind, c)
    assert msg == "" and not rep.fallback and rep.objective == "forecasting"
    (va,), = rep.split["folds"][0]["valid"]
    assert va["stop"] == 600 and rep.refit["data"].startswith(("whole context", "all non-test"))
    t = rep.table
    assert t[rep.chosen]["rollout"] <= (1 + sel.TOLERANCE) * t[0]["rollout"] + 1e-12
    json.dumps(rep.as_dict())
    # the returned model is the chosen configuration refitted on the whole context
    cfg = rep.pool[rep.chosen]
    if kind == "state":
        ref = sindy.SINDy(sel._build(cfg, "library"), sel._build(cfg, "optimizer"),
                          sel._build(cfg, "differentiation")).fit(c, dt=DT)
    elif kind == "history":
        ref = sindy.HistoryModel(cfg["lags"], sel._build(cfg, "library"),
                                 sel._build(cfg, "optimizer")).fit(c, dt=DT)
    else:
        ref = sindy.DiscreteSINDy(sel._build(cfg, "library"), sel._build(cfg, "optimizer")).fit(c)
    np.testing.assert_array_equal(m.coefficients, ref.coefficients)


@cap("PR-10", "PR-15")
@pytest.mark.parametrize("kind", ["state", "history", "discrete"])
def test_context_hook_short_context_falls_back_to_frozen_defaults(kind):
    c = VDP[:30]
    m, rep, msg = ctx(kind, c)
    assert msg.startswith("frozen-default fallback") and rep.fallback
    if kind == "state":
        ref = sindy.SINDy().fit(c, dt=DT)
    elif kind == "history":
        ref = sindy.HistoryModel(4).fit(c, dt=DT)
    else:
        ref = sindy.DiscreteSINDy().fit(c)
    np.testing.assert_array_equal(m.coefficients, ref.coefficients)


@cap("PR-10", "PR-15")
def test_context_hook_user_components_fix_their_axes_and_controls():
    lib, opt = sindy.Polynomial(3), sindy.STLSQ(threshold=0.2)
    _, rep, _ = ctx("state", VDP[:600], library=lib, optimizer=opt,
                    differentiation=sindy.FiniteDifference())
    assert len(rep.pool) == 1 and rep.chosen == 0
    _, rep, _ = ctx("history", VDP[:600], library=lib)
    assert all(p["library"] == lib.params() for p in rep.pool) and len(rep.pool) > 1


@cap("PR-10", "PR-13", "PR-15")
@pytest.mark.slow
def test_context_hook_with_controls_end_to_end():
    t = DT * np.arange(800)
    u = np.sin(2 * t)[:, None]
    x = solve_ivp(lambda s, z: [z[1], -z[0] - 0.2 * z[1] + np.sin(2 * s)], (0, t[-1]), [1, 0],
                  t_eval=t, rtol=1e-11, atol=1e-11).y.T
    for kind in ("state", "history"):
        m, rep, msg = ctx(kind, x, u=u)
        assert msg == "" and m.n_controls == 1
    p = sindy.forecast(x, horizon=16, dt=DT, u=u, u_future=np.sin(2 * (t[-1] + DT * np.arange(
        1, 17)))[:, None], tune=True, kind="history")
    assert p.tuned and not p.fallback and p.selection.chosen is not None and p.status.ok


@cap("PR-15")
def test_refit_support_change_is_reported():
    """M6c smoke finding: a coefficient near the threshold can be active in the training fit
    and inactive after the refit on train + validation. The report must say so."""
    def lin(a):
        return lambda t, x: [a * x[0] + 2 * x[1], -2 * x[0] + a * x[1]]
    tr = traj(lin(-0.104), x0=(2.0, 0.0), n=800)
    va = traj(lin(-0.090), x0=(1.0, 1.0), n=800)
    m = sindy.fit(tr, dt=DT, objective="discovery", tune=True, validation=va,
                  thresholds=[0.1], degrees=[1], differentiations=[sindy.FiniteDifference()])
    r = m.selection
    before = np.asarray(r.coefficients[r.chosen][-1]) != 0
    after = np.asarray(m.coefficients) != 0
    assert r.refit["support_changed"] == bool(np.any(before != after))
    assert r.refit["support_changed"] is True, (before, after)
    assert any("changed the selected support" in w for w in r.warnings)
    m2 = sindy.fit(tr, dt=DT, objective="discovery", tune=True, validation=tr.copy(),
                   thresholds=[0.1], degrees=[1], differentiations=[sindy.FiniteDifference()])
    assert m2.selection.refit["support_changed"] in (False, None)
