"""M6.5a selectors (sindy_bench.m65a, adapters/m65a_selection.py): the noise-floor estimator,
the reference stencil, the selection rules on known tables, T1/T3 coefficient identity, and
that no selector reads test data or truth (docs/plans/M6.5.md §M6.5a)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
sys.path.insert(0, str(ROOT / "sindy-bench" / "adapters"))
sys.path.insert(0, str(ROOT))
from sindy_bench import evaluate, m65a, systems  # noqa: E402

from sindy import select as sel  # noqa: E402

cap = pytest.mark.cap


# ------------------------------------------------------------------ noise floor
@cap("PR-15")
@pytest.mark.parametrize("sigma", [0.01, 0.3])
def test_noise_variance_recovers_white_noise(sigma):
    # relative SD of the estimator for white noise: sqrt(2 Σρ²/N) = 1.6 % at N = 20000
    # (Δ⁴e is MA(4) with autocorrelations 1, -0.8, 0.4, -0.114, 0.014): the bound is ~6 SD
    rng = np.random.default_rng(1)
    t = np.arange(20000) * 0.01
    smooth = np.stack([np.sin(2 * t), 3 * np.cos(0.7 * t)], axis=1)
    s2 = m65a.noise_variance(smooth + sigma * rng.standard_normal(smooth.shape))
    assert np.all(np.abs(s2 / sigma ** 2 - 1) < 0.10)
    s2p = m65a.noise_variance(sigma * rng.standard_normal((20000, 3)))
    assert np.all(np.abs(s2p / sigma ** 2 - 1) < 0.10)


@cap("PR-15")
def test_noise_variance_is_zero_on_clean_smooth_signal():
    t = np.arange(2000) * 0.01
    x = np.stack([np.sin(2 * t), np.exp(-0.1 * t) * np.cos(t)], axis=1)
    s2 = m65a.noise_variance(x)
    assert np.all(s2 < 1e-12 * np.var(x, axis=0))


@cap("PR-15")
def test_W_from_impulse_equals_reference_stencil():
    ref = sel.DEFAULT_REFERENCE                       # SavitzkyGolay(4, 4, order 3) in samples
    k = np.arange(-ref.left, ref.right + 1, dtype=float)
    V = np.vander(k, ref.order + 1, increasing=True)  # local polynomial fit
    w = np.linalg.pinv(V)[1]                          # derivative at the centre, unit step
    assert np.allclose(m65a.reference_stencil(), w, atol=1e-12)
    assert m65a.reference_W() == pytest.approx(float(np.sum(w ** 2)), rel=1e-12)


@cap("PR-15")
def test_noise_floor_margin_formulas():
    rng = np.random.default_rng(2)
    xv = 0.1 * rng.standard_normal((900, 2))
    s2 = m65a.noise_variance(xv)
    sx, sd, dt = np.array([1.0, 2.0]), np.array([3.0, 4.0]), 0.01
    d = m65a.noise_floor_margin("derivative", xv, dt, sx, sd, 20)
    W = m65a.reference_W()
    floor = np.mean(s2 * W / (dt ** 2 * sd ** 2))
    assert d["floor"] == pytest.approx(floor) and d["ell"] == 9
    assert d["margin"] == pytest.approx(floor * np.sqrt(2 / (900 * 2 / 9)))
    r = m65a.noise_floor_margin("rollout", xv, dt, sx, sd, 20)
    fl = np.sqrt(np.mean(s2 / sx ** 2))
    assert r["margin"] == pytest.approx(fl / np.sqrt(2 * 40))
    z = m65a.noise_floor_margin("rollout", np.zeros((100, 2)), dt, sx, sd, 20)
    assert z["margin"] == sel.ABS_TOL


# ------------------------------------------------------------------ rules on known tables
def _table(deriv, roll, nterms, sparsity, units=None):
    rows = []
    for i, (d, r, n, s) in enumerate(zip(deriv, roll, nterms, sparsity)):
        u = units[i] if units else [d]
        rows.append({"index": i, "derivative": d, "rollout": r, "n_terms": n, "sparsity": s,
                     "derivative_units": u, "rollout_units": [r] * len(u),
                     "rollout_members": 20})
    return rows


@cap("PR-15")
def test_rules_on_known_table():
    #                  0      1      2      3
    T1 = _table([1.00, 1.03, 1.20, 1.00], [0.5, 0.4, 0.6, 0.9], [6, 3, 2, 4],
                [0.1, 0.2, 0.3, 0.05])
    xv = np.zeros((300, 2))                        # noise-free: margin = ABS_TOL
    T3 = _table([1.00, 1.03, 1.20, 1.00], [0.5, 0.4, 0.6, 0.9], [6, 3, 2, 4],
                [0.1, 0.2, 0.3, 0.05],
                units=[[0.9, 1.0, 1.1], [1.0, 1.03, 1.06], [1.2] * 3, [0.99, 1.0, 1.01]])
    p = m65a.run_selectors(T1, T3, xv, 0.01, np.ones(2), np.ones(2))
    assert p["S1"]["index"] == 1                   # within 5 %: 0, 1, 3 -> fewest terms
    assert p["S3d"]["index"] == 3                  # exact tie 0/3 -> fewer terms
    assert p["S3r"]["index"] == 1
    assert p["S5d"]["index"] == 3                  # zero noise floor = exact ties only
    # 1-SE: best = 0 (mean 1.0, SE 0.0577); 1 (1.03) and 3 eligible -> 1 (3 terms)
    assert p["S4d"]["index"] == 1
    assert all(v["wall_s"] >= 0 for v in p.values())


@cap("PR-15")
def test_failed_candidates_are_never_selected():
    T1 = _table([float("inf"), 1.0], [float("inf"), 1.0], [1, 5], [0.5, 0.1])
    T1[0]["failed"] = "boom"
    T1[0]["n_terms"] = None
    for crit in ("derivative", "rollout"):
        i, _ = m65a.select_noise_floor(T1, crit, np.zeros((50, 2)), 0.01, np.ones(2),
                                       np.ones(2))
        assert i == 1


# ------------------------------------------------------------------ T1/T3 identity
@cap("PR-15")
def test_T1_T3_coefficients_bitwise_identical():
    import m65a_selection as A
    d = systems.generate("oscillator", 9303, {"noise": 0.02, "n_steps": 600})
    xtr, xva = d["obs_train"][0], d["obs_valid"][0]
    dt = float(d["params"]["dt"])
    data = A.bench_data(xtr, xva, dt)
    sp1 = sel.split([xtr.shape[0], xva.shape[0]], n_explicit=1)
    sp3 = A.block_split(xtr.shape[0], xva.shape[0])
    assert sp3.n_units == 3 and all(u[0].n == 200 for u in sp3.folds[0].valid)
    pool, _ = sel.candidate_pool(data, sp1.folds[0].train, library=sindy_poly(),
                                 optimizer=stlsq(), differentiation=fd(), n_thresholds=3,
                                 degrees=(1, 2))
    t1, c1, _, _ = sel.evaluate(pool, data, sp1, reference=sel.DEFAULT_REFERENCE,
                                n_bootstrap=2)
    t3, c3, _, _ = sel.evaluate(pool, data, sp3, reference=sel.DEFAULT_REFERENCE,
                                n_bootstrap=0)
    assert A.coef_identity(c1, c3)["equal"]
    assert all(len(r["derivative_units"]) == 3 for r in t3 if r.get("failed") is None)
    # a one-ulp change of a single coefficient is detected
    i = next(j for j, c in enumerate(c3) if c and np.any(c[0]))
    bumped = c3[i][0].copy()
    k = np.flatnonzero(bumped)[0]
    bumped.flat[k] = np.nextafter(bumped.flat[k], np.inf)
    c3[i] = [bumped]
    assert A.coef_identity(c1, c3) == {"equal": False, "mismatch": [i], "n": [len(c1), len(c3)]}


# ------------------------------------------------------------------ S7 paired-difference SE
@cap("PR-15")
def test_paired_se_detects_small_systematic_difference_under_common_noise():
    rng = np.random.default_rng(3)
    n, ell = 900, 9
    common = rng.exponential(1.0, n)                    # large noise shared by both candidates
    l0 = common
    l1 = common + 0.02 + 0.001 * rng.standard_normal(n)  # small systematic excess
    T1 = _table([float(np.mean(l0)), float(np.mean(l1))], [1.0, 1.0], [5, 3], [0.1, 0.2])
    # tolerance rule: 2 % excess is inside 5 % -> the sparser (worse) candidate 1
    assert sel.select(T1, "derivative", "tolerance")[0] == 1
    i, info = m65a.select_paired_se(T1, [l0, l1], "derivative", ell)
    assert i == 0 and info["n_eligible"] == 1 and info["n_units"] == n // ell
    # a difference of the same mean that is pure noise (large SE) stays eligible
    l2 = common + 0.02 + 1.0 * rng.standard_normal(n)
    T1b = _table([float(np.mean(l0)), float(np.mean(l2))], [1.0, 1.0], [5, 3], [0.1, 0.2])
    assert m65a.select_paired_se(T1b, [l0, l2], "derivative", ell)[0] == 1
    # rollout: per-origin differences, no blocking
    e0 = rng.exponential(1.0, 20)
    T1r = _table([1.0, 1.0], [float(np.mean(e0)), float(np.mean(e0 + 0.01))], [5, 3],
                 [0.1, 0.2])
    assert m65a.select_paired_se(T1r, [e0, e0 + 0.01], "rollout", ell)[0] == 0
    assert sel.select(T1r, "rollout", "tolerance")[0] == 1
    # failed candidates are excluded
    T1f = _table([1.0, 0.5], [1.0, 1.0], [5, 3], [0.1, 0.2])
    T1f[1]["failed"] = "boom"
    assert m65a.select_paired_se(T1f, [l0, None], "derivative", ell)[0] == 0


@cap("PR-15")
def test_S7_per_unit_losses_reproduce_T1():
    import m65a_selection as A
    d = systems.generate("oscillator", 9303, {"noise": 0.05, "n_steps": 600})
    xtr, xva = d["obs_train"][0], d["obs_valid"][0]
    dt = float(d["params"]["dt"])
    data = A.bench_data(xtr, xva, dt)
    sp1 = sel.split([xtr.shape[0], xva.shape[0]], n_explicit=1)
    pool, _ = sel.candidate_pool(data, sp1.folds[0].train, library=sindy_poly(),
                                 optimizer=stlsq(), differentiation=fd(), n_thresholds=3,
                                 degrees=(1, 2))
    t1, c1, _, _ = sel.evaluate(pool, data, sp1, reference=sel.DEFAULT_REFERENCE,
                                n_bootstrap=0)
    sx, sd, xmax = sel._scales(data, sp1.folds[0].train, sel.DEFAULT_REFERENCE)
    paired, ident = A.s7_losses(pool, t1, c1, xtr, xva, dt, sx, sd, xmax,
                                sel.DEFAULT_HORIZONS, 20)
    assert ident["ok"] and ident["max_rel_dev_derivative"] <= 1e-12 \
        and ident["max_rel_dev_rollout"] <= 1e-12
    assert all(len(e) == 20 for e in paired["rollout"] if e is not None)
    # a corrupted table value is caught
    t1[1] = {**t1[1], "derivative": t1[1]["derivative"] * (1 + 1e-9)}
    with pytest.raises(AssertionError):
        A.s7_losses(pool, t1, c1, xtr, xva, dt, sx, sd, xmax, sel.DEFAULT_HORIZONS, 20)


def sindy_poly():
    from sindy import libraries
    return libraries.Polynomial(2)


def stlsq():
    from sindy import optimizers
    return optimizers.STLSQ()


def fd():
    from sindy import differentiation
    return differentiation.FiniteDifference()


# ------------------------------------------------------------------ no test data / truth
def _run(tmp, poison):
    import m65a_selection as A
    case = {"system": "oscillator", "seed": 9304, "task": "forecasting",
            "params": {"observed_test": True,
                       "system": {"n_test": 4, "noise": 0.02, "n_steps": 600},
                       "method": {"m65a": {"integrator": {"method": "LSODA", "rtol": 1e-8,
                                                          "atol": 1e-8},
                                           "pool_grid": 10, "horizon_steps": 100,
                                           "horizons": [1, 10, 100]}}}}
    prep = evaluate.prepare(case, tmp)
    if poison:                       # test inputs and clean arrays replaced by garbage
        q = dict(np.load(prep["spec"]["query_path"]))
        rng = np.random.default_rng(5)
        q["obs_forecast"] = 1e3 * rng.standard_normal(q["obs_forecast"].shape)
        # since M6.5c the evaluator writes no clean states under observed_test; poison any
        # that would appear, and require their absence
        assert "x_query" not in q and "x0" not in q
        for k in ("x_query", "x0"):
            if k in q:
                q[k] = np.full_like(q[k], np.nan)
        np.savez(prep["spec"]["query_path"], **q)
        prep["truth"] = {k: 1e6 for k in prep["truth"]}         # poisoned evaluator truth
    A.run_case({"spec": prep["spec"]})
    meta = json.loads(str(np.load(prep["spec"]["output_path"])["m65a_json"]))
    return {k: v["index"] for k, v in meta["picks"].items()}, meta


@pytest.mark.slow
@cap("PR-15")
def test_selectors_never_touch_test_data_or_truth(tmp_path):
    a, ma = _run(tmp_path / "a", False)
    b, mb = _run(tmp_path / "b", True)
    assert a == b and "S7d" in a and "S7r" in a
    assert ma["identity"]["S7_per_unit"]["ok"]
    assert ma["T1"] == mb["T1"] and ma["T3"] == mb["T3"]
    assert ma["identity"]["T1_T3_coefficients"]["equal"]
    # E1 (D-0046): production discovery tuning adopted S2's rule (rollout criterion, tolerance
    # rule), so S2 equals both production objectives here and S1 (derivative) no longer does
    assert ma["identity"]["S2_equals_production"]
    assert a["S2"] == ma["identity"]["production_chosen"]["discovery"]
    assert ma["identity"]["S1_refit_equals_tuned"] and ma["identity"]["S2_refit_equals_tuned"]
