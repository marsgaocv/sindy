"""M6c scoring hook (sindy_bench.evaluate.score_m6c): perfect forecasts score 0, non-finite
forecasts are charged the cap, VPT is censored/zero as defined, the delay truth is exact."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench"))
from sindy_bench import evaluate  # noqa: E402

cap = pytest.mark.cap


def _case(pred_fn, H=20, T=200, D=2):
    rng = np.random.default_rng(0)
    clean = rng.standard_normal((2, T, D)).cumsum(axis=1)
    pairs = [(b, k) for b in range(2) for k in (8, T // 8, T // 4)]
    target = np.stack([clean[b, k + 1:k + 1 + H] for b, k in pairs])
    Tc = 120
    Hc = min(H, T - Tc)
    ctgt = np.stack([clean[b, Tc:Tc + Hc] for b in range(2)])
    meta = {"family": "state", "observed": list(range(D)), "pairs": pairs, "H": H,
            "horizons": [1, 5, 20], "dt": 0.1, "Tc": Tc, "Hc": Hc, "timings": {},
            "arms": {"A": {}, "CX0": {}}}
    o = {"m6c_json": np.array(json.dumps(meta)), "pred_A": pred_fn(target),
         "pred_CX0": pred_fn(ctgt)}
    ev = {"clean_test": clean, "scale": clean[0].std(axis=0), "params": {}}
    spec = {"dim": D, "system": "x"}
    return evaluate.score_m6c(o, ev, {}, spec)["m6c"]["arms"]


@cap("PR-06")
def test_perfect_forecast_scores_zero_and_vpt_censored():
    a = _case(lambda t: t.copy())
    assert a["A"]["score"] == 0.0 and a["A"]["failure_rate"] == 0.0
    assert a["A"]["vpt_censored_frac"] == 1.0 and a["A"]["vpt_mean"] == pytest.approx(2.0)
    assert a["CX0"]["score"] == 0.0


@cap("PR-06")
def test_nonfinite_forecast_charged_cap():
    def bad(t):
        p = t.copy()
        p[:, 0] = np.nan
        return p
    a = _case(bad)
    assert a["A"]["score"] == evaluate.M6C_CAP and a["A"]["failure_rate"] == 1.0
    assert a["A"]["vpt_mean"] == pytest.approx(0.1)        # fails at the first step


@cap("PR-06")
def test_oscillator_delay_truth_is_exact():
    from scipy.linalg import expm
    p = {"damping": 0.1, "omega": 2.0, "dt": 0.01}
    tr = evaluate.m6c_delay_truth("oscillator", [0], p)
    A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
    x = [np.array([1.0, 0.3])]
    for _ in range(50):
        x.append(expm(A * 0.01) @ x[-1])
    y = np.array(x)[:, 0]
    pred = tr[(0, "y0[k]")] * y[1:-1] + tr[(0, "y0[k-1]")] * y[:-2]
    assert np.max(np.abs(pred - y[2:])) < 1e-12
    assert evaluate.m6c_delay_truth("lorenz", [0], p) is None


# ------------------------------------------------------------------ review M6-R15 coverage
def _score(o_extra, meta_extra, *, H=20, T=200, D=2, obs=None, dim=None, scale=None,
           truth=None, params=None, system="x", Tc=120):
    """score_m6c on a synthetic case; the caller adds arms/predictions in `o_extra`."""
    rng = np.random.default_rng(0)
    clean = rng.standard_normal((2, T, D)).cumsum(axis=1)
    obs = list(range(D)) if obs is None else obs
    pairs = [(b, k) for b in range(2) for k in (8, T // 8, T // 4)]
    Hc = min(H, T - Tc)
    meta = {"family": "state", "observed": obs, "pairs": pairs, "H": H, "horizons": [1, 5, 20],
            "dt": 0.1, "Tc": Tc, "Hc": Hc, "timings": {}, "arms": {}}
    meta.update(meta_extra)
    target = np.stack([clean[b, k + 1:k + 1 + H][:, obs] for b, k in pairs])
    ctgt = np.stack([clean[b, Tc:Tc + Hc][:, obs] for b in range(2)])
    o = {"m6c_json": np.array(json.dumps(meta))}
    o.update(o_extra(target, ctgt) if callable(o_extra) else o_extra)
    s = clean[0].std(axis=0) if scale is None else np.asarray(scale, dtype=float)
    ev = {"clean_test": clean, "scale": s, "params": params or {}}
    return evaluate.score_m6c(o, ev, truth or {}, {"dim": dim or D, "system": system})["m6c"], \
        target, ctgt, s


@cap("PR-06")
def test_m6r15_support_and_coefficient_error_known_case():
    truth = {(0, (1, 0)): 1.0, (1, (0, 1)): -2.0}
    terms = [(1, 0), (0, 1), (2, 0)]
    coef = [[1.1, 0.0], [0.0, -2.0], [0.0, 0.5]]   # both true terms, one false positive
    r = evaluate._m6c_support(coef, terms, truth, 2)
    assert r["support_precision"] == pytest.approx(2 / 3) and r["support_recall"] == 1.0
    assert r["support_f1"] == pytest.approx(0.8) and r["exact_recovery"] == 0.0
    assert r["n_active"] == 3 and r["false_pos"] == 1 and r["false_neg"] == 0
    assert r["coef_rel_error"] == pytest.approx(np.sqrt(0.1 ** 2 + 0.5 ** 2) / np.sqrt(5.0))
    # repeated term names are summed; a missed term is a false negative with its full error
    r2 = evaluate._m6c_support([[0.4, 0.0], [0.0, 0.0], [0.6, 0.0]], [(1, 0), (0, 1), (1, 0)],
                               truth, 2)
    assert r2["support_recall"] == 0.5 and r2["false_neg"] == 1 and r2["false_pos"] == 0
    assert r2["coef_rel_error"] == pytest.approx(2.0 / np.sqrt(5.0))
    # through score_m6c (full observation: registry truth, terms as lists)
    out, *_ = _score({"pred_A": np.zeros((6, 20, 2)), "coef_A": np.array(coef)},
                     {"arms": {"A": {"terms": [list(t) for t in terms]}}}, truth=truth)
    assert out["arms"]["A"]["support_f1"] == pytest.approx(0.8)
    assert out["arms"]["A"]["coef_rel_error"] == pytest.approx(r["coef_rel_error"])


@cap("PR-06")
def test_m6r15_pool_candidates_scored_on_saved_index_grid():
    idx = np.array([1, 5, 20])
    truth = {(0, (1, 0)): 1.0, (1, (0, 1)): -2.0}

    def preds(target, _):
        exact = target[:, idx - 1]
        off = exact.copy()
        off[..., 0] += 0.3 * s0                     # e = 0.3/sqrt(2) on every saved step
        return {"pool_pred": np.stack([exact, off]), "pool_idx": idx}
    s0 = 2.0
    pool = {"n": 2, "coef": [[[1.0, 0.0], [0.0, -2.0]], None],
            "terms": [[[1, 0], [0, 1]], [[1, 0], [0, 1]]], "picks": {"derivative": 0},
            "chosen": {"SD": 0, "SF": 1}, "same_pool": True, "same_table": True,
            "identity_refit_equals_tuned": {"SD": True}}
    out, *_ = _score(preds, {"arms": {"pool": pool}}, truth=truth, scale=[s0, 1.0])
    c0, c1 = out["pool"]["candidates"]
    assert c0["score"] == 0.0 and c0["support_f1"] == 1.0 and c0["exact_recovery"] == 1.0
    e = 0.3 / np.sqrt(2)
    assert {k: c1[k] for k in ("nrmse_h1", "nrmse_h5", "nrmse_h20")} == \
        pytest.approx({"nrmse_h1": e, "nrmse_h5": e, "nrmse_h20": e})
    assert c1["score"] == pytest.approx(e) and "support_f1" not in c1     # coef None: no support
    assert c1["vpt_censored_frac"] == 1.0 and c1["vpt_mean"] == pytest.approx(2.0)
    assert out["pool"]["chosen"] == {"SD": 0, "SF": 1} and out["pool"]["n"] == 2


@cap("PR-06")
def test_m6r15_finite_forecast_crossing_vpt_threshold_mid_horizon():
    k = 7                                             # first step with e > 0.5 (1-based)

    def preds(target, _):
        p = target.copy()
        ramp = np.where(np.arange(1, 21) >= k, 0.8, 0.2)       # e(step) = ramp(step)
        p += ramp[None, :, None] * scale[None, None, :]
        return {"pred_A": p}
    scale = np.array([1.5, 0.5])
    out, *_ = _score(preds, {"arms": {"A": {}}}, scale=scale)
    a = out["arms"]["A"]
    assert a["vpt_mean"] == pytest.approx(k * 0.1) and a["vpt_censored_frac"] == 0.0
    assert a["failure_rate"] == 0.0
    assert a["nrmse_h1"] == pytest.approx(0.2) and a["nrmse_h5"] == pytest.approx(0.2)
    assert a["nrmse_h20"] == pytest.approx(0.8)
    assert a["score"] == pytest.approx((0.2 + 0.2 + 0.8) / 3)


@cap("PR-06")
def test_m6r15_mid_horizon_divergence_charged_from_that_step():
    k = 4

    def preds(target, _):
        p = target.copy()
        p[:3, k - 1, 1] = np.inf                     # members 0-2 diverge at step k only
        return {"pred_A": p}
    out, *_ = _score(preds, {"arms": {"A": {}}})
    a = out["arms"]["A"]
    assert a["nrmse_h1"] == 0.0                       # before the divergence: exact
    half = evaluate.M6C_CAP / 2                       # 3 of 6 members charged the cap
    assert a["nrmse_h5"] == pytest.approx(half) and a["nrmse_h20"] == pytest.approx(half)
    assert a["failure_rate"] == 0.5 and a["score"] == pytest.approx(2 * half / 3)
    assert a["vpt_mean"] == pytest.approx((3 * k * 0.1 + 3 * 2.0) / 6)


@cap("PR-06")
def test_m6r15_partial_observation_scores_observed_channels_and_scale_subset():
    obs = [0, 2]
    scale = np.array([2.0, 1e6, 0.25])                # channel 1 (unobserved) must not enter

    def preds(target, _):
        assert target.shape == (6, 20, 2)
        p = target.copy()
        p[..., 1] += 0.1                              # observed channel 2: 0.1 / 0.25 = 0.4
        return {"pred_A": p}
    out, target, _, _ = _score(preds, {"arms": {"A": {}}}, D=3, obs=obs, dim=3, scale=scale)
    a = out["arms"]["A"]
    assert a["score"] == pytest.approx(np.sqrt(0.4 ** 2 / 2))
    assert a["vpt_censored_frac"] == 1.0
    # a partial view of a system without a delay truth scores no support
    out2, *_ = _score({"pred_A": np.zeros((6, 20, 2)), "coef_A": np.ones((3, 2))},
                      {"arms": {"A": {"term_names": ["1", "y0[k]", "y0[k-1]"]}}}, D=3, obs=obs,
                      dim=3, scale=scale, system="lorenz")
    assert "support_f1" not in out2["arms"]["A"]


@cap("PR-06")
def test_m6r15_context_horizons_beyond_hc_are_dropped():
    def preds(_, ctgt):
        assert ctgt.shape == (2, 12, 2)               # Hc = T - Tc = 12 < H = 20
        p = ctgt.copy()
        p[:, 4:] += 1.0                               # from step 5 on
        return {"pred_CX0": p}
    out, *_ = _score(preds, {"arms": {"CX0": {"latency": [{"total": 0.5}]}}}, Tc=188,
                     scale=[4.0, 4.0])
    a = out["arms"]["CX0"]
    assert {k for k in a if k.startswith("nrmse")} == {"nrmse_h1", "nrmse_h5"}   # no h20
    assert a["nrmse_h1"] == 0.0 and a["nrmse_h5"] == pytest.approx(0.25)
    assert a["score"] == pytest.approx(0.125) and a["latency_total_s"] == 0.5
    assert a["vpt_censored_frac"] == 1.0 and a["vpt_mean"] == pytest.approx(12 * 0.1)  # Hc·dt


@cap("PR-06")
def test_m6r15_delay_truth_names_match_history_model_term_names():
    import sindy
    from scipy.linalg import expm
    p = {"damping": 0.1, "omega": 2.0, "dt": 0.01}
    A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
    x = [np.array([1.0, 0.3])]
    for _ in range(400):
        x.append(expm(A * 0.01) @ x[-1])
    y = np.array(x)[:, :1]
    m = sindy.forecasting.HistoryModel(lags=2, library=sindy.Polynomial(1),
                           optimizer=sindy.STLSQ(threshold=1e-3)).fit(y, dt=0.01,
                                                                      feature_names=["y0"])
    # the frozen scorer uses the v1 HistoryModel names y0, y1, ...; API v2 names delay states
    # x0[k], ... by default, so the m6c_pilot_v2 adapter passes the v1 names explicitly
    tr = evaluate.m6c_delay_truth("oscillator", [0], p)
    names = list(m.term_names)
    assert {name for _, name in tr} <= set(names)
    assert {name for _, name in tr} == {n for n in names if n in ("y0[k]", "y0[k-1]")}
    # the fitted recursion recovers the delay truth exactly under these names
    r = evaluate._m6c_support(np.asarray(m.coefficients()), names, tr, 1)
    assert r["exact_recovery"] == 1.0 and r["coef_rel_error"] < 1e-8
    # and the default library (Polynomial(2)) uses the same names for the linear terms
    m2 = sindy.forecasting.HistoryModel(lags=2).fit(y, dt=0.01, feature_names=["y0"])
    assert {name for _, name in tr} <= set(m2.term_names)


# ------------------------------------------------------------------ review M6 nit n-7
def test_m6rn7_cell_p1_charges_failed_cases_like_the_primary_contrasts():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench" / "tools"))
    import m6c_analysis as an

    def row(seed, sd, sf, status="completed"):
        m = None if status != "completed" else {
            "arms": {"SD": {"score": sd}, "SF": {"score": sf}},
            "pool": {"chosen": {"SD": 0, "SF": 0}}}
        return {"cell": "x/full/0", "seed": seed, "status": status, "m": m, "system": "x"}
    rows = [row(1, 1.0, 0.5), row(2, 1.0, 0.5), row(3, None, None, "failed")]
    rng = np.random.default_rng(0)
    p1 = an.cell_p1(rows, "x/full/0", [1, 2, 3], rng)
    # the failed case is charged score 10 in both arms (difference 0), not dropped
    assert p1["P1_mean"] == pytest.approx(1.0 / 3)
    assert p1["equivalence_margin"] == pytest.approx(0.05 * (0.5 + 0.5 + an.CAP) / 3)
    assert p1["same_model_rate"] == 1.0                 # completed cases only
    pc = an.per_cell(rows, "x/full/0", ["SD", "SF"], rng)
    assert pc["failed_cases"] == 1
    assert pc["arms"]["SF"]["score"]["mean"] == pytest.approx((0.5 + 0.5 + an.CAP) / 3)


@cap("PR-06")
def test_m6rr_n4_finite_errors_are_capped_not_charged_as_failures():
    """Re-review N-4: a huge but finite error is capped at M6C_CAP and is not a failure."""
    a = _case(lambda t: t + 1e6)
    for h in (1, 5, 20):
        assert a["A"][f"nrmse_h{h}"] == evaluate.M6C_CAP
    assert a["A"]["score"] == evaluate.M6C_CAP and a["A"]["failure_rate"] == 0.0


@cap("PR-06")
def test_m6rr_n4_context_horizon_equal_to_hc_is_kept():
    """Re-review N-4: a horizon equal to the context forecast length Hc is scored (h <= Hc)."""
    a = _case(lambda t: t.copy())          # H = Hc = 20 and horizons include 20
    assert "nrmse_h20" in a["CX0"] and a["CX0"]["nrmse_h20"] == 0.0


@cap("PR-06")
def test_m6rr_n4_context_latency_is_the_mean_over_entries():
    """Re-review N-4: context latency is aggregated by mean, not max."""
    rng = np.random.default_rng(0)
    clean = rng.standard_normal((2, 200, 2)).cumsum(axis=1)
    ctgt = np.stack([clean[b, 120:140] for b in range(2)])
    meta = {"family": "state", "observed": [0, 1], "pairs": [(0, 8)], "H": 20, "horizons": [1, 20],
            "dt": 0.1, "Tc": 120, "Hc": 20, "timings": {},
            "arms": {"CX0": {"latency": [{"total": 1.0}, {"total": 3.0}]}}}
    o = {"m6c_json": np.array(json.dumps(meta)), "pred_CX0": ctgt.copy()}
    ev = {"clean_test": clean, "scale": clean[0].std(axis=0), "params": {}}
    a = evaluate.score_m6c(o, ev, {}, {"dim": 2, "system": "x"})["m6c"]["arms"]
    assert a["CX0"]["latency_total_s"] == 2.0
