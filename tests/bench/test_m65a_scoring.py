"""M6.5a scoring hook (sindy_bench.evaluate.score_m65a) and analysis charges: a perfect
forecast scores 0, a non-finite forecast is charged the cap and counted as divergent (and is
excluded from the completed-case error), oracle picks follow their definitions, and the
analysis charges failed cases (docs/plans/M6.5.md §M6.5a 4, 5, 10)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
sys.path.insert(0, str(ROOT / "sindy-bench" / "tools"))
from sindy_bench import evaluate  # noqa: E402

cap = pytest.mark.cap
TERMS = [[0, 0], [1, 0], [0, 1]]                 # 1, x, y
TRUTH = {(0, (0, 1)): 1.0, (1, (1, 0)): -1.0}     # x' = y, y' = -x


def _case(H=20, T=200, D=2):
    rng = np.random.default_rng(0)
    clean = rng.standard_normal((2, T, D)).cumsum(axis=1)
    pairs = [(b, k) for b in range(2) for k in (8, T // 8, T // 4)]
    target = np.stack([clean[b, k + 1:k + 1 + H] for b, k in pairs])
    idx = np.arange(1, H + 1)
    good = [[0, 0], [0, -1], [1, 0]]                        # exact
    good2 = [[0, 0], [0, -1.1], [1, 0]]                     # exact, larger coefficient error
    extra = [[0.5, 0], [0, -1], [1, 0]]                     # one false positive
    preds = [target.copy(), target.copy(), target + 0.3, target.copy()]
    preds[1][2:, 5:] = np.nan                              # 4 of 6 forecasts fail at step 6
    preds[3][:] = np.nan                                   # every forecast fails
    coefs = [good2, extra, good, None]
    meta = {"H": H, "horizons": [1, 5, 20], "dt": 0.1, "pairs": pairs, "n_pool": 4,
            "coef": coefs, "terms": [TERMS, TERMS, TERMS, None],
            "ok": [[True] * 6] * 4, "errors": [None, None, None, "boom"],
            "picks": {"S1": {"index": 0, "wall_s": 0.0, "info": {}},
                      "S2": {"index": 1, "wall_s": 0.0, "info": {}},
                      "S3d": {"index": 3, "wall_s": 0.0, "info": {}},
                      "S4d": {"index": None, "error": "ValueError: x"}},
            "S6": {"coef": good, "terms": TERMS, "ok": [True] * 6},
            "identity": {}, "costs": {}, "timings": {}}
    o = {"m65a_json": np.array(json.dumps(meta)), "pool_pred": np.stack(preds),
         "pool_idx": idx, "pred_S6": target.copy()}
    ev = {"clean_test": clean, "scale": clean[0].std(axis=0), "params": {}}
    return evaluate.score_m65a(o, ev, TRUTH, {"dim": D, "system": "x"})["m65a"]


@cap("PR-06")
def test_perfect_forecast_and_exact_support():
    r = _case()
    s1 = r["selectors"]["S1"]
    assert s1["index"] == 0 and s1["score"] == 0.0 and s1["divergence_rate"] == 0.0
    assert s1["exact_recovery"] == 1.0 and s1["support_f1"] == 1.0 and s1["n_terms"] == 2
    assert s1["score_completed"] == 0.0 and s1["n_completed"] == 6
    s6 = r["selectors"]["S6"]
    assert s6["score"] == 0.0 and s6["coef_rel_error"] == 0.0


@cap("PR-06")
def test_nonfinite_forecasts_charged_cap_and_divergent():
    r = _case()
    c1 = r["candidates"][1]
    assert c1["divergence_rate"] == pytest.approx(4 / 6)
    # h=1 and h=5 fine (failure from step 6), h=20 charged 10 for 4 of 6 forecasts
    assert c1["nrmse_h1"] == 0.0 and c1["nrmse_h5"] == 0.0
    assert c1["nrmse_h20"] == pytest.approx(10 * 4 / 6)
    assert c1["score_completed"] == 0.0 and c1["n_completed"] == 2
    c3 = r["candidates"][3]
    assert c3["score"] == evaluate.M6C_CAP and c3["divergence_rate"] == 1.0
    assert np.isnan(c3["score_completed"]) and c3["n_completed"] == 0
    assert c3["support_f1"] == 0.0 and c3["refit_failed"]
    assert r["selectors"]["S3d"]["score"] == evaluate.M6C_CAP
    assert r["selectors"]["S4d"]["index"] is None and r["selectors"]["S4d"]["error"]


@cap("PR-06")
def test_status_not_ok_with_finite_states_is_charged():
    rng = np.random.default_rng(0)
    tgt = rng.standard_normal((6, 20, 2))
    r = evaluate._m65a_metrics(tgt.copy(), [False] + [True] * 5, None, None, tgt,
                               np.ones(2), np.arange(1, 21), [1, 20], 0.1, 20, TRUTH, 2)
    assert r["divergence_rate"] == pytest.approx(1 / 6) and r["status_inconsistent"] == 1
    assert r["score"] == pytest.approx(10 / 6)


@cap("PR-06")
def test_oracle_picks():
    r = _case()
    # F1 = 1 for candidates 0 (coef err 0.1/sqrt2) and 2 (coef err 0): O-F1 -> 2 (min error)
    assert r["selectors"]["O-F1"]["index"] == 2
    # scores: 0 -> 0, 1 -> >0, 2 -> >0, 3 -> 10: O-fc -> 0
    assert r["selectors"]["O-fc"]["index"] == 0
    assert evaluate.m65a_oracles([{"support_f1": 1.0, "coef_rel_error": float("nan"),
                                   "score": 1.0},
                                  {"support_f1": 1.0, "coef_rel_error": 0.5, "score": 1.0}]) \
        == {"O-F1": 1, "O-fc": 0}
    assert r["pool_exact_any"] == 1.0


@cap("PR-06")
def test_analysis_charges_failed_cases():
    import m65a_analysis as M
    failed = {"status": "failed", "m": None}
    assert M.val(failed, "S1", "score") == 10.0 and M.val(failed, "S1", "support_f1") == 0.0
    assert M.val(failed, "S1", "divergence_rate") == 1.0
    assert M.val(failed, "S1", "coef_rel_error") is None
    err = {"status": "completed", "m": {"selectors": {"S4d": {"error": "x"}}}}
    assert M.val(err, "S4d", "score") == 10.0
