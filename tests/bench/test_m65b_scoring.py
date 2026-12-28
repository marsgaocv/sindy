"""M6.5b scoring hook (sindy_bench.evaluate.score_m65b): known answers for perfect, failed,
diverged-but-finite and partially failed forecasts; completed-case errors are separate and
failed forecasts stay in the primary metrics."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench"))
from sindy_bench import evaluate  # noqa: E402

cap = pytest.mark.cap
H, T, D = 20, 200, 2
HZ = [1, 5, 20]


def _score(full_fn, grid_fn=None):
    rng = np.random.default_rng(0)
    clean = rng.standard_normal((2, T, D)).cumsum(axis=1)
    pairs = [(b, k) for b in range(2) for k in (32, T // 8, T // 4)]
    target = np.stack([clean[b, k + 1:k + 1 + H] for b, k in pairs])
    gi = np.array([1, 5, 10, 15, 20])
    meta = {"family": "history", "observed": list(range(D)), "pairs": pairs, "H": H,
            "horizons": HZ, "dt": 0.1, "grid_idx": gi.tolist(), "b3": True, "timings": {},
            "arms": {"HT_short": {"lags": 2, "lags_chosen": 2, "n_fits": 82, "wall_s": 1.0},
                     "R3": {"lags": 4, "n_candidates": 48, "n_regressions": 48},
                     "_b3": {"V": HZ, "n_origins": 20, "grid": [{}] * 48, "skipped": []}}}
    o = {"m65b_json": np.array(json.dumps(meta)), "pred_HT_short": full_fn(target),
         "pred_R3": (grid_fn or full_fn)(target[:, gi - 1])}
    ev = {"clean_test": clean, "scale": np.ones(D), "params": {}}
    return evaluate.score_m65b(o, ev, {}, {"dim": D, "system": "x"})["m65b"]


@cap("PR-06")
def test_perfect_forecasts():
    r = _score(lambda t: t.copy())
    for arm in ("HT_short", "R3"):
        a = r["arms"][arm]
        assert a["score"] == 0.0 and a["failure_rate"] == 0.0 and a["divergence_rate"] == 0.0
        assert a["completed_score"] == 0.0 and a["n_forecasts"] == 6
        assert a["vpt_censored_frac"] == 1.0 and a["vpt_mean"] == pytest.approx(H * 0.1)
    assert r["arms"]["HT_short"]["lags_chosen"] == 2 and r["arms"]["R3"]["n_regressions"] == 48
    assert r["b3_design"]["n_grid"] == 48 and "_b3" not in r["arms"]


@cap("PR-06")
def test_all_failed_forecasts_are_charged_and_have_no_completed_score():
    def bad(t):
        p = t.copy()
        p[:, 0] = np.nan
        return p
    a = _score(bad)["arms"]["HT_short"]
    assert a["score"] == evaluate.M6C_CAP and a["failure_rate"] == 1.0
    assert a["divergence_rate"] == 1.0 and a["n_failed"] == 6 and a["completed_score"] is None


@cap("PR-06")
def test_finite_blow_up_is_divergence_not_failure():
    def blow(t):
        p = t.copy()
        p[0, -1] += 1e3                       # finite, error > cap at the last step
        return p
    a = _score(blow)["arms"]["HT_short"]
    assert a["failure_rate"] == 0.0 and a["divergence_rate"] == pytest.approx(1 / 6)
    assert a[f"nrmse_h{H}"] == pytest.approx(evaluate.M6C_CAP / 6)
    assert a["completed_score"] == pytest.approx(a["score"])


@cap("PR-06")
def test_completed_case_errors_exclude_failed_forecasts_but_primary_keeps_them():
    def one_failed(t):
        p = t.copy()
        p[1, 3:] = np.inf                     # forecast 1 fails at step 4
        p[2] += 0.1                           # forecast 2 has a small constant error
        return p
    a = _score(one_failed, grid_fn=lambda t: t.copy())["arms"]["HT_short"]
    e2 = np.sqrt(0.1 ** 2)                    # scale 1: pointwise error of forecast 2
    assert a["n_failed"] == 1 and a["failure_rate"] == pytest.approx(1 / 6)
    assert a["nrmse_h1"] == pytest.approx(e2 / 6)
    assert a["nrmse_h5"] == pytest.approx((e2 + evaluate.M6C_CAP) / 6)
    assert a["completed_nrmse_h5"] == pytest.approx(e2 / 5)
    assert a["completed_score"] < a["score"]
    assert a["failed"] == [False, True, False, False, False, False]
