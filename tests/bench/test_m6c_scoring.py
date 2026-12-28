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
