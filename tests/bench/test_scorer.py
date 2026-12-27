"""Scorer unit tests with analytically known answers (scoring version score-v1)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench"))
from sindy_bench import metrics, systems  # noqa: E402

OSC = systems.OSCILLATOR.truth


def test_perfect_support():
    m = metrics.support_metrics(dict(OSC), OSC)
    assert m["support_f1"] == 1 and m["exact_recovery"] == 1 and m["coef_rel_error"] == 0


def test_dropped_term_exact_values():
    est = dict(OSC)
    est[(0, (1, 0))] = 0.0
    m = metrics.support_metrics(est, OSC)
    assert m["support_recall"] == 0.75 and m["support_precision"] == 1
    assert m["support_f1"] == pytest.approx(6 / 7)
    assert m["coef_rel_error"] == pytest.approx(0.1 / np.sqrt(0.01 + 4 + 4 + 0.01))


def test_extra_term_and_unrepresentable_truth():
    est = {k: v for k, v in OSC.items() if k != (1, (0, 1))}   # library lacks one true term
    est[(0, (2, 0))] = 0.3
    m = metrics.support_metrics(est, OSC)
    assert m["false_pos"] == 1 and m["false_neg"] == 1 and m["representable"] == 0


def test_activity_tolerance_is_absolute():
    est = dict(OSC)
    est[(0, (2, 0))] = 0.5 * metrics.ACTIVE_TOL
    assert metrics.support_metrics(est, OSC)["false_pos"] == 0


def test_empty_model():
    m = metrics.support_metrics({}, OSC)
    assert m["support_f1"] == 0 and m["n_active"] == 0 and m["coef_rel_error"] == 1


def test_forecast_perfect_censored_and_failure():
    t = np.linspace(0, 1, 11)
    true = np.random.default_rng(0).standard_normal((2, 11, 3))
    m = metrics.forecast_metrics(true.copy(), true, t, np.ones(3))
    assert m["forecast_failure_rate"] == 0 and m["vpt_censored_frac"] == 1 and m["vpt_mean"] == 1
    bad = true.copy()
    bad[1, 5:] = np.nan
    assert metrics.forecast_metrics(bad, true, t, np.ones(3))["forecast_failure_rate"] == 0.5


def test_vpt_first_crossing():
    t = np.linspace(0, 1, 11)
    true = np.zeros((1, 11, 1))
    pred = true.copy()
    pred[0, 4:] = 1.0      # normalized error 1 > 0.5 first at index 4 -> t = 0.4
    assert metrics.forecast_metrics(pred, true, t, np.ones(1))["vpt_mean"] == pytest.approx(0.4)


def test_forecast_ignores_initial_sample():
    t = np.linspace(0, 1, 11)
    true = np.zeros((1, 11, 1))
    pred = true.copy()
    pred[0, 0] = 100.0     # t0 is the given initial state; scored futures start at t1
    assert metrics.forecast_metrics(pred, true, t, np.ones(1))["forecast_nrmse_h1"] == 0


def test_scale_floor():
    s = systems.channel_scale(np.ones((1, 10, 2)))   # constant channels -> max(|mean|,1)
    assert np.all(s == 1.0)
