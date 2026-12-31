"""E1 tuning defaults (D-0046): discovery tuning scores candidates by validation simulation error
over 10/25/50 steps, forecasting tuning over 100/250/500 steps. Untuned fits and every explicit
setting are unchanged: spelling out the pre-E1 settings reproduces the package before E1
(tests/sindy/data/e1_reference.npz, written by e1_reference_gen.py with git d589931037)."""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import sindy
from sindy.select import DEFAULT_HORIZONS, Options

DATA = Path(__file__).parent / "data"
_spec = importlib.util.spec_from_file_location("e1_gen", DATA / "e1_reference_gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def _numerics():
    """tests/bench/_numerics.py, loaded only by the Standard-suite test (the Quick suite and
    RSI trial trees ship tests/sindy without tests/bench)."""
    spec = importlib.util.spec_from_file_location(
        "_numerics", Path(__file__).parents[1] / "bench" / "_numerics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fit(*a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sindy.fit(*a, **k)


@pytest.mark.standard
def test_explicit_pre_e1_settings_reproduce_the_previous_package():
    """Bitwise on the reference environment; elsewhere coefficients within 1e-8 of channel
    scale (criterion of research/m8d/CI_NUMERICS_DIAGNOSIS.md) and the same chosen candidates."""
    ref = np.load(DATA / "e1_reference.npz")
    got = gen.cases(pre_e1_explicit=True)
    assert set(got) == set(ref.files)
    exact = _numerics().is_reference()
    for k in ref.files:
        if k.endswith("_table"):
            a, b = json.loads(str(ref[k])), json.loads(str(got[k]))
            if exact:
                assert a == b, k
            else:
                assert [r.get("n_terms") for r in a] == [r.get("n_terms") for r in b], k
        elif exact or k.endswith("_chosen"):
            assert np.array_equal(ref[k], got[k]), k
        else:
            _numerics().assert_close_to_scale({k: got[k]}, {k: ref[k]}, rtol=1e-8)


def test_untuned_fit_is_unchanged():
    ref = np.load(DATA / "e1_reference.npz")
    t, x = gen._data()
    got = _fit(x, 0.01).coefficients()
    assert got.shape == ref["untuned_coef"].shape
    assert np.allclose(got, ref["untuned_coef"], rtol=0, atol=1e-12)


def test_discovery_default_is_simulation_error_over_short_horizons():
    t, x = gen._data()
    r = _fit(x, 0.01, autotune=True).selection
    assert r.objective == "discovery" and r.criterion == "rollout"
    assert r.settings["horizons"] == list(DEFAULT_HORIZONS) == [10, 25, 50]
    assert r.as_dict()["schema"] == 2
    head = r.summary_lines()[0]
    assert "simulation error over 10/25/50 steps" in head and '("rollout")' in head
    assert "by validation simulation error" in "\n".join(r.candidate_lines())


def test_forecasting_default_horizons_are_long():
    t, x = gen._data()
    r = _fit(x, 0.01, autotune=True, objective="forecasting", validation=x[:, ::-1].copy()
             ).selection
    assert r.criterion == "rollout" and r.settings["horizons"] == [100, 250, 500]
    assert "horizons_used" not in r.settings                       # 1200-sample validation
    assert "simulation error over 100/250/500 steps" in r.summary_lines()[0]


def test_explicit_settings_win():
    t, x = gen._data()
    r = _fit(x, 0.01, autotune=True, tuning=Options(criterion="derivative")).selection
    assert r.criterion == "derivative" and "derivative error" in r.summary_lines()[0]
    r = _fit(x, 0.01, autotune=True, objective="forecasting", validation=x[:, ::-1].copy(),
             tuning=Options(horizons=(10, 25, 50))).selection
    assert r.settings["horizons"] == [10, 25, 50]


def test_default_horizons_too_long_are_reduced_with_a_check_not_a_warning():
    t, x = gen._data()
    xs = x[:600]                         # internal split: validation block ~150 samples
    m = _fit(xs, 0.01, autotune=True, objective="forecasting")
    r = m.selection
    assert r.settings["horizons_used"] == [100]          # 150 samples: 100 + 20 origins fit
    assert any("need more validation data" in c for c in r.checks)
    assert not r.warnings
    # too short for any long horizon with 20 origins: the short defaults, never one rollout
    r3 = _fit(x[:400], 0.01, autotune=True, objective="forecasting").selection
    assert r3.settings["horizons_used"] == [10, 25, 50]
    assert all(m >= 20 for m in (row.get("rollout_members") or 20 for row in r3.table))
    r2 = _fit(xs, 0.01, autotune=True, objective="forecasting",
              tuning=Options(horizons=(100, 250, 500))).selection
    assert any("exceed the validation length" in w for w in r2.warnings)


def test_delay_lag_search_keeps_short_horizons():
    t, x = gen._data()
    m = _fit(x[:, :1], 0.01, lags="auto")
    rep = m.selection
    assert rep.settings["horizons_used"] == [10, 25, 50]
    assert "simulation error over 10/25/50 steps" in rep.summary_lines()[0]
