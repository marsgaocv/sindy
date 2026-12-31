"""Delay spacing lag_step=k: windows [y_k, y_{k-s}, ..., y_{k-(L-1)s}]. The default (1) must
reproduce the package before lag_step existed bit for bit (tests/sindy/data/m8f_reference.npz,
written by m8f_reference_gen.py with the previous source tree)."""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest

import sindy
from sindy.forecasting import HistoryModel, delay_windows

DATA = Path(__file__).parent / "data"
_spec = importlib.util.spec_from_file_location("m8f_gen", DATA / "m8f_reference_gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def _numerics():
    """tests/bench/_numerics.py, loaded only by the Standard-suite tests below: the Quick suite
    (and RSI trial trees, which ship tests/sindy without tests/bench) must collect without it."""
    spec = importlib.util.spec_from_file_location(
        "_numerics", Path(__file__).parents[1] / "bench" / "_numerics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Cross-platform criterion (another libm or OpenBLAS kernel; research/m8d/CI_NUMERICS_DIAGNOSIS.md).
# Arrays: within CROSS_RTOL of each array's channel scale. Measured on the reference host with the
# Haswell and Sandybridge OpenBLAS kernels: largest differences 3.3e-10 and 5.4e-10 of channel scale
# (200-step delay rollouts amplify ulp-level coefficient differences), so 1e-8 leaves a ~19x margin
# and is still scientifically negligible; a 1e-7 perturbation of the reference is rejected (negative
# control below). Not yet measured with another libm (glibc >= 2.28); this test is Standard-suite
# only, which is defined on the reference environment. Report fields: discrete
# values (indices, lags, pool, term counts, flags, strings) exactly; floats within
# CROSS_RTOL * |reference| + SCORE_ATOL, where SCORE_ATOL = 1e-10 covers validation scores at the
# noise floor (~1e-12 on these O(1) series; measured differences up to 1.6e-12).
CROSS_RTOL = 1e-8
SCORE_ATOL = 1e-10


def _close_json(a, b):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys()
        for k in a:
            _close_json(a[k], b[k])
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b)
        for u, v in zip(a, b):
            _close_json(u, v)
    elif isinstance(a, float) and isinstance(b, float):
        assert abs(a - b) <= CROSS_RTOL * abs(a) + SCORE_ATOL, (a, b)
    else:
        assert a == b


def _assert_matches_reference(ref, got, exact):
    assert set(got) == set(ref)
    for k in ref:
        if k in ("auto_report", "tuned_report"):
            a, b = json.loads(str(ref[k])), json.loads(str(got[k]))
            if exact:
                assert a == b
            else:
                _close_json(a, b)
        elif exact:
            assert np.array_equal(ref[k], got[k]), k
        else:
            _numerics().assert_close_to_scale({k: got[k]}, {k: ref[k]}, rtol=CROSS_RTOL)


@pytest.mark.standard
def test_default_reproduces_the_previous_package():
    """Bit for bit on the reference numerical environment; elsewhere within the measured
    cross-platform criterion above."""
    ref = np.load(DATA / "m8f_reference.npz")
    got = gen.cases(pre_e1_explicit=True)       # E1 changed only the tuning default
    _assert_matches_reference({k: ref[k] for k in ref.files}, got, _numerics().is_reference())


@pytest.mark.standard
def test_cross_platform_criterion_rejects_a_perturbed_reference():
    """Negative control: arrays off by 1e-7 relative (10x the bound) fail the tolerance branch."""
    ref = np.load(DATA / "m8f_reference.npz")
    arrays = {k: ref[k] for k in ref.files if k not in ("auto_report", "tuned_report")}
    bad = {k: v * (1 + 1e-7) for k, v in arrays.items()}
    with pytest.raises(AssertionError):
        _assert_matches_reference(arrays, bad, exact=False)
    _assert_matches_reference(arrays, dict(arrays), exact=False)


def _series(n=800, dt=0.02):
    t = dt * np.arange(n)
    return np.c_[np.sin(t) + 0.3 * np.sin(2.1 * t), np.cos(1.3 * t)]


def test_explicit_lag_step_1_is_the_default_bitwise():
    x = _series()
    a, b = sindy.fit(x, 0.02, lags=3), sindy.fit(x, 0.02, lags=3, lag_step=1)
    assert np.array_equal(a.coefficients(), b.coefficients())
    assert np.array_equal(a.forecast(steps=100).x, b.forecast(steps=100).x)
    assert repr(a) == repr(b) and "lag_step" not in repr(a)
    assert a.settings == b.settings and "lag_step" not in a.settings
    assert a.window_rows == 3 and a.term_names == b.term_names


def test_lag_step_matches_a_hand_built_delay_design():
    x, s, L = _series(), 5, 3
    m = sindy.fit(x, 0.02, lags=L, lag_step=s)
    k = np.arange((L - 1) * s, len(x) - 1)
    z = np.hstack([x[k], x[k - s], x[k - 2 * s]])            # newest first
    want = sindy.fit(z[:, :2], discrete=True, x_next=x[k + 1], u=z[:, 2:],
                     library=sindy.Polynomial(2))
    assert np.array_equal(m.coefficients(), want.coefficients())
    assert m.term_names[:7] == ["1", "x0[k]", "x1[k]", "x0[k-5]", "x1[k-5]", "x0[k-10]",
                                "x1[k-10]"]
    zz, tt, kk = delay_windows(x, L, step=s)
    assert np.array_equal(zz, z) and np.array_equal(tt, x[k + 1]) and np.array_equal(kk, k)
    # one-step predictions on every window = the design matrix times the coefficients
    win = np.stack([x[i - (L - 1) * s:i + 1] for i in k])
    assert np.allclose(m.predict_next(win), want.predict_next(z[:, :2], u=z[:, 2:]),
                       rtol=1e-13, atol=1e-13)
    assert np.array_equal(m(x)[:-1], m.predict_next(win))


def test_rollout_uses_the_spaced_samples():
    # a linear recurrence that needs y[k-4]: y[k+1] = 1.1 y[k] - 0.3 y[k-4] (|roots| <= 0.9975)
    y = np.zeros((400, 1))
    y[:5, 0] = [1.0, 0.8, 0.5, 0.1, -0.2]
    for i in range(4, 399):
        y[i + 1] = 1.1 * y[i] - 0.3 * y[i - 4]
    y /= np.abs(y).max()
    m = sindy.fit(y[:300], lags=2, lag_step=4, library=sindy.Polynomial(1),
                  optimizer=sindy.STLSQ(threshold=1e-3))
    assert m.coefficients(as_dict=True)["x0"] == {"x0[k]": pytest.approx(1.1),
                                                  "x0[k-4]": pytest.approx(-0.3)}
    f = m.forecast(steps=99)
    np.testing.assert_allclose(f.x, y[300:399], rtol=1e-8, atol=1e-10)
    s = m.simulate(y[:5], steps=50)                          # x0: the last 5 = (L-1)s+1 rows
    np.testing.assert_allclose(s.x, y[4:55], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(m.forecast(y[:200], steps=10).x, y[200:210], rtol=1e-8,
                               atol=1e-10)
    # negative control: consecutive lags cannot represent the y[k-4] dependence
    m1 = sindy.fit(y[:300], lags=2, library=sindy.Polynomial(1),
                   optimizer=sindy.STLSQ(threshold=1e-3))
    assert np.max(np.abs(m1.forecast(steps=99).x - y[300:399])) > 1e-2


def test_errors_and_window_checks():
    x = _series(200)
    with pytest.raises(ValueError, match="lag_step applies to delay models"):
        sindy.fit(x, 0.02, lag_step=2)
    with pytest.raises(ValueError, match="lag_step applies to delay models"):
        sindy.fit(x, 0.02, lags=1, lag_step=2)
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="lag_step must be a positive integer"):
            sindy.fit(x, 0.02, lags=2, lag_step=bad)
    with pytest.raises(ValueError, match="positive integer"):
        HistoryModel(2, lag_step=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with pytest.raises(ValueError, match="not available with the v1 tune=True"):
            sindy.fit(x, 0.02, lags=2, lag_step=2, tune=True)
    m = sindy.fit(x, 0.02, lags=3, lag_step=4)
    assert m.window_rows == 9
    with pytest.raises(ValueError, match=r"shape \(9, 2\)"):
        m.simulate(x[:3], steps=2)
    with pytest.raises(ValueError, match="window_rows=9"):
        m.forecast(x[:5], steps=2)
    with pytest.raises(ValueError, match="needs at least 10"):
        sindy.fit(x[:9], 0.02, lags=3, lag_step=4)
    assert "spaced 4 samples apart" in m.summary()
    assert m.settings["lag_step"] == 4
    re = sindy.fit(x, 0.02, **m.settings)
    assert np.array_equal(re.coefficients(), m.coefficients())


def test_auto_searches_only_the_lag_count():
    x = _series(1500)[:, :1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sindy.fit(x, 0.02, lags="auto")
        b = sindy.fit(x, 0.02, lags="auto", lag_step=3)
    lags_a = sorted({c["lags"] for c in a.selection.pool})
    lags_b = sorted({c["lags"] for c in b.selection.pool})
    assert lags_a == lags_b
    assert len(a.selection.pool) == len(b.selection.pool)
    assert all(c.get("lag_step") == (3 if c["lags"] > 1 else None) for c in b.selection.pool)
    assert all("lag_step" not in c for c in a.selection.pool)
    assert b.lag_step == 3 and b.selection.settings["lag_step"] == 3
    assert "lag_step" not in a.selection.settings
    assert any("step 3" in ln for ln in b.selection.summary_lines())
