"""M8d regression tests for the M8c usability findings (docs/reviews/M8c_USABILITY_REPORT.md).

Each test pins one fix: U1/U3 tuning diagnostics (selection unchanged), U2 PDE ridge-scale
warning (result unchanged), U4 pairing documentation and behaviour, U5 array protocol on
results, U6 delay-forecast times, U9 save/load checks, U14 equation format, U16 version.
"""
import io
import json
import re
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy
from sindy import pde as _pde
from sindy import select as _sel

ROOT = Path(__file__).resolve().parents[2]


def lorenz(n, dt, noise=0.0, seed=0):
    def f(_, s):
        return [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]]
    tt = dt * np.arange(n)
    x = solve_ivp(f, (0, tt[-1]), [-8.0, 7.0, 27.0], t_eval=tt, method="DOP853",
                  rtol=1e-12, atol=1e-12).y.T
    return x + noise * x.std(0) * np.random.default_rng(seed).normal(size=x.shape)


def oscillator(n=1000, dt=0.01):
    t = dt * np.arange(n)
    return t, np.column_stack([np.cos(t), -np.sin(t)])


# ------------------------------------------------------------------ U1 discovery diagnostic
def _row(i, n_terms, derivative, rollout):
    return {"index": i, "n_terms": n_terms, "sparsity": 0.1, "derivative": derivative,
            "derivative_units": [], "rollout": rollout, "rollout_units": [], "failed": None}


def test_u1_criteria_disagree_reports_support_difference_only():
    pool = [{"library": {"type": "polynomial", "degree": 2},
             "optimizer": {"type": "stlsq", "threshold": 0.1}}] * 3
    table = [_row(0, 6, 1.00, 0.9), _row(1, 7, 1.01, 0.2), _row(2, 7, 2.0, 0.21)]
    a, b = np.zeros((10, 3)), np.zeros((10, 3))
    a[:6].flat[:6] = 1.0
    b[:7].flat[:7] = 1.0
    coefs = [[a], [b], [b]]
    msg = _sel._criteria_disagree(table, coefs, 0, pool, "tolerance", 0.05)
    assert len(msg) == 1 and "#0 (6" in msg[0] and "#1 (7" in msg[0]
    assert 'objective="forecasting"' in msg[0]
    # same support at a different threshold: no message
    assert _sel._criteria_disagree(table, [[b], [b], [b]], 0, pool, "tolerance", 0.05) == []
    # the rollout criterion agrees with the discovery choice: no message
    table[0]["rollout"] = 0.1
    assert _sel._criteria_disagree(table, coefs, 0, pool, "tolerance", 0.05) == []


@pytest.mark.slow
def test_u1_noisy_discovery_tuning_warns_and_selection_is_unchanged():
    x = lorenz(2000, 0.005, noise=0.02)
    with pytest.warns(UserWarning, match="discovery criterion chose") as rec:
        m = sindy.fit(x, 0.005, autotune=True)
    assert rec[0].filename == __file__              # points at the user's call
    rep = m.selection
    assert rep.objective == "discovery" and len(rep.checks) == 1
    assert rep.checks[0] not in rep.warnings        # frozen outputs record warnings, not checks
    assert "check: the discovery criterion" in m.summary()
    # the diagnostic never changes the choice: the same rule on the same table
    chosen, _ = _sel.select(rep.table, "derivative", "auto")
    assert chosen == rep.chosen


def test_u1_clean_tuning_has_no_check():
    t, x = oscillator()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        m = sindy.fit(x, t, autotune=True)
    assert m.selection.checks == []


# ------------------------------------------------------------------ U3 long-rollout diagnostic
@pytest.mark.slow
def test_u3_diverging_delay_model_warns():
    x = lorenz(5000, 0.01)[:, 0]
    with pytest.warns(UserWarning, match="diverges after"):
        m = sindy.fit(x, 0.01, lags="auto", library=sindy.Polynomial(degree=3),
                      optimizer=sindy.STLSQ(threshold=1e-4))
    assert any("validation block" in c for c in m.selection.checks)


def test_u3_check_silent_for_stable_model_and_direct_call():
    t, x = oscillator(2000)
    m = sindy.fit(x[:, 0], 0.01, lags="auto")
    assert m.selection.checks == []
    xv = x[1500:, :1]
    assert _sel._long_rollout_check(m, "history", x[:1500, :1], xv, None, (10, 25, 50)) == []


def test_u3_check_detects_divergence_on_a_constructed_map():
    class Blowup:                                # x[k+1] = 2 x[k]: |x| passes the bound
        lags = 1

        def _rollout(self, win, steps, u=None):
            x0 = np.asarray(win, dtype=float).reshape(1, -1)
            p = x0[:, None, :] * 2.0 ** np.arange(1, steps + 1)[None, :, None]
            return type("R", (), {"states": p})()
    xt = np.ones((100, 1))
    out = _sel._long_rollout_check(Blowup(), "discrete", xt, np.ones((200, 1)), None, (10,))
    assert len(out) == 1 and "diverges after 9 of 199 steps" in out[0]
    # short validation blocks are skipped (nothing beyond the scored horizons)
    assert _sel._long_rollout_check(Blowup(), "discrete", xt, np.ones((10, 1)), None, (10,)) == []


# ------------------------------------------------------------------ U2 PDE ridge warning
def _heat(nu=0.5, nx=64, nt=200):
    x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
    t = np.linspace(0, 1, nt)
    u = sum(np.exp(-nu * k * k * t)[:, None] * np.sin(k * x)[None, :] / k for k in (1, 2, 3))
    return x, t, u[..., None]


def test_u2_ridge_ratio_warning_and_result_unchanged():
    x, t, u = _heat()
    grid = sindy.Grid(x, periodic=True)
    lib = sindy.WeakPDELibrary()
    with pytest.warns(UserWarning, match="ridge penalty alpha=0.05") as rec:
        m_def = sindy.fit(u, t, grid=grid, library=lib)
    assert rec[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sindy.fit(u, t, grid=grid, library=lib, optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-5))
        sindy.fit(u, t, grid=grid, library=lib, optimizer=sindy.STLSQ(threshold=0.05, alpha=0.0))
    with warnings.catch_warnings():               # the warning does not change the fit
        warnings.simplefilter("ignore")
        again = sindy.fit(u, t, grid=grid, library=lib)
    np.testing.assert_array_equal(again.coefficients(), m_def.coefficients())


def test_u2_ridge_ratios_respect_normalization_and_threshold():
    th = [np.ones((4, 2))]
    np.testing.assert_allclose(_pde._ridge_ratios(sindy.STLSQ(alpha=0.4), th), [0.1, 0.1])
    y = [np.ones((4, 1))]                                    # only column 0 is needed
    th2 = [np.column_stack([np.ones(4), 1e-6 * np.arange(4.0)])]
    r = _pde._ridge_ratios(sindy.STLSQ(alpha=0.4), th2, y)
    assert r[0] == pytest.approx(0.1) and r[1] == 0.0       # a negligible column never warns
    assert _pde._ridge_ratios(sindy.STLSQ(alpha=0.4, normalize_columns=True), th) is None
    assert _pde._ridge_ratios(sindy.STLSQ(alpha=0.0), th) is None
    assert _pde._ridge_ratios(sindy.SR3(), th) is None      # SR3 has no ridge alpha


# ------------------------------------------------------------------ U4 pairing
def _independent_models(n=3):
    t = np.linspace(0, 4, 401)
    xs = [np.column_stack([np.cos(k * t), -k * np.sin(k * t)]) for k in (1.0, 1.5, 2.0)[:n]]
    return t, sindy.fit(xs, t, mode="independent")


def test_u4_docstrings_describe_pairing_and_all_pairs():
    for fn in (sindy.SINDy.simulate, sindy.SINDy.forecast, sindy.SINDy.__call__,
               sindy.DiscreteSINDy.forecast):
        doc = " ".join(fn.__doc__.split())
        assert "all_pairs=True" in doc and "paired" in doc.lower(), fn.__qualname__


def test_u4_equal_counts_pair_and_all_pairs_cross():
    t, m = _independent_models()
    x0 = np.array([[1.0, 0.0], [0.5, 0.0], [0.2, 0.0]])
    paired = np.asarray(m.simulate(x0, steps=5, method="rk4"))
    crossed = np.asarray(m.simulate(x0, steps=5, method="rk4", all_pairs=True))
    assert paired.shape == (3, 6, 2) and crossed.shape == (3, 3, 6, 2)
    for i in range(3):
        np.testing.assert_allclose(paired[i], crossed[i, i])
        np.testing.assert_allclose(crossed[i, 0], np.asarray(m[i].simulate(x0[0], steps=5,
                                                                         method="rk4")))


# ------------------------------------------------------------------ U5 results as arrays
def test_u5_results_support_np_asarray():
    t, x = oscillator()
    m = sindy.fit(x, t)
    f = m.forecast(steps=4)
    a = np.asarray(f)
    assert a.shape == (4, 2) and a is f.x
    assert np.asarray(f, dtype=np.float32).dtype == np.float32
    assert np.array(f) is not f.x and np.array_equal(np.array(f), f.x)    # copy by default
    with pytest.raises(ValueError, match="copy"):
        np.asarray(f, dtype=np.float32, copy=False)
    b = m.simulate(x[:3], steps=4)
    assert np.asarray(b).shape == (3, 5, 2)
    np.testing.assert_array_equal(np.asarray(b) - b.x, 0.0)           # arithmetic works
    h = sindy.fit(x[:, 0], 0.01, lags=3)
    assert np.asarray(h.forecast(x[-10:, 0], steps=4)).shape == (4, 1)


def test_u5_context_forecast_results_support_np_asarray():
    t, x = oscillator(600)
    r = sindy.forecasting.forecast(x, horizon=5, dt=0.01)
    assert np.asarray(r).shape == (5, 2) and r.x is r.states
    rb = sindy.forecasting.forecast([x, 0.5 * x], horizon=5, dt=0.01)
    assert np.asarray(rb).shape == (2, 5, 2)


# ------------------------------------------------------------------ U6 delay-forecast times
def test_u6_delay_forecast_times_documented_and_absolute_with_t():
    t, x = oscillator(400)
    h = sindy.fit(x[:, 0], 0.01, lags=3)
    np.testing.assert_allclose(h.forecast(x[50:100, 0], steps=2).t, [0.50, 0.51])
    np.testing.assert_allclose(h.forecast(x[50:100, 0], steps=2, t=t[50:100] + 5).t,
                               [6.00, 6.01])
    doc = " ".join(type(h).forecast.__doc__.split())
    assert "first sample is time 0" in doc and "absolute times" in doc


# ------------------------------------------------------------------ U9 save / load
def _custom(f2):
    return sindy.Custom([lambda v: v, f2], names=["{}", "g({})"])


def test_u9_custom_library_save_warns_and_load_checks_values(tmp_path):
    t, x = oscillator(500)
    m = sindy.fit(x, t, library=_custom(np.sin))
    p = tmp_path / "m.json"
    with pytest.warns(UserWarning, match="holds your own functions"):
        sindy.save(m, p)
    back = sindy.load(p, library=_custom(np.sin))
    np.testing.assert_array_equal(back(x), m(x))
    with pytest.raises(ValueError, match="does not compute the same features"):
        sindy.load(p, library=_custom(np.cos))                  # same names, other function
    doc = json.loads(p.read_text())
    del doc["library_probe"]                                    # a file from before the check
    old = tmp_path / "old.json"
    old.write_text(json.dumps(doc))
    sindy.load(old, library=_custom(np.cos))                    # loads, unchecked (documented)


def test_u9_plain_models_save_silently_and_store_probe(tmp_path):
    t, x = oscillator(500)
    m = sindy.fit(x, t)
    p = tmp_path / "m.json"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sindy.save(m, p)
    assert np.shape(json.loads(p.read_text())["library_probe"]) == (7, len(m.term_names))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        sindy.load(p, library=sindy.Polynomial(2))              # the same library: accepted
    with pytest.raises(ValueError):                             # different terms: refused
        sindy.load(p, library=sindy.Polynomial(3))


def test_u9_docstrings_and_delay_model_error(tmp_path):
    assert "probe" in " ".join(sindy.load.__doc__.split()) or "checked" in sindy.load.__doc__
    assert "Delay models" in sindy.save.__doc__
    t, x = oscillator(500)
    h = sindy.fit(x[:, 0], 0.01, lags=3)
    with pytest.raises(NotImplementedError, match=r"delay model \(fitted with lags=\)") as e:
        sindy.save(h, tmp_path / "h.json")
    assert "HistoryModel" not in str(e.value)


# ------------------------------------------------------------------ U14 equation format
def test_u14_native_format_and_compat_keeps_pysindy_format():
    t = np.linspace(0, 2, 201)
    x = np.column_stack([t, 2 - 0.5 * t ** 2])             # x0' = 1, x1' = -x0
    m = sindy.fit(x, t, library=sindy.Polynomial(1))
    eq = m.equations()
    assert eq == ["1.000", "-1.000 x0"]                     # the constant prints bare
    t2, y = oscillator()
    m2 = sindy.fit(y, t2, library=sindy.Polynomial(1), optimizer=sindy.STLSQ(threshold=0.05))
    assert m2.equations() == ["1.000 x1", "-1.000 x0"]
    buf = io.StringIO()
    m2.print(file=buf)
    assert buf.getvalue() == "x0' = 1.000 x1\nx1' = -1.000 x0\n"
    from sindy.compat import pysindy as ps
    cm = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1),
                  optimizer=ps.STLSQ(threshold=0.05))
    cm.fit(y, t=0.01)
    assert cm.equations() == [" 1.000 x1", "-1.000 x0"]          # PySINDy's sign padding
    assert m._equations(3, None, pysindy=True) == [" 1.000 1", "-1.000 x0"]


# ------------------------------------------------------------------ U16 version
def test_u16_pyproject_version_matches_package():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert meta["project"]["version"] == sindy.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", sindy.__version__)
