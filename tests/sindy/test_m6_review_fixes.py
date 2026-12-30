"""Regression tests for the M6 independent review findings (research/upstream/reviews/M6.md):
M6-R3 (history-length selection through the public API), M6-R5 (ConstrainedSR3 check (b)
independent of units and of nu), M6-R6 (weight cache independent of call order), M6-R8
(validation= with internal-split options) and nit n-3 (absolute times in context status
messages)."""
import warnings
from collections import Counter

import numpy as np
import pytest

import sindy
from sindy import select as sel

cap = pytest.mark.cap
DT = 0.01


def _oscillator_x(n=600, dt=DT):
    """Damped linear oscillator observed in x only (an exact 2-delay linear recursion)."""
    from scipy.linalg import expm
    a = expm(np.array([[-0.1, 2.0], [-2.0, -0.1]]) * dt)
    x = np.empty((n, 2))
    x[0] = [1.0, 0.3]
    for k in range(n - 1):
        x[k + 1] = a @ x[k]
    return x[:, :1]


# ------------------------------------------------------------------ M6-R3
@cap("PR-10", "PR-15")
def test_m6r3_forecast_history_tune_selects_lags_when_lags_none():
    y = _oscillator_x()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cf = sindy.forecasting.forecast(y, horizon=20, dt=DT, kind="history", tune=True)
        m, rep, msg = sel.tune_context(y, kind="history", dt=DT, u=None, lags=None,
                                       library=None, optimizer=None, differentiation=None,
                                       fit_kw=None)
    lags_in_pool = sorted({c["lags"] for c in cf.selection.pool})
    assert not msg and not cf.fallback and len(lags_in_pool) > 1
    assert set(lags_in_pool) <= {1, 2, 4, 8}
    assert cf.selection.settings["lags"] == lags_in_pool
    assert cf.selection.settings["lags_chosen"] == cf.model.lags == m.lags
    assert rep.settings["lags_chosen"] == m.lags
    assert np.array_equal(cf.model.coefficients(), m.coefficients())    # same as the hook


@cap("PR-10", "PR-15")
def test_m6r3_explicit_lags_fix_l_and_untuned_default_is_unchanged():
    y = _oscillator_x()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fixed = sindy.forecasting.forecast(y, horizon=20, dt=DT, kind="history", tune=True, lags=2)
        plain = sindy.forecasting.forecast(y, horizon=20, dt=DT, kind="history")
    assert {c["lags"] for c in fixed.selection.pool} == {2}
    assert fixed.model.lags == 2 and fixed.selection.settings["lags_chosen"] == 2
    assert plain.model.lags == 4 and plain.selection is None
    ref = sindy.forecasting.HistoryModel(4).fit(y, dt=DT)
    assert np.array_equal(plain.model.coefficients(), ref.coefficients())


@cap("PR-15")
def test_m6r3_fit_tune_with_lags_points_to_the_delay_model_paths():
    x = np.cumsum(np.random.default_rng(0).standard_normal((400, 2)), axis=0)
    with pytest.raises(ValueError, match="delay models") as e:
        sindy.fit(x, dt=DT, tune=True, lags=(1, 2))
    assert 'lags="auto"' in str(e.value) and "tune_context" in str(e.value)  # M8b: v2 pointer
    assert "integration" not in str(e.value)


# ------------------------------------------------------------------ M6-R5
def _r5_design():
    rng = np.random.default_rng(0)
    n, p, d = 200, 6, 2
    th = rng.normal(size=(n, p))
    xi = np.zeros((p, d))
    xi[0, 0], xi[1, 0], xi[1, 1] = 1, -1, 2
    noise = rng.normal(size=(n, d))
    c = np.zeros((2, p * d))
    c[0, 0], c[0, 2], c[1, 3] = 1, 1, 1
    c3 = np.vstack([c, c[0] + 1e-13 * rng.normal(size=p * d)])     # near-copy third row
    return th, th @ xi + 1e-3 * noise, c3


@cap("OPT-17")
def test_m6r5_reviewer_probe_consistent_small_theta_and_tiny_nu_not_failed():
    """num/p7_fp.py: d3 = 0 makes the near-copy row consistent; Θ and y scaled together keep
    Ξ about 2. The ridge reference marked these `failed` (5e9x and 5e21x 'amplification')."""
    from sindy.optimizers import ConstrainedSR3
    th, y, c3 = _r5_design()
    d = np.array([0.0, 2.0, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sc in (1e-6, 1e-4, 1e-3, 1e-2):
            for kw in ({}, {"normalize_columns": True}, {"nu": 1e-12}):
                r = ConstrainedSR3(constraint_lhs=c3, constraint_rhs=d, **kw).fit(th * sc,
                                                                                 y * sc)
                assert r.status.state != "failed", (sc, kw, r.status.message)


@cap("OPT-17")
def test_m6r5_check_b_is_independent_of_theta_scale_and_nu():
    """Θ scaled by a, y by b (so Ξ scales by b/a and d with it), ν over 18 decades, both
    normalize_columns settings: the near-inconsistent system (d3 = 1) is always `failed`, the
    consistent one (d3 = 0) never."""
    from sindy.optimizers import ConstrainedSR3
    th, y, c3 = _r5_design()
    states = {0.0: Counter(), 1.0: Counter()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rhs3 in states:
            for a in (1e-6, 1e-4, 1e-2, 1.0, 1e4):
                for b in (1e-6, 1.0, 1e6):
                    for nu in (1e-12, 1e-6, 1.0, 1e6):
                        for nc in (False, True):
                            d = np.array([0.0, 2.0, rhs3]) * b / a
                            r = ConstrainedSR3(constraint_lhs=c3, constraint_rhs=d, nu=nu,
                                               lam=1e-4 * b ** 2,
                                               normalize_columns=nc).fit(th * a, y * b)
                            states[rhs3][r.status.state] += 1
    assert states[1.0] == Counter({"failed": 120})
    assert states[0.0]["failed"] == 0 and sum(states[0.0].values()) == 120


# ------------------------------------------------------------------ M6-R6
@cap("PDE-08")
def test_m6r6_weak_theta_does_not_depend_on_earlier_fits():
    """num/p14.py: the cache was keyed on rounded nodes but filled from the unrounded nodes
    of whichever window came first (2.6e-16 differences)."""
    import sindy.weak as W
    tp = np.linspace(0, 1, 201)
    x0 = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    u = sum(a * np.exp(-k * k * tp)[:, None] * np.sin(k * x0 + ph)[None, :]
            for a, k, ph in [(1, 1, 0), (0.5, 2, 0.3), (0.2, 3, 1.0)])[..., None]

    def theta(off, toff):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sindy.WeakPDELibrary().weak_rows(u, tp + toff, sindy.Grid(x0 + off))[0]
    try:
        W._unit_weights.cache_clear()
        fresh = theta(3.7, 0.3)
        W._unit_weights.cache_clear()
        theta(0.0, 0.0)
        after = theta(3.7, 0.3)
    finally:
        W._unit_weights.cache_clear()
    assert np.array_equal(fresh, after)


# ------------------------------------------------------------------ M6-R8
def _vdp(n=1500):
    from scipy.integrate import solve_ivp
    t = np.arange(n) * DT
    return solve_ivp(lambda _, x: [x[1], 2 * (1 - x[0] ** 2) * x[1] - x[0]], (0, t[-1]),
                     [2.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-10).y.T


@cap("PR-15")
@pytest.mark.parametrize("kw, name", [({"test_fraction": 0.3}, "test_fraction"),
                                      ({"scheme": "rolling"}, "scheme"),
                                      ({"n_valid_blocks": 3}, "n_valid_blocks")])
def test_m6r8_validation_with_internal_split_options_raises(kw, name):
    x = _vdp(600)
    with pytest.raises(ValueError, match=f"validation=.*{name}"):
        sindy.fit(x[:400], dt=DT, tune=True, validation=x[400:], n_bootstrap=0, **kw)


@cap("PR-15")
def test_m6r8_explicit_split_settings_do_not_record_unused_options():
    x = _vdp(1500)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sindy.fit(x[:1000], dt=DT, tune=True, validation=x[1000:], n_bootstrap=0,
                      budget=20)
    s = m.selection.settings
    assert m.selection.split["kind"] == "explicit" and m.selection.split["test"] == []
    for k in ("valid_fraction", "test_fraction", "scheme", "n_folds", "n_valid_blocks"):
        assert s[k] is None, k
    assert m.selection.as_dict()["settings"]["test_fraction"] is None


# ------------------------------------------------------------------ nit n-3
@cap("PR-10")
def test_m6rn3_context_failure_message_uses_absolute_time():
    t = np.arange(0, 0.5, 0.001)
    x = (0.5 / (1 - t))[:, None]                  # x' = 2x², blows up at t = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cf = sindy.forecasting.forecast(x, horizon=3000, dt=0.001, library=sindy.Polynomial(2),
                            optimizer=sindy.STLSQ(threshold=0.01))
    s = cf.status
    assert not s.ok and 0.99 < s.t_last_valid < 1.01
    tm = float(s.message.split("t=")[1].split()[0])
    assert tm >= s.t_last_valid and tm - s.t_last_valid < 0.01         # absolute, not 0.5
    z = 1.05 ** np.arange(200)[:, None]
    for kind, kw in (("discrete", {}), ("history", {"dt": 0.1})):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cf = sindy.forecasting.forecast(z, horizon=1000, kind=kind, library=sindy.Polynomial(1),
                                optimizer=sindy.STLSQ(threshold=1e-6), **kw)
        s = cf.status
        step = 1.0 if kind == "discrete" else 0.1
        assert not s.ok and "after the context end" in s.message
        tm = float(s.message.split("(t=")[1].split(")")[0])
        assert tm == pytest.approx(s.t_last_valid + step)


@cap("C8")
def test_m6rr_n2_saving_an_unsupported_forecaster_is_an_actionable_error(tmp_path):
    # delay models (HistoryModel) are saved since format version 3; DirectForecaster is not
    import sindy
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal((200, 1)), axis=0) * 0.01
    m = sindy.forecasting.HistoryModel(lags=2).fit(x)
    assert sindy.save(m, tmp_path / "m.json").exists()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = sindy.forecasting.DirectForecaster(horizons=[1, 2], lags=2).fit(x)
    with pytest.raises(NotImplementedError, match="PR-17"):
        sindy.save(d, tmp_path / "d.json")


@pytest.mark.parametrize("kw", [{"valid_fraction": 0.3}, {"n_folds": 5}])
def test_m6rr_n3_validation_rejects_unused_split_options(kw):
    import sindy
    t = np.linspace(0, 10, 501)
    x = np.c_[np.cos(t), -np.sin(t)]
    with pytest.raises(ValueError, match="would be ignored"):
        sindy.fit(x, t=t, tune=True, validation={"x": x, "t": t}, **kw)
