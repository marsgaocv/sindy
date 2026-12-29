"""M6.5c small forecasting items: absolute-time digits in context status messages (M6
re-review n-13) and n_bootstrap for context tuning (docs/plans/M6.5.md §M6.5c)."""
import warnings

import numpy as np
import pytest


# ------------------------------------------------------------------ n-13
@pytest.mark.cap("PR-10")
def test_n13_absolute_time_message_has_enough_digits():
    """A context that starts at t0 = 100: the state message must not round 100.999.. to 101."""
    import sindy
    t = np.arange(0, 0.5, 0.001)
    x = (0.5 / (1 - t))[:, None]                  # x' = 2x², blows up at t = 1 (here 101)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cf = sindy.forecasting.forecast(x, horizon=3000, t=t + 100.0, library=sindy.Polynomial(2),
                            optimizer=sindy.STLSQ(threshold=0.01))
    s = cf.status
    assert not s.ok and 100.99 < s.t_last_valid < 101.01
    tm = float(s.message.split("t=")[1].split()[0])
    assert s.t_last_valid <= tm < 101.0, (s.message, s.t_last_valid)       # .6g gave 101
    assert "t=101 " not in s.message                # the .6g rendering of 100.999997
    z = 1.05 ** np.arange(200)[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cf = sindy.forecasting.forecast(z, horizon=1000, kind="history", t=1000.0 + 0.1 * np.arange(200),
                            library=sindy.Polynomial(1), optimizer=sindy.STLSQ(threshold=1e-6))
    s = cf.status
    tm = float(s.message.split("(t=")[1].split(")")[0])
    assert tm == pytest.approx(s.t_last_valid + 0.1, abs=1e-9)


# ------------------------------------------------------------------ context n_bootstrap
@pytest.mark.cap("PR-10")
def test_context_tuning_n_bootstrap_default_identical_and_zero_skips_refits():
    import sindy
    t = np.arange(0, 20, 0.01)
    x = np.c_[np.cos(t), -np.sin(t)] + 0.01 * np.random.default_rng(0).normal(size=(t.size, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sindy.forecasting.forecast(x, horizon=50, dt=0.01, tune=True)
        b = sindy.forecasting.forecast(x, horizon=50, dt=0.01, tune=True, n_bootstrap=8)
        z = sindy.forecasting.forecast(x, horizon=50, dt=0.01, tune=True, n_bootstrap=0)
    assert a.selection.settings["n_bootstrap"] == 8 and a.selection.n_fits == b.selection.n_fits
    assert np.array_equal(a.states, b.states)
    assert z.selection.settings["n_bootstrap"] == 0
    assert z.selection.n_fits < a.selection.n_fits
    assert z.selection.chosen == a.selection.chosen        # rollout criterion: no stability use
    assert np.array_equal(a.states, z.states)


@pytest.mark.parametrize("kind, kw", [("discrete", {"tune": True}),
                                      ("history", {"tune": True, "dt": 0.01}),
                                      ("state", {"dt": 0.01})])
def test_context_n_bootstrap_refused_where_it_has_no_effect(kind, kw):
    import sindy
    x = np.c_[np.cos(np.arange(0, 5, 0.01)), np.sin(np.arange(0, 5, 0.01))]
    with pytest.raises(ValueError, match="n_bootstrap applies to context tuning"):
        sindy.forecasting.forecast(x, horizon=10, kind=kind, n_bootstrap=0, **kw)
