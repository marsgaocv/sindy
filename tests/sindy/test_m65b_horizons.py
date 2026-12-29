"""M6.5b production change (docs/plans/M6.5.md §M6.5b): the optional `horizons=` passthrough of
sindy.select.tune_context. None (the default) must reproduce the previous behaviour bitwise;
explicit horizons change only the validation rollout horizons."""
import json
import warnings

import numpy as np
import pytest

from sindy import select as sel

cap = pytest.mark.cap
DT = 0.01


def _oscillator(n=600, dt=DT, noise=0.01):
    from scipy.linalg import expm
    a = expm(np.array([[-0.1, 2.0], [-2.0, -0.1]]) * dt)
    x = np.empty((n, 2))
    x[0] = [1.0, 0.3]
    for k in range(n - 1):
        x[k + 1] = a @ x[k]
    return x + noise * np.random.default_rng(1).standard_normal(x.shape)


def _run(y, kind, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sel.tune_context(y, kind=kind, dt=DT, u=None, lags=None, library=None,
                                optimizer=None, differentiation=None, fit_kw={}, **kw)


def _fingerprint(m, rep):
    d = rep.as_dict()
    d.pop("wall_time", None)
    return np.asarray(m.coefficients()).tobytes(), json.dumps(d, sort_keys=True, default=str)


@cap("PR-10", "PR-15")
@pytest.mark.parametrize("kind", [pytest.param("history", marks=pytest.mark.slow), "discrete",
                                  pytest.param("state", marks=pytest.mark.slow)])
def test_default_horizons_reproduce_previous_behaviour_bitwise(kind):
    x = _oscillator(n=300)
    y = x[:, :1] if kind == "history" else x
    m0, r0, msg0 = _run(y, kind)
    m1, r1, msg1 = _run(y, kind, horizons=None)
    m2, r2, msg2 = _run(y, kind, horizons=sel.DEFAULT_HORIZONS)
    assert msg0 == msg1 == msg2
    assert _fingerprint(m0, r0) == _fingerprint(m1, r1) == _fingerprint(m2, r2)
    assert r0.chosen == r1.chosen == r2.chosen
    if kind == "history":
        assert r0.settings["lags_chosen"] == m0.lags == m1.lags


@cap("PR-10", "PR-15")
@pytest.mark.slow
def test_explicit_horizons_are_used_and_keep_the_pool():
    y = _oscillator(n=1200)[:, :1]
    m0, r0, _ = _run(y, "history")
    m1, r1, _ = _run(y, "history", horizons=(5, 100))
    assert r0.settings["horizons_used"] == list(sel.DEFAULT_HORIZONS)
    assert r1.settings["horizons_used"] == [5, 100]
    assert r0.pool == r1.pool                                 # same candidates, new criterion
    assert all(len(r["rollout_by_horizon"]) == 2 for r in r1.table if "rollout_by_horizon" in r)
    # horizons beyond the validation block are reduced (as for the default)
    _, r2, _ = _run(y, "history", horizons=(10, 100, 5000))
    assert 5000 not in r2.settings["horizons_used"]
    assert any("reduced" in w for w in r2.warnings)


@cap("PR-15")
@pytest.mark.slow
def test_state_kind_passes_horizons_to_tune():
    x = _oscillator(n=1200)
    _, rep, _ = _run(x, "state", horizons=(20, 40))
    assert rep.settings["horizons"] == [20, 40]


@pytest.mark.parametrize("bad", [(), (0, 10), (-1,), (2.5,)])
def test_invalid_horizons_rejected(bad):
    with pytest.raises(ValueError, match="horizons"):
        _run(_oscillator()[:, :1], "history", horizons=bad)
