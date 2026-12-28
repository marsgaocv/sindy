"""M6.5b adapter (sindy-bench/adapters/m65b_stability.py; plan docs/plans/M6.5.md §M6.5b):
history length is genuinely tuned (b2), the direct and recursive arms get matched budgets (b3),
and no selector or forecast reads clean or future test data."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
sys.path.insert(0, str(ROOT / "sindy-bench" / "adapters"))
import m65b_stability as A  # noqa: E402
from sindy_bench import evaluate  # noqa: E402

from sindy import select as sel  # noqa: E402

cap = pytest.mark.cap
DT = 0.01


def _oscillator_x(n, x0=(1.0, 0.3), dt=DT):
    """Damped linear oscillator observed in x only: an exact 2-delay linear recursion."""
    from scipy.linalg import expm
    a = expm(np.array([[-0.1, 2.0], [-2.0, -0.1]]) * dt)
    x = np.empty((n, 2))
    x[0] = x0
    for k in range(n - 1):
        x[k + 1] = a @ x[k]
    return x[:, :1]


def _b3(kind, xtr, xva, lags=(1, 2, 4, 8), degrees=(1, 2), n_thr=3, V=(1, 10, 50), dt=DT):
    V = list(V)
    lmax = max(lags)
    grid, _ = A.config_grid(xtr, list(lags), list(degrees), n_thr, max(V))
    org = A.valid_origins(xva.shape[0], lmax, max(V), 10)
    scale = np.maximum(xtr.std(axis=0), 1e-8)
    bound = 1e3 * float(np.max(np.abs(xtr)))
    return grid, A.b3_select(kind, xtr, xva, dt, grid, V, org, scale, bound)


def _ht(y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sel.tune_context(y, kind="history", dt=DT, u=None, lags=None, library=None,
                                optimizer=None, differentiation=None, fit_kw={})


# ------------------------------------------------------------------ b2: L genuinely tuned
@cap("PR-10")
def test_oscillator_x_only_chooses_at_least_two_lags_recursive_arm():
    xtr, xva = _oscillator_x(500), _oscillator_x(500, x0=(-0.7, 0.9))
    grid, (ch, table, info) = _b3("R3", xtr, xva)
    assert {c["lags"] for c in grid} == {1, 2, 4, 8}          # L is a searched axis
    assert grid[ch]["lags"] >= 2
    assert grid[ch]["lags"] != 4                               # differs from DEFAULT_LAGS
    l1 = [r["rollout"] for r, c in zip(table, grid) if c["lags"] == 1]
    assert min(l1) > table[ch]["rollout"] + 1e-6               # L = 1 cannot represent it


@cap("PR-10")
@pytest.mark.slow
def test_tune_context_records_and_tunes_history_length():
    from sindy.forecasting import DEFAULT_LAGS
    m, rep, msg = _ht(_oscillator_x(600))
    assert not msg and rep.settings["lags"] == [1, 2, 4, 8]
    assert rep.settings["lags_chosen"] == m.lags >= 2
    assert m.lags != DEFAULT_LAGS                              # constructed: best L is 2


@cap("PR-10")
def test_constructed_case_chosen_l_differs_from_default_recursive_arm():
    """Three undamped sinusoids obey an exact linear recursion of order 6: L = 4 (the default)
    cannot represent it, L = 8 can."""
    from sindy.forecasting import DEFAULT_LAGS

    def sig(n, ph):
        k = np.arange(n) * 0.1
        return (np.sin(1.0 * k + ph) + 0.8 * np.sin(2.3 * k + 2 * ph)
                + 0.6 * np.sin(3.7 * k + 3 * ph))[:, None]
    grid, (ch, table, _) = _b3("R3", sig(400, 0.0), sig(400, 1.0), degrees=(1,), dt=0.1)
    assert grid[ch]["lags"] == 8 != DEFAULT_LAGS
    best4 = min(r["rollout"] for r, c in zip(table, grid) if c["lags"] == 4)
    assert best4 > 10 * table[ch]["rollout"] + 1e-6


# ------------------------------------------------------------------ b3: matched budgets
@cap("PR-11")
def test_direct_and_recursive_have_equal_candidate_counts_and_counted_fits():
    xtr, xva = _oscillator_x(500), _oscillator_x(500, x0=(-0.7, 0.9))
    V = (1, 10, 50)
    g_r, (_, t_r, i_r) = _b3("R3", xtr, xva, V=V)
    g_d, (_, t_d, i_d) = _b3("D3", xtr, xva, V=V)
    assert g_r == g_d                                          # one shared configuration grid
    assert i_r["n_candidates"] == i_d["n_candidates"] == len(g_r) == len(t_r) == len(t_d)
    assert i_r["n_model_fits"] == i_d["n_model_fits"] == len(g_r)
    assert i_r["n_regressions"] == len(g_r)
    assert i_d["n_regressions"] == len(g_r) * len(V)


def test_infeasible_configuration_is_dropped_for_both_arms():
    x = _oscillator_x(120)
    grid, skipped = A.config_grid(x, [1, 8], [1, 2], 3, 100)
    # 120 - 8 - 100 + 1 = 13 windows < 2 P for L = 8: skipped for both arms
    assert [8, 1] in skipped and [8, 2] in skipped
    assert all(c["lags"] == 1 for c in grid)


def test_criterion_charges_failures_from_first_bad_step():
    truth = np.zeros((2, 3, 1))
    pred = np.zeros((2, 3, 1))
    pred[0, 1, 0] = np.nan                                     # fails at the 2nd horizon
    mean, by_h, nf = A.criterion(pred, truth, np.ones(1), 1e3)
    assert by_h == [0.0, 5.0, 5.0] and nf == 1
    pred[1, 0, 0] = 2e3                                        # out of bound at the 1st
    _, by_h, nf = A.criterion(pred, truth, np.ones(1), 1e3)
    assert by_h == [5.0, 10.0, 10.0] and nf == 2


# ------------------------------------------------------------------ isolation
def _prepare(tmp, system, preset, noise=0.01):
    p = {"observed_test": True, "system": {"n_test": 4, "n_steps": 600, "noise": noise},
         "method": {"m65b": {
             "integrator": {"method": "LSODA", "rtol": 1e-8, "atol": 1e-8}, "grid": 10,
             "horizon_steps": 100, "horizons": [1, 10, 100], "short_horizons": [10, 25],
             "long_horizons": [50, 100], "b3_full_systems": [],
             "b3": {"lags": [1, 2], "degrees": [1], "n_thresholds": 2, "ar_orders": [1, 2],
                    "n_origins": 5},
             **({"family": "state", "observed": "all"} if preset == "full" else
                {"family": "history", "observed": [0]})}}}
    case = {"system": system, "task": "forecasting", "seed": 9303, "params": p,
            "dtype": "float64"}
    return evaluate.prepare(case, tmp)


def _outputs(prep):
    A.run_case({"spec": prep["spec"]})
    o = np.load(prep["spec"]["output_path"])
    meta = json.loads(str(o["m65b_json"]))
    arrays = {k: o[k] for k in o.files if k != "m65b_json"}
    picks = {k: {kk: v.get(kk) for kk in ("chosen", "lags", "degree", "threshold", "order")}
             for k, v in meta["arms"].items() if not k.startswith("_")}
    errors = {k: v.get("error") for k, v in meta["arms"].items() if isinstance(v, dict)}
    return arrays, picks, errors


@cap("PR-06")
@pytest.mark.slow
@pytest.mark.parametrize("system,preset", [("oscillator", "partial"), ("van_der_pol", "full")])
def test_poisoned_clean_and_future_test_data_change_nothing(tmp_path, system, preset):
    prep = _prepare(tmp_path, system, preset)
    a0, p0, e0 = _outputs(prep)
    assert not any(e0.values()), e0
    qp = Path(prep["spec"]["query_path"])
    q = dict(np.load(qp))
    T = q["obs_forecast"].shape[1]
    last = max(A.origins(T, 100))
    # clean states: not written since M6.5c under observed_test (and never read)
    assert "x_query" not in q and "x0" not in q
    q["x_query"] = np.full((1, 1), np.nan)                     # planted garbage: never read
    q["x0"] = np.full((1, 1), 1e6)
    q["obs_forecast"][:, last + 1:] = np.nan                   # test futures: never read
    np.savez(qp, **q)
    a1, p1, _ = _outputs(prep)
    assert p1 == p0                                            # identical picks
    assert a1.keys() == a0.keys()
    for k in a0:
        assert np.array_equal(a0[k], a1[k], equal_nan=True), k  # identical forecasts
    # and the evaluator truth never reaches the adapter: the input has no evaluator fields
    assert "clean_test" not in json.dumps(prep["spec"])


# ------------------------------------------------------------------ protocols
@pytest.mark.parametrize("name,n_cases", [("m65b-stability-draft-v0", 24),
                                          ("m65b-stability-v1", 270)])
def test_protocols_expand_to_the_planned_development_grid(name, n_cases):
    import yaml
    sys.path.insert(0, str(ROOT))
    from harness.runs import expand_cases
    p = yaml.safe_load((ROOT / "experiments" / f"{name}.yaml").read_text())
    assert p["purpose"] == "development" and max(p["seeds"]) < 10000
    cases = expand_cases(p)
    assert len(cases) == n_cases
    views = {(c["system"], c["grid"]["preset"]) for c in cases}
    assert views == {("lorenz", "full"), ("rossler", "full"), ("van_der_pol", "full"),
                     ("lorenz", "partial"), ("rossler", "partial"), ("oscillator", "partial")}
    m = cases[0]["params"]["method"]["m65b"]
    assert m["short_horizons"] == [10, 25, 50] and m["long_horizons"] == [100, 250, 500]
    assert m["b3"]["lags"] == [1, 2, 4, 8] and m["b3"]["degrees"] == [1, 2]
    assert m["b3"]["n_thresholds"] == 6 and m["b3"]["ar_orders"] == [1, 2, 4, 8, 16, 32]
