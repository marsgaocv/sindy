"""SINDy-Bench panel v1 machinery: library roles and representability (sindy_bench/panel.py), the
evaluator's opt-in panel transforms and bench-v1 metrics (evaluate.py, bench.py), the candidate
adapter's M7 options (fit_data, select) with an unchanged default path, and the frozen analysis
(sindy-bench/tools/bench_analysis.py) on synthetic records."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "sindy-bench"), str(ROOT / "sindy-bench" / "tools")]
import bench_analysis as BA  # noqa: E402
from sindy_bench import bench, evaluate, panel, systems  # noqa: E402

import sindy  # noqa: E402

_s = importlib.util.spec_from_file_location("cand_m7", ROOT / "sindy-bench/adapters/sindy_candidate_v2.py")
CAND = importlib.util.module_from_spec(_s)
_s.loader.exec_module(CAND)

METHOD = {"optimizer": {"type": "stlsq", "threshold": 0.1, "alpha": 0.05, "max_iter": 20},
          "differentiation": {"type": "finite_difference", "order": 2}}


def _prep(tmp_path, system="oscillator", task="forecasting", panel_=None, method=None,
          sysp=None, seed=9401):
    params = {"method": {**METHOD, **(method or {})}, "system": {"n_test": 4, "noise": 0.01,
                                                                 **(sysp or {})}}
    if panel_ is not None:
        params["panel"] = panel_
    return evaluate.prepare({"system": system, "task": task, "seed": seed, "params": params},
                            tmp_path)


# ------------------------------------------------------------------ panel tables
def test_library_roles_follow_the_declared_rule():
    assert panel.library("lorenz", "correct")["degree"] == 2
    assert panel.library("lorenz", "missing")["degree"] == 1
    assert panel.library("duffing", "correct")["degree"] == 3
    assert panel.library("pendulum", "missing") == {"type": "polynomial", "include_bias": True,
                                                    "degree": 2}
    with pytest.raises(ValueError):
        panel.library("oscillator", "missing")
    for name, libs in panel.LIBRARIES.items():
        truth = systems.truth_for(name)
        truths = truth if isinstance(truth, list) else [truth]
        assert all(panel.representable(name, libs["correct"], t) for t in truths), name
        if libs["missing"] is not None:
            assert not all(panel.representable(name, libs["missing"], t) for t in truths), name


def test_protocols_without_panel_are_unchanged(tmp_path):
    prep = _prep(tmp_path, method={"library": {"type": "polynomial", "degree": 2}})
    assert "bench" not in prep["spec"]
    o = np.load(tmp_path / "fit.npz")
    assert o["x_train"].shape == (1, 1000, 2) and o["t"].size == 1000


def test_panel_transforms_change_training_data_only(tmp_path):
    full = _prep(tmp_path / "a", panel_={"library": "correct"})
    coarse = _prep(tmp_path / "b", panel_={"library": "correct", "train_stride": 4})
    short = _prep(tmp_path / "c", panel_={"library": "correct", "train_fraction": 0.25})
    fa, fb, fc = (np.load(tmp_path / d / "fit.npz") for d in "abc")
    assert np.array_equal(fb["x_train"], fa["x_train"][:, ::4])
    assert np.array_equal(fb["t"], fa["t"][::4]) and fb["t"][-1] == fa["t"][-4]
    assert np.array_equal(fc["x_valid"], fa["x_valid"][:, :250])
    for d in "bc":                                # query and evaluator targets unchanged
        q, q0 = np.load(tmp_path / d / "query.npz"), np.load(tmp_path / "a" / "query.npz")
        assert all(np.array_equal(q[k], q0[k]) for k in q0.files)
    assert full["spec"]["data_hash"] == coarse["spec"]["data_hash"] == short["spec"]["data_hash"]
    assert coarse["spec"]["method"]["library"] == panel.library("oscillator", "correct")


@pytest.mark.standard
def test_pde_space_stride(tmp_path):
    case = {"system": "kdv", "task": "discovery", "seed": 9401,
            "params": {"panel": {"library": "missing", "space_stride": 2},
                       "method": {**METHOD, "form": "strong"}}}
    prep = evaluate.prepare(case, tmp_path)
    f = np.load(tmp_path / "fit.npz")
    assert f["x_train"].shape[2] == 64 and f["grid_0"].size == 64
    assert prep["evaluator"]["dx_test"].shape[2] == 64
    assert prep["spec"]["method"]["library"]["derivative_order"] == 2


# ------------------------------------------------------------------ bench-v1 metrics
def test_bench_forecast_charges_failures_and_reports_completed_separately():
    t = np.arange(11) * 0.1
    true = np.zeros((2, 11, 1))
    pred = true.copy()
    pred[0, 1:, 0] = 0.1
    pred[1, 6:, 0] = np.nan                        # fails from sample 6 on
    r = bench.forecast(pred, true, t, np.array([1.0]))
    assert r["failure_rate"] == 0.5 and r["n_completed"] == 1
    assert r["completed_nrmse_h1"] == pytest.approx(0.1)
    # trajectory 1: 5 zero errors then 5 charged CAP -> sqrt(mean) = CAP/sqrt(2)
    assert r["nrmse_h1"] == pytest.approx((0.1 + bench.CAP / np.sqrt(2)) / 2)
    assert r["vpt"] == [1.0, pytest.approx(0.6)] and r["vpt_censored_frac"] == 0.5
    bad = bench.forecast(np.zeros((2, 5, 1)), true, t, np.array([1.0]))
    assert bad["failure_rate"] == 1.0 and bad["score"] == bench.CAP


def test_bench_support_splits_coefficient_error():
    truth = {(0, (1,)): -2.0}
    est = {(0, (1,)): -1.0, (0, (0,)): 0.5}
    m = bench.support(est, truth)
    assert m["coef_err_true_rel"] == pytest.approx(0.5)
    assert m["coef_err_false_abs"] == pytest.approx(0.5)
    assert m["support_precision"] == 0.5 and m["empty_support"] == 0.0
    assert bench.support({}, truth)["empty_support"] == 1.0


# ------------------------------------------------------------------ candidate adapter
def test_default_path_unchanged_and_never_tunes(tmp_path, monkeypatch):
    prep = _prep(tmp_path, panel_={"library": "correct"})

    def no_tune(*a, **k):
        raise AssertionError("the default path must not call sindy.fit(tune=True)")
    monkeypatch.setattr(CAND.sindy, "fit", no_tune)
    CAND.run_case({"spec": prep["spec"]})
    o = np.load(prep["spec"]["output_path"])
    f = np.load(tmp_path / "fit.npz")
    ref = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.1, alpha=0.05, max_iter=20),
                      sindy.FiniteDifference(order=2)).fit(f["x_train"][0].astype(np.float64),
                                                           dt=float(f["t"][1] - f["t"][0]))
    assert np.array_equal(o["coef"], np.asarray(ref.coefficients()))
    assert "pool_coef" not in o.files


def test_fit_data_train_plus_valid(tmp_path):
    prep = _prep(tmp_path, panel_={"library": "correct"}, method={"fit_data": "train+valid"})
    CAND.run_case({"spec": prep["spec"]})
    f = np.load(tmp_path / "fit.npz")
    ref = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.1, alpha=0.05, max_iter=20),
                      sindy.FiniteDifference(order=2)).fit(
        [f["x_train"][0], f["x_valid"][0]], dt=float(f["t"][1] - f["t"][0]))
    assert np.array_equal(np.load(prep["spec"]["output_path"])["coef"],
                          np.asarray(ref.coefficients()))


def test_select_kwargs_registered_search_space():
    m = {"library": {"type": "polynomial", "degree": 3}}
    kw = CAND.select_kwargs({}, m, "forecasting")
    assert kw == {"objective": "forecasting", "refit": True, "degrees": [3]}
    assert CAND.select_kwargs({"degrees": "package"}, m, "discovery") == {
        "objective": "discovery", "refit": True}
    assert "degrees" not in CAND.select_kwargs({}, {"library": {"type": "polynomial+fourier"}},
                                               "discovery")
    with pytest.raises(ValueError):
        CAND.select_kwargs({"lags": [1]}, m, "discovery")


@pytest.mark.standard
def test_selected_setting_saves_pool_for_the_oracle(tmp_path):
    prep = _prep(tmp_path, task="discovery", panel_={"library": "correct"},
                 method={"select": {"n_bootstrap": 0}})
    res = CAND.run_case({"spec": prep["spec"]})
    sel = res["extra"]["selection"]
    assert sel["objective"] == "discovery" and sel["pool_saved"]
    assert sel["chosen_config"]["library"]["degree"] == 2      # degree fixed by the case
    sc = evaluate.score(prep, {"status": "completed"})
    orc = sc["bench"]["oracle"]
    assert orc["pool_n"] == sel["n_pool"] and orc["oracle_support_f1"] >= \
        orc["chosen_pool_support_f1"]


@pytest.mark.standard
def test_selected_setting_refuses_maps_and_pdes(tmp_path):
    prep = _prep(tmp_path / "m", system="henon", panel_={"library": "correct"},
                 method={"select": {}}, sysp={"n_test": 2})
    with pytest.raises(NotImplementedError):
        CAND.run_case({"spec": prep["spec"]})
    case = {"system": "kdv", "task": "discovery", "seed": 9401,
            "params": {"panel": {"library": "correct"},
                       "method": {**METHOD, "form": "strong", "select": {}}}}
    prep = evaluate.prepare(case, tmp_path / "p")
    with pytest.raises(NotImplementedError):
        CAND.run_case({"spec": prep["spec"]})


# ------------------------------------------------------------------ analysis
def _row(system, family, cond="core-correct", task="discovery", sel="supported"):
    return {"record": "case", "case_id": f"{system}/{task}/{cond}/noise=0", "system": system,
            "family": family, "condition": cond, "task": task, "noise": 0.0,
            "truth": {"status": "available"},
            "support": {"default": "supported", "selected": sel},
            "protocols": {k: {"case_ids": {str(s): f"{k}:{system}:{task}:{s}" for s in (1, 2)}}
                          for k in ("default", "selected")}}


def _rec(status, f1=None):
    m = {} if f1 is None else {"bench": {"support_f1": f1, "support_precision": f1,
                                         "support_recall": f1, "exact_recovery": float(f1 == 1),
                                         "coef_err_true_rel": 0.1, "coef_err_false_abs": 0.0,
                                         "n_active": 3.0, "coef_finite": 1.0}}
    return {"status": status, "metrics": m}


def test_analysis_charges_failures_and_weights_families_equally():
    cat = [_row("a", "F1"), _row("b", "F1"), _row("c", "F2", sel="unsupported: x")]
    recs = {"default": {}, "selected": {}}
    for s in (1, 2):
        recs["default"].update({f"default:a:discovery:{s}": _rec("completed", 1.0),
                                f"default:b:discovery:{s}": _rec("completed", 0.5),
                                f"default:c:discovery:{s}": _rec("completed", 0.0)})
        recs["selected"].update({f"selected:a:discovery:{s}": _rec("failed"),
                                 f"selected:b:discovery:{s}": _rec("completed", 0.5),
                                 f"selected:c:discovery:{s}": _rec("unsupported")})
    insts = list(BA.instances(cat, recs))
    out = BA.outcome_table(insts)
    assert out["selected"]["a"]["failed"] == 2 and out["selected"]["a"]["case_failure_rate"] == 1
    assert out["selected"]["c"]["unsupported"] == 2 and out["selected"]["c"]["eligible"] == 0
    agg = BA.aggregate([i for i in insts if i["setting"] == "default"], "support_f1")
    assert agg["family"] == {"F1": 0.75, "F2": 0.0} and agg["panel"] == 0.375
    agg = BA.aggregate([i for i in insts if i["setting"] == "selected"], "support_f1")
    assert agg["system"]["a"] == 0.0 and "c" not in agg["system"]      # charged / not eligible
    p = BA.paired(insts, "support_f1", "selected", "default", {"task": "discovery"})
    assert p["n"] == 4 and p["estimate"] == pytest.approx(-0.5)     # a: -1, b: 0 -> F1 mean
    recs["default"]["default:c:discovery:1"] = _rec("unsupported")    # undeclared -> failed
    insts = list(BA.instances(cat, recs))
    assert BA.outcome_table(insts)["default"]["c"]["failed"] == 1
    assert BA.holm([0.01, 0.04]) == [0.02, 0.04]
    assert BA.bh([0.01, 0.04]) == [0.02, 0.04]


def test_analysis_marks_missing_records_pending():
    cat = [_row("a", "F1")]
    insts = list(BA.instances(cat, {"default": {}}))
    assert {i["class"] for i in insts} == {"pending"}
    assert BA.aggregate(insts, "support_f1")["panel"] is None
    assert json.dumps(BA.analyse(cat, {"default": {}}), default=float)
