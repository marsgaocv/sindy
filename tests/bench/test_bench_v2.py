"""SINDy-Bench protocol v2 (docs/bench/SINDY_BENCH_PROTOCOL_v2.md): reference forecast scale
(M7-R6, sindy_bench/refscale.py), bench-v2 forecast events (M7-R15, sindy_bench/bench2.py), the v2
evaluator on top of the unchanged v1 evaluator (evaluate_v2.py), the rescoring path
(sindy-bench/tools/rescore.py), analysis v2 (M7-R18, bench_analysis_v2.py) and the draft v2
protocols (protocols_v2.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "sindy-bench"), str(ROOT / "sindy-bench" / "tools")]
import bench_analysis as BA  # noqa: E402
import bench_analysis_v2 as BA2  # noqa: E402
import protocols_v2  # noqa: E402
import rescore  # noqa: E402
from harness import runs  # noqa: E402
from sindy_bench import bench, bench2, evaluate, evaluate_v2, refscale, systems  # noqa: E402

sys.path.insert(0, str(ROOT / "tests" / "bench"))
import _numerics  # noqa: E402

REFERENCE_NUMERICS = _numerics.is_reference()

METHOD = {"optimizer": {"type": "stlsq", "threshold": 0.1, "alpha": 0.05, "max_iter": 20},
          "differentiation": {"type": "finite_difference", "order": 2}}


# ------------------------------------------------------------------ reference scale (R6)
# Cross-platform criterion for the chaotic reference scales (research/m8d/CI_NUMERICS_DIAGNOSIS.md):
# another libm re-draws part of the 256 chaotic reference trajectories, so the scale is a new Monte
# Carlo estimate of the same attractor statistic; tolerance 4 bootstrap standard errors (Henon:
# SE 1.30e-3 relative, 2000 resamples of the reference trajectories; observed 2.1e-4 on glibc 2.43).
# Non-chaotic scales keep rtol 1e-12. Bitwise reproduction stays required on the reference host.
CHAOTIC_SCALE_RTOL = {"henon": 4 * 1.30e-3}


def test_reference_scale_table_reproduces_and_covers_the_catalog(record_property):
    tab = refscale.load_table()
    assert tab["ref_seed"] == refscale.REF_SEED == 9999
    assert tab["ref_splits"] == list(refscale.REF_SPLITS)
    for system, ov in refscale.catalog_keys(ROOT / "research/bench/case_catalog_v1.jsonl"):
        assert refscale.key(system, ov) in tab["entries"], (system, ov)
    for system, ov in (("oscillator", {}), ("henon", {}), ("oscillator", {"damping": 0.0})):
        got = refscale.compute(system, ov)
        ref = np.asarray(tab["entries"][refscale.key(system, ov)]["scale"])
        rtol = 1e-12
        if not REFERENCE_NUMERICS and system in CHAOTIC_SCALE_RTOL:
            record_property("numerics", "cross-platform")
            rtol = CHAOTIC_SCALE_RTOL[system]
        np.testing.assert_allclose(got, ref, rtol=rtol, atol=0)


@pytest.mark.slow
def test_chaotic_scale_tolerance_is_four_bootstrap_standard_errors():
    """Recomputes the Henon standard error behind CHAOTIC_SCALE_RTOL from the reference ensemble."""
    p = {**systems.REGISTRY["henon"].defaults}
    p.update(n_train=refscale.REF_SPLITS[0], n_valid=refscale.REF_SPLITS[1],
             n_test=refscale.REF_SPLITS[2])
    d = systems.REGISTRY["henon"].generate(p, refscale.REF_SEED)
    x = np.concatenate([d["x_train"], d["x_valid"], d["x_test"]])
    rng = np.random.default_rng(1)
    boot = np.array([systems.channel_scale(x[rng.integers(0, len(x), len(x))])
                     for _ in range(2000)])
    se = (boot.std(axis=0) / systems.channel_scale(x)).max()
    assert 0.9 * 1.30e-3 <= se <= 1.1 * 1.30e-3
    assert CHAOTIC_SCALE_RTOL["henon"] == pytest.approx(4 * 1.30e-3)


def test_reference_scale_is_seed_noise_and_split_independent():
    k = refscale.key("lorenz", {})
    assert refscale.key("lorenz", {"noise": 0.1, "n_test": 4, "n_train": 2}) == k
    assert refscale.key("lorenz", {"rho": 35.0}) != k
    s, src = refscale.reference_scale("lorenz", {"n_test": 4, "noise": 0.05})
    assert src == "table"
    # attractor-level std: not the one-lobe training std of seeds 7001 / 7003 (M7-R6)
    assert np.all(s > 7.5) and np.all(s < 9.5)
    with pytest.raises(ValueError, match="ODE and map"):
        refscale.compute("kdv")


def test_reference_seed_is_never_a_case_seed():
    for f in sorted((ROOT / "experiments").glob("*.yaml")):
        p = yaml.safe_load(f.read_text())
        if isinstance(p, dict) and "seeds" in p:
            assert refscale.REF_SEED not in p["seeds"], f.name
            assert all(s < 10000 for s in p["seeds"] if p.get("purpose") == "development")


# ------------------------------------------------------------------ bench-v2 forecast (R15)
def _traj(B=3, T=51, D=2, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.standard_normal((B, T, D))
    return true, true + 0.01 * rng.standard_normal((B, T, D)), np.linspace(0, 5, T)


def test_bench2_forecast_equals_bench_v1_at_the_same_scale():
    true, pred, t = _traj()
    s = np.array([1.0, 2.0])
    v1 = bench.forecast(pred, true, t, s)
    v2 = bench2.forecast(pred, true, t, s, scale_v1=[3.0, 4.0])
    for k, v in v1.items():
        if k == "failure_rate":
            assert v2["forecast_nonfinite_rate"] == v
        elif k == "divergence_rate":
            assert v2["forecast_nonfinite_rate"] + v2["forecast_cap_rate"] == v
            assert "divergence_rate" not in v2
        else:
            assert v2[k] == v, k
    assert v2["scale"] == [1.0, 2.0] and v2["scale_v1"] == [3.0, 4.0]


def test_bench2_separates_nonfinite_from_cap_exceedance():
    true, pred, t = _traj(B=4)
    pred = pred.copy()
    pred[0, 20:] = np.nan                       # blow-up: non-finite
    pred[1, 30] += 50.0                         # finite, error > CAP at one sample
    pred[2, 10] += 50.0
    pred[2, 40] = np.inf                        # both: counted once, as non-finite
    v2 = bench2.forecast(pred, true, t, np.ones(2), np.ones(2))
    assert v2["forecast_nonfinite_rate"] == 0.5 and v2["n_nonfinite"] == 2
    assert v2["forecast_cap_rate"] == 0.25 and v2["n_cap"] == 1
    assert bench.forecast(pred, true, t, np.ones(2))["divergence_rate"] == 0.75
    bad = bench2.forecast(pred[:, :-1], true, t, np.ones(2), np.ones(2))   # shape mismatch
    assert bad["forecast_nonfinite_rate"] == 1.0 and bad["forecast_cap_rate"] == 0.0


def test_lorenz_one_lobe_seed_scale_effect():
    """Seed 7001's training scale is 3-4x below the reference scale: the same forecast error
    gives a 3-4x larger bench-v1 nRMSE than bench-v2 (review M7-R6 numbers)."""
    d = systems.generate("lorenz", 7001, {"n_test": 4}, cache=True)
    ref, _ = refscale.reference_scale("lorenz", {"n_test": 4})
    ratio = ref / d["scale"]
    assert np.all(ratio > 2.5) and np.all(ratio < 5.0)


# ------------------------------------------------------------------ v2 evaluator
def _v2_case(seed=9901, isolation=True, task="forecasting", system="oscillator"):
    return {"system": system, "task": task, "seed": seed, "case_id": f"{system}/s{seed}",
            "params": {"generator_cache": True, "method": METHOD,
                       "system": {"n_test": 4, "noise": 0.01}, "panel": {"library": "correct"},
                       "bench_v2": {"version": "bench-v2", "worker_isolation": isolation}}}


def _perfect_output(prep, nan_traj=False):
    """Adapter output with the true coefficients, true derivatives and true forecasts."""
    spec, ev, truth = prep["spec"], prep["evaluator"], prep["truth"]
    D = spec["dim"]
    terms = sorted({tm for (_, tm) in truth})
    coef = np.zeros((len(terms), D))
    for (i, tm), c in truth.items():
        coef[terms.index(tm), i] = c
    fc = ev["clean_test"].copy()
    if nan_traj:
        fc[0, 10:] = np.nan
    np.savez(spec["output_path"], coef=coef, terms_json=json.dumps([list(t) for t in terms]),
             deriv_pred=ev["dx_test"], forecast=fc)


def test_v2_prepare_is_the_v1_prepare_plus_evaluator_state(tmp_path):
    case = _v2_case()
    p2 = evaluate_v2.prepare(case, tmp_path / "v2")
    p1 = evaluate.prepare(evaluate_v2.v1_case(case), tmp_path / "v1")
    for f in ("fit.npz", "query.npz"):
        assert rescore._npz_equal(tmp_path / "v2" / f, tmp_path / "v1" / f)
    assert p2["v2"]["data_hash"] == p1["spec"]["data_hash"]
    spec = json.loads((tmp_path / "v2" / "spec.json").read_text())
    assert "data_hash" not in spec and "data_hash" not in p2["spec"]          # isolation
    assert "scale_ref" not in json.dumps(spec) and "bench_v2" in spec
    np.testing.assert_array_equal(p2["evaluator"]["scale"], p1["evaluator"]["scale"])
    np.testing.assert_array_equal(p2["evaluator"]["scale_ref"],
                                  refscale.reference_scale("oscillator", {})[0])
    p3 = evaluate_v2.prepare(_v2_case(isolation=False), tmp_path / "v3")
    assert p3["spec"]["data_hash"] == p1["spec"]["data_hash"]


def test_v2_score_keeps_v1_block_and_adds_bench_v2(tmp_path):
    case = _v2_case()
    prep = evaluate_v2.prepare(case, tmp_path)
    _perfect_output(prep, nan_traj=True)
    out = evaluate_v2.score(prep, {"status": "completed"})
    p1 = evaluate.prepare(evaluate_v2.v1_case(case), tmp_path / "v1")
    p1["spec"]["output_path"] = prep["spec"]["output_path"]
    v1 = evaluate.score(p1, {"status": "completed"})
    assert rescore.same(rescore.jsonable(out["bench"]), rescore.jsonable(v1["bench"]))
    b2 = out["bench_v2"]
    assert b2["bench_scoring_version"] == "bench-v2" and b2["support_f1"] == 1.0
    f = b2["forecast"]
    assert f["forecast_nonfinite_rate"] == 0.5 and f["forecast_cap_rate"] == 0.0
    assert f["scale"] == prep["evaluator"]["scale_ref"].tolist()
    assert f["scale_v1"] == prep["evaluator"]["scale"].tolist()
    assert b2["scale_source"] == "table" and b2["data_hash"] == p1["spec"]["data_hash"]
    assert evaluate_v2.score(prep, {"status": "failed"}).get("bench_v2") is None


def test_rescore_reproduces_v1_and_detects_a_tampered_record(tmp_path):
    case = evaluate_v2.v1_case(_v2_case())
    run = tmp_path / "R-fake"
    adir = run / "work" / "k1" / "artifacts"
    prep = evaluate.prepare(case, adir)
    _perfect_output(prep)
    rec = {"task_key": "k1", "status": "completed", "case": case,
           "metrics": rescore.jsonable(evaluate.score(prep, {"status": "completed"}))}
    out = rescore.rescore_record(rec, run, tmp_path / "scratch")
    ri = out["rescore"]
    assert ri["v1_reproduced"] and ri["inputs_match"] and ri["data_hash_match"] and ri["scored"]
    assert out["metrics"]["bench_v2"]["forecast"]["forecast_nonfinite_rate"] == 0.0
    rec["metrics"]["bench"]["forecast"]["score"] += 1e-15
    bad = rescore.rescore_record(rec, run, tmp_path / "scratch")["rescore"]
    assert not bad["v1_reproduced"] and bad["v1_diff_keys"] == ["bench.forecast.score"]
    failed = rescore.rescore_record({**rec, "status": "timeout"}, run, tmp_path / "s")
    assert failed["rescore"]["scored"] is False and "bench_v2" not in failed["metrics"]


def test_same_is_exact_and_nan_aware():
    assert rescore.same({"a": [1.0, float("nan")]}, {"a": [1.0, float("nan")]})
    assert not rescore.same({"a": 1.0}, {"a": 1.0 + 1e-16 * 4})
    assert not rescore.same({"a": True}, {"a": 1})


# ------------------------------------------------------------------ analysis v2 (R18)
def _row(system="a", family="F", task="forecasting", cond="core-correct"):
    return {"record": "case", "case_id": f"{system}/{task}/{cond}/noise=0", "system": system,
            "family": family, "condition": cond, "task": task, "noise": 0.0,
            "truth": {"status": "available"},
            "support": {"default": "supported", "selected": "supported"},
            "protocols": {k: {"case_ids": {str(s): f"{k}:{system}:{s}" for s in (1, 2)}}
                          for k in ("default", "selected")}}


def _rec2(status="completed", forecast=True, score=0.5, nonfinite=0.0, cap=0.0):
    b = {"support_f1": 1.0, "support_precision": 1.0, "support_recall": 1.0,
         "exact_recovery": 1.0, "coef_err_true_rel": 0.0, "coef_err_false_abs": 0.0,
         "n_active": 3.0, "coef_finite": 1.0}
    if forecast:
        b["forecast"] = {**{f"nrmse_h{h:g}": score for h in bench.HORIZONS}, "score": score,
                         "vpt_mean": 1.0, "forecast_nonfinite_rate": nonfinite,
                         "forecast_cap_rate": cap, "completed_score": score, "n_completed": 2,
                         "vpt_censored_frac": 0.0}
    return {"status": status, "metrics": {"bench_v2": b, "bench": {k: v for k, v in b.items()
                                                                   if k != "forecast"}}}


def test_v2_analysis_charges_a_completed_forecast_case_without_forecast_metrics():
    row = _row()
    cls, disc, fc, done, flags = BA2.classify(row, "default", _rec2(forecast=False))
    assert cls == "failed" and flags == ["missing_forecast"]
    assert fc["score"] == bench.CAP and fc["forecast_failure_rate"] == 1.0
    assert fc["forecast_cap_rate"] == 0.0 and fc["vpt_mean"] == 0.0
    # the v1 classifier counts the same record as completed and drops it from forecast
    # aggregates (M7-R18; v1 stays byte-identical as frozen evidence)
    v1rec = {"status": "completed", "metrics": {"bench": _rec2()["metrics"]["bench"]}}
    assert BA.classify(row, "default", v1rec)[0] == "completed"
    assert BA.classify(row, "default", v1rec)[2] is None
    recs = {"default": {"default:a:1": _rec2(score=0.5), "default:a:2": _rec2(forecast=False)},
            "selected": {"selected:a:1": _rec2(score=0.4), "selected:a:2": _rec2(score=0.4)}}
    insts = list(BA2.instances([row], recs))
    agg = BA2.aggregate([i for i in insts if i["setting"] == "default"], "score")
    assert agg["n"]["a"] == 2 and agg["system"]["a"] == pytest.approx((0.5 + bench.CAP) / 2)
    out = BA2.outcome_table(insts)["default"]["a"]
    assert out["failed"] == 1 and out["flag_missing_forecast"] == 1
    p = BA2.paired(insts, "score", "selected", "default", {"task": "forecasting"})
    assert p["n"] == 2 and p["estimate"] == pytest.approx(((0.4 - 0.5) + (0.4 - bench.CAP)) / 2)
    p = BA2.paired(insts, "forecast_failure_rate", "selected", "default",
                   {"task": "forecasting"})
    assert p["n"] == 2 and p["estimate"] == pytest.approx(-0.5)


def test_v2_analysis_rates_partition_and_flags():
    row = _row()
    c = BA2.classify(row, "default", _rec2(nonfinite=0.5, cap=0.25))
    assert c[0] == "completed" and c[2]["forecast_failure_rate"] == 0.5
    assert c[2]["forecast_cap_rate"] == 0.25
    t = {**_rec2(status="timeout"), "timings": {"host_induced_suspect": True}}
    c = BA2.classify(row, "default", t)
    assert c[0] == "failed" and c[4] == ["host_induced_suspect"]
    assert BA2.classify(row, "default", {"status": "completed", "metrics": {}})[4] == \
        ["no_bench_v2_block"]
    assert BA2.classify(row, "default", None)[0] == "pending"


def test_v2_analysis_history_arms():
    row = {**_row(cond="hist-x0"), "protocols": {"history": {"case_ids": {"1": "h:1"}}},
           "truth": {"status": "n/a"}}
    arms = {"H0": {"score": 0.7, "vpt_mean": 1.0, "forecast_nonfinite_rate": 0.0,
                   "forecast_cap_rate": 0.0}}
    rec = {"status": "completed", "metrics": {"bench_v2": {"m6c": {"arms": arms}}}}
    insts = {i["setting"]: i for i in BA2.instances([row], {"history": {"h:1": rec}})}
    assert insts["history-default"]["class"] == "completed"
    assert insts["history-default"]["fc"]["score"] == 0.7
    assert insts["history-selected"]["class"] == "failed"          # HT arm missing
    assert insts["history-selected"]["flags"] == ["missing_arm_HT"]
    assert json.dumps(BA2.analyse([row], {"history": {"h:1": rec}}), default=float)


# ------------------------------------------------------------------ draft v2 protocols
V2_KEYS = {"protocol_id", "frozen", "description", "scoring_version", "failure_handling",
           "params"}


def test_v2_protocols_are_generated_and_mirror_v1():
    assert protocols_v2.main(["--check"]) == 0
    spec = protocols_v2.load_spec()
    for v1_id, v2_id in spec["protocols"].items():
        p1 = runs.load_protocol(ROOT / "experiments" / f"{v1_id}.yaml")
        p2 = runs.load_protocol(ROOT / "experiments" / f"{v2_id}.yaml")
        assert p1["frozen"] is True and p2["frozen"] is True     # both frozen at M7 (D-0031)
        assert {k for k in set(p1) | set(p2) if p1.get(k) != p2.get(k)} <= V2_KEYS
        assert {k: v for k, v in p2["params"].items() if k != "bench_v2"} == p1["params"]
        assert p2["params"]["bench_v2"] == spec["bench_v2"]
        c1, c2 = runs.expand_cases(p1), runs.expand_cases(p2)
        assert [c["case_id"] for c in c1] == [c["case_id"] for c in c2]
        for a, b in zip(c1, c2):
            assert evaluate_v2.v1_case(b) == a


def test_hash_order_tolerance_is_narrow():
    a = {"coef_rel_error": 0.1, "bench": {"coef_rel_error": 0.2, "support_f1": 1.0}}
    b = {"coef_rel_error": 0.1 * (1 + 1e-15), "bench": {"coef_rel_error": 0.2,
                                                        "support_f1": 1.0}}
    keys = rescore.diff_keys(a, b)
    assert keys == ["coef_rel_error"] and rescore.hash_order_only(a, b, keys)
    b["bench"]["support_f1"] = 0.9
    assert not rescore.hash_order_only(a, b, rescore.diff_keys(a, b))
    assert not rescore.hash_order_only({"coef_rel_error": 0.1}, {"coef_rel_error": 0.11},
                                       ["coef_rel_error"])
    m = {"members": {"coef_rel_error": [0.1, 0.2]}}
    n = {"members": {"coef_rel_error": [0.1, 0.2 * (1 + 2e-16)]}}
    assert rescore.hash_order_only(m, n, rescore.diff_keys(m, n))
