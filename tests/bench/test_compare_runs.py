"""sindy-bench/tools/compare_runs.py on synthetic run directories: bitwise matching by case id,
NaN-aware byte equality, ignored JSON keys, missing cases and files, --inputs."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench" / "tools"))
import compare_runs  # noqa: E402


def _run(root, name, cases):
    """cases: {case_id: (work key, {file: {array: value}}, status)}"""
    run = root / name
    for cid, (key, files, status) in cases.items():
        w = run / "work" / key
        (w / "artifacts").mkdir(parents=True)
        (w / "input.a1.json").write_text(json.dumps({"case": {"case_id": cid}}))
        (w / "result.a1.json").write_text(json.dumps({"status": status}))
        for f, arrays in files.items():
            np.savez(w / "artifacts" / f, **arrays)
    return run


def _out(pred, timing=1.0, extra=None):
    meta = {"arms": {"A": {"n": 1}}, "timings": {"A": timing}}
    if extra:
        meta.update(extra)
    return {"output.npz": {"pred_A": pred, "m6c_json": np.array(json.dumps(meta))},
            "fit.npz": {"x_train": np.ones((1, 3, 2))},
            "query.npz": {"obs_forecast": np.zeros((1, 3, 2)), "x0": np.ones((1, 2))}}


def test_identical_runs_match_with_different_work_keys_and_timings(tmp_path):
    p = np.array([[1.0, np.nan], [2.0, 3.0]])
    a = _run(tmp_path, "A", {"c1": ("k1", _out(p, 1.0), "completed")})
    b = _run(tmp_path, "B", {"c1": ("zz", _out(p.copy(), 7.0), "completed")})
    rep = compare_runs.compare(a, b)
    assert rep["ok"] and rep["n_match"] == 1
    probs = rep["cases"]["c1"]["problems"]
    assert len(probs) == 1 and probs[0]["expected"] and "timings" in probs[0]["problem"]
    assert compare_runs.main([str(a), str(b)]) == 0


def test_one_ulp_and_nan_pattern_and_json_changes_are_mismatches(tmp_path):
    p = np.array([[1.0, 2.0], [3.0, 4.0]])
    q = p.copy()
    q[0, 0] = np.nextafter(1.0, 2.0)
    r = p.copy()
    r[1, 1] = np.nan
    a = _run(tmp_path, "A", {"c1": ("k1", _out(p), "completed"),
                             "c2": ("k2", _out(p), "completed"),
                             "c3": ("k3", _out(p), "completed"),
                             "c4": ("k4", _out(p), "completed")})
    b = _run(tmp_path, "B", {"c1": ("k1", _out(q), "completed"),
                             "c2": ("k2", _out(r), "completed"),
                             "c3": ("k3", _out(p, extra={"arms": {"A": {"n": 2}}}), "completed"),
                             "c4": ("k4", _out(p), "failed")})
    rep = compare_runs.compare(a, b)
    assert not rep["ok"] and rep["n_match"] == 0
    c1 = [x for x in rep["cases"]["c1"]["problems"] if not x["expected"]][0]
    assert c1["array"] == "pred_A" and c1["n_differ"] == 1 and c1["max_abs_diff"] > 0
    c2 = [x for x in rep["cases"]["c2"]["problems"] if not x["expected"]][0]
    assert c2["nan_pattern_equal"] is False
    assert any(x["array"] == "m6c_json" and not x["expected"]
               for x in rep["cases"]["c3"]["problems"])
    assert any("status" in x["problem"] for x in rep["cases"]["c4"]["problems"])
    assert compare_runs.main([str(a), str(b)]) == 1


def test_missing_cases_files_and_inputs(tmp_path):
    p = np.zeros((2, 2))
    out_b = _out(p)
    out_b["query.npz"] = {"obs_forecast": np.zeros((1, 3, 2))}       # x0 dropped (M6.5c)
    a = _run(tmp_path, "A", {"c1": ("k1", _out(p), "completed"),
                             "c2": ("k2", _out(p), "completed")})
    b = _run(tmp_path, "B", {"c1": ("k1", out_b, "completed")})
    rep = compare_runs.compare(a, b)
    assert rep["only_in_a"] == ["c2"] and not rep["ok"]
    assert rep["cases"]["c1"]["match"]                                # inputs not compared
    rep = compare_runs.compare(a, b, inputs=True)
    pr = rep["cases"]["c1"]["problems"]
    assert [x["array"] for x in pr] == ["x0"] and pr[0]["expected"]   # listed, not a mismatch
    assert rep["cases"]["c1"]["match"]
    out_c = _out(p)
    del out_c["output.npz"]
    c = _run(tmp_path, "C", {"c1": ("k1", out_c, "completed")})
    rep = compare_runs.compare(a, c)
    assert any("only in A" in x["problem"] for x in rep["cases"]["c1"]["problems"])


def test_ignore_metadata_drops_wall_clock_and_settings_keys_only(tmp_path):
    """M7-R14: latency / tune_wall_s / wall_time and the settings echo are run metadata."""
    p = np.zeros((2, 2))
    meta_a = {"arms": {"A": {"latency": [{"total": 0.1}], "settings": {"scheme": "blocks"},
                             "report": {"wall_time": 1.0}, "tune_wall_s": 3.0, "n": 1}}}
    meta_b = {"arms": {"A": {"latency": [{"total": 0.3}], "settings": {"scheme": None},
                             "report": {"wall_time": 2.0}, "tune_wall_s": 9.0, "n": 1}}}
    a = _run(tmp_path, "A", {"c1": ("k1", _out(p, extra=meta_a), "completed")})
    b = _run(tmp_path, "B", {"c1": ("k1", _out(p, extra=meta_b), "completed")})
    assert compare_runs.main([str(a), str(b)]) == 1
    assert compare_runs.main([str(a), str(b), "--ignore-metadata"]) == 0
    meta_b["arms"]["A"]["n"] = 2                     # a result key still counts
    c = _run(tmp_path, "C", {"c1": ("k1", _out(p, extra=meta_b), "completed")})
    assert compare_runs.main([str(a), str(c), "--ignore-metadata"]) == 1
