"""Pure-function checks of sindy-bench/tools/perf_baseline.py (no worker processes, no timing)."""
import importlib.util
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("perf_baseline",
                                               ROOT / "sindy-bench" / "tools" / "perf_baseline.py")
pb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pb)


def test_protocol_defaults_follow_section_8_4():
    src = (ROOT / "sindy-bench" / "tools" / "perf_baseline.py").read_text()
    assert '"--warmups", type=int, default=2' in src and '"--repeats", type=int, default=7' in src
    assert '"--threads", type=int, default=1' in src


def test_declared_operation_set_is_complete():
    names = {c["name"] for c in pb._cases("standard")}
    ops = {c["op"] for c in pb._cases("standard")}
    assert {"library_build", "derivative", "solve", "fit", "predict_one", "rollout",
            "tuning_grid", "tuning_native", "systems", "pde_fit"} == ops
    for prefix in ("sweep_state_dim", "sweep_features", "sweep_length", "sweep_systems",
                   "pde_grid"):
        assert sum(n.startswith(prefix) for n in names) == 4, prefix
    smoke = pb._cases("smoke")
    assert {c["op"] for c in smoke} == ops and len(smoke) < len(pb._cases("standard"))


def test_stats_median_spread():
    s = pb.stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["median_s"] == 3.0 and s["min_s"] == 1.0 and s["max_s"] == 100.0
    assert s["iqr_s"] == 2.0 and math.isclose(s["rel_iqr"], 2 / 3) and s["mad_s"] == 1.0
    assert pb.stats([]) is None


def test_quality_matching_rule():
    assert pb._quality_matched({"rel_err": 1e-5}, {"rel_err": 1.5e-5}, 1e-3)
    assert pb._quality_matched({"rel_err": 1e-9}, {"rel_err": 1e-4}, 1e-3)      # both below tol
    assert not pb._quality_matched({"rel_err": 1e-2}, {"rel_err": 5e-2}, 1e-3)
    assert pb._quality_matched({"n_features": 10}, {"n_features": 10}, 0)
    assert not pb._quality_matched({"n_features": 10}, {"n_features": 9}, 0)
    assert not pb._quality_matched({"best_threshold": 0.1, "best_score": 0.9},
                                   {"best_threshold": 0.2, "best_score": 0.9}, 1e-3)


def test_pde_quality_is_representation_free():
    coef = np.zeros((6, 1)); coef[4, 0] = 0.1
    assert pb._pde_coef_error(coef, 0.1) == 0.0
    assert pb._pde_coef_error(coef.T[:, ::-1], 0.1) == 0.0
    coef[0, 0] = 0.01
    assert math.isclose(pb._pde_coef_error(coef, 0.1), 0.1)


def test_noise_summary_prediction_halfwidth():
    def run(ms, mr):
        return {"cases": [{"case": {"name": "fit"}, "methods": {
            "sindy": {"stats": {"median_s": ms}}, "pysindy": {"stats": {"median_s": mr}}},
            "comparison": {"ratio_of_medians_sindy_over_pysindy": ms / mr}}]}
    n = pb.noise_summary([run(1.0, 2.0), run(1.1, 2.2), run(0.9, 1.8)])
    c = n["cases"]["fit"]
    assert n["n_runs"] == 3 and n["t_quantile"] == 4.303
    assert c["ratio"]["sd_log_ratio"] < 1e-12            # ratio identical across runs
    assert c["sindy"]["pred95_rel_halfwidth"] > 0.3
