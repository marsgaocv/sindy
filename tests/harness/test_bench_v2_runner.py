"""SINDy-Bench v2 runner rules (harness/case_v2.py; docs/bench/SINDY_BENCH_PROTOCOL_v2.md §3-§4).

M7-R7 negative control: a worker that tries to read the case seed and to regenerate the clean
data with the bench generator (and to read the run config, catalog, reference scales and
protocols) is blocked on every route under `bench_v2.worker_isolation`; the same probe without
it (the v1 path) succeeds on those routes, so the probe is real.
M7-R19: v2 cases record worker CPU time and host load; the CPU budget kills a CPU-bound
overrun, the wall backstop kills a worker that does not consume CPU, both as `timeout`.
"""
import json
import sys

import yaml
from conftest import ROOT, only_run

sys.path.insert(0, str(ROOT))
from harness import case_v2  # noqa: E402

BASE = ROOT / "experiments" / "m0-selftest-private-v1.yaml"


def _proto(tmp_path, system, params, timeout_s=None, pid="v2-selftest-v1"):
    p = yaml.safe_load(BASE.read_text())
    p.update(protocol_id=pid, systems=[system], params=params, frozen=False, seeds=[9901])
    if timeout_s is not None:
        p["timeout_s"] = timeout_s
    f = tmp_path / f"{pid}.yaml"
    f.write_text(yaml.safe_dump(p))
    return str(f)


def _result(h):
    d = only_run(h.runs)
    return d, json.loads(next((d / "cases").glob("*.json")).read_text())


def test_isolated_worker_cannot_see_seed_or_regenerate_truth(h, tmp_path):
    f = _proto(tmp_path, "synthetic_truthprobe",
               {"bench_v2": {"worker_isolation": True, "timeout_rule": "cpu"}})
    r = h("bench", "--protocol", f, "--adapter", "synthetic")
    d, res = _result(h)
    assert r.returncode == 0, r.stdout + r.stderr + json.dumps(res)
    m = res["metrics"]
    assert m["n_open_routes"] == 0, res
    assert m["seed_visible"] is False and m["generator_importable"] is False
    assert m["evaluator_importable"] is False and m["run_config_readable"] is False
    assert m["catalog_readable"] is False and m["refscale_readable"] is False
    assert m["protocols_readable"] is False
    assert "ImportError" in res["extra"]["generator_error"]
    # the worker input itself carries no seed, parameters, grid or case id
    inp = json.loads(next((d / "work").glob("*/input.a1.json")).read_text())
    assert set(inp["case"]) == set(case_v2.WORKER_CASE_KEYS) | {"isolated"}
    assert "9901" not in json.dumps(inp)
    # the worker still wrote into its own work directory (the hole)
    assert next((d / "work").glob("*/executions.log")).read_text().strip()
    # the runner record keeps the full case and the v2 timings
    assert res["case"]["seed"] == 9901
    assert res["timings"]["worker_cpu_s"] >= 0 and "host_load_max" in res["timings"]


def test_probe_is_real_without_isolation(h, tmp_path):
    """Positive control: the v1 path exposes the seed and the generator to the same probe."""
    f = _proto(tmp_path, "synthetic_truthprobe", {})
    h("bench", "--protocol", f, "--adapter", "synthetic")
    _, res = _result(h)
    assert res["status"] == "failed" and "ISOLATION BREACH" in res["failure_reason"]
    m = res["metrics"]
    assert m["seed_visible"] is True and m["generator_importable"] is True
    assert m["run_config_readable"] is True
    assert "worker_cpu_s" not in res["timings"]          # v1 path unchanged


def test_cpu_budget_and_wall_backstop(h, tmp_path):
    # sleeping worker: no CPU consumed, so only the wall backstop (2 x 1 s) stops it
    f = _proto(tmp_path, "synthetic_sleep",
               {"sleep_s": 30, "bench_v2": {"timeout_rule": "cpu", "wall_backstop_factor": 2}},
               timeout_s=1)
    h("bench", "--protocol", f, "--adapter", "synthetic")
    _, res = _result(h)
    assert res["status"] == "timeout", res
    t = res["timings"]
    assert t["timeout_kind"] == "wall_backstop" and t["host_induced_suspect"] is True
    assert 1.9 < t["worker_wall_s"] < 10 and t["worker_cpu_s"] < 1
    assert "wall backstop" in res["failure_reason"]


def test_cpu_budget_allows_completion_under_budget(h, tmp_path):
    f = _proto(tmp_path, "synthetic_ok", {"bench_v2": {"timeout_rule": "cpu"}}, timeout_s=60)
    r = h("bench", "--protocol", f, "--adapter", "synthetic")
    assert r.returncode == 0, r.stdout + r.stderr
    _, res = _result(h)
    t = res["timings"]
    assert res["status"] == "completed" and "timeout_kind" not in t
    assert 0 < t["worker_cpu_s"] <= t["worker_wall_s"] + 0.5
    assert t["timeout_rule"] == "cpu" and t["timeout_backstop_s"] == 180


def test_cpu_budget_kills_cpu_bound_worker():
    """Unit check of case_v2.wait with a CPU-bound child (no sandbox)."""
    import subprocess
    pr = subprocess.Popen([sys.executable, "-c", "while True: pass"], start_new_session=True)
    rc, timed_out, info = case_v2.wait(pr, 1.0, rule="cpu", backstop_factor=20)
    assert timed_out and rc == -9 and info["timeout_kind"] == "cpu_budget"
    assert info["worker_cpu_s"] > 1.0 and info["host_induced_suspect"] is False


def test_claim_cores_is_exclusive_and_released(tmp_path):
    a, fa = case_v2.claim_cores([0, 1, 2, 3], 2, tmp_path)
    b, fb = case_v2.claim_cores([0, 1, 2, 3], 2, tmp_path)
    assert a == [2, 3] and b == [0, 1]                    # highest cores first, disjoint
    c, fc = case_v2.claim_cores([0, 1, 2, 3], 1, tmp_path)
    assert c == [] and fc == []                           # none free: caller keeps slot cores
    case_v2.release_cores(fa)
    d, fd = case_v2.claim_cores([0, 1, 2, 3], 2, tmp_path)
    assert d == [2, 3]
    case_v2.release_cores(fb + fd)


def test_isolation_plan_hides_evaluator_modules_and_other_checkouts(tmp_path):
    plan = case_v2.isolation(tmp_path / "R1", tmp_path / "R1" / "work" / "k")
    names = {p.name for p in plan["files"]}
    assert {"systems.py", "evaluate.py", "evaluate_v2.py", "bench.py", "bench2.py",
            "refscale.py", "metrics.py", "panel.py"} <= names
    assert "variants.py" not in names
    dirs = set(plan["dirs"])
    assert ROOT / "research" in dirs and ROOT / "experiments" in dirs
    assert not any(ROOT.resolve().is_relative_to(d) for d in dirs)
