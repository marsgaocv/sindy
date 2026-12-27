"""M0 gate: success, visible failure, rejection, interrupted resume without double counting."""
import json
import signal
import time

from conftest import ROOT, only_run, read_jsonl

P = ROOT / "experiments"


def test_synthetic_success(h):
    r = h("bench", "--protocol", str(P / "m0-selftest-ok-v1.yaml"), "--adapter", "synthetic")
    assert r.returncode == 0, r.stdout + r.stderr
    d = only_run(h.runs)
    st = json.loads((d / "status.json").read_text())
    assert st["state"] == "completed" and st["counts"] == {"completed": 3}
    ends = [e for e in read_jsonl(h.log) if e["type"] == "run_end"]
    assert ends[-1]["status"] == "completed"
    assert (d / "manifest.json").exists() and (d / "report.md").exists()
    cfg = d / "config.json"
    assert not (cfg.stat().st_mode & 0o222), "config.json must be read-only"
    res = json.loads(next((d / "cases").glob("*.json")).read_text())
    assert res["provenance"]["executable"].endswith("sindy-dev/bin/python")


def test_failures_are_visible(h):
    r = h("bench", "--protocol", str(P / "m0-selftest-fail-v1.yaml"), "--adapter", "synthetic")
    assert r.returncode == 1
    d = only_run(h.runs)
    by = {json.loads(f.read_text())["case"]["system"]: json.loads(f.read_text())
          for f in (d / "cases").glob("*.json")}
    assert by["synthetic_ok"]["status"] == "completed"
    assert by["synthetic_fail"]["status"] == "failed"
    assert "deliberate synthetic failure" in by["synthetic_fail"]["failure_reason"]
    assert by["synthetic_crash"]["status"] == "failed"
    assert "exited 7 without result" in by["synthetic_crash"]["failure_reason"]
    assert "synthetic_fail" in r.stdout and "synthetic_crash" in r.stdout
    end = [e for e in read_jsonl(h.log) if e["type"] == "run_end"][-1]
    assert end["status"] == "completed_with_failures"
    assert end["counts"] == {"completed": 1, "failed": 2}


def test_invalid_protocol_rejected_before_scheduling(h):
    r = h("bench", "--protocol", str(P / "m0-selftest-invalid-v1.yaml"), "--adapter", "synthetic")
    assert r.returncode == 2 and "REJECTED" in r.stderr
    assert not h.runs.exists() or not list(h.runs.glob("R*"))
    assert [e["type"] for e in read_jsonl(h.log)] == ["run_rejected"]


def test_unknown_adapter_rejected(h):
    r = h("bench", "--protocol", str(P / "m0-selftest-ok-v1.yaml"), "--adapter", "nope")
    assert r.returncode == 2


def _wait_for_completed(d, n, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        ends = [e for e in read_jsonl(d / "events.jsonl")
                if e["type"] == "case_end" and e["status"] == "completed"]
        if len(ends) >= n:
            return ends
        time.sleep(0.05)
    raise TimeoutError


def _run_dir_when_created(h, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        ds = list(h.runs.glob("R*/events.jsonl")) if h.runs.exists() else []
        if ds:
            return ds[0].parent
        time.sleep(0.05)
    raise TimeoutError


def _check_resumed_run(h, d, completed_before):
    cfg = json.loads((d / "config.json").read_text())
    keys = [c["task_key"] for c in cfg["cases"]]
    ev = read_jsonl(d / "events.jsonl")
    finals = {}
    for e in ev:
        if e["type"] == "case_end" and e["status"] != "interrupted":
            assert e["task_key"] not in finals, f"double-counted {e['task_key']}"
            finals[e["task_key"]] = e
    assert sorted(finals) == sorted(keys)
    execs = (d / "executions.log").read_text().split()
    for k in completed_before:  # results finished before the interruption were never re-run
        assert execs.count(k) == 1
    reused = {e["task_key"] for e in ev if e["type"] == "case_reused"}
    assert reused == set(completed_before)
    starts = {(e["task_key"], e["attempt"]) for e in ev if e["type"] == "case_start"}
    terms = {(e["task_key"], e["attempt"]) for e in ev
             if e["type"] in ("case_end", "case_abandoned")}
    assert starts == terms, "every case attempt has exactly one terminal event"
    end = [e for e in read_jsonl(h.log) if e["type"] == "run_end"][-1]
    assert end["counts"] == {"completed": 8} and end["attempt"] == 2
    return ev


def test_hard_kill_then_resume_no_double_counting(h):
    proc = h("bench", "--protocol", str(P / "m0-selftest-interrupt-v1.yaml"), "--adapter",
             "synthetic", popen=True)
    d = _run_dir_when_created(h)
    done = _wait_for_completed(d, 3)
    proc.send_signal(signal.SIGKILL)  # runner dies without writing anything
    proc.wait()
    time.sleep(0.2)
    completed_before = {e["task_key"] for e in read_jsonl(d / "events.jsonl")
                        if e["type"] == "case_end" and e["status"] == "completed"}
    assert len(completed_before) >= len(done)
    st = h("status")
    assert "stale" in st.stdout
    r = h("resume", "--run", d.name)
    assert r.returncode == 0, r.stdout + r.stderr
    ev = _check_resumed_run(h, d, completed_before)
    assert any(e["type"] == "case_abandoned" for e in ev), "in-flight cases must be abandoned"
    assert [e for e in read_jsonl(h.log) if e["type"] == "run_resume"][0]["prior_state"] == "stale"
    r2 = h("resume", "--run", d.name)  # idempotent
    assert r2.returncode == 0 and "nothing to resume" in r2.stdout


def test_sigint_graceful_interrupt_then_resume(h):
    proc = h("bench", "--protocol", str(P / "m0-selftest-interrupt-v1.yaml"), "--adapter",
             "synthetic", popen=True)
    d = _run_dir_when_created(h)
    _wait_for_completed(d, 2)
    proc.send_signal(signal.SIGINT)
    assert proc.wait(timeout=30) == 3
    assert json.loads((d / "status.json").read_text())["state"] == "interrupted"
    assert any(e["type"] == "run_interrupted" for e in read_jsonl(h.log))
    completed_before = {e["task_key"] for e in read_jsonl(d / "events.jsonl")
                        if e["type"] == "case_end" and e["status"] == "completed"}
    r = h("resume", "--run", d.name)
    assert r.returncode == 0, r.stdout + r.stderr
    _check_resumed_run(h, d, completed_before)


def test_tampered_result_is_not_reused(h):
    proc = h("bench", "--protocol", str(P / "m0-selftest-interrupt-v1.yaml"), "--adapter",
             "synthetic", popen=True)
    d = _run_dir_when_created(h)
    ends = _wait_for_completed(d, 2)
    proc.send_signal(signal.SIGKILL)
    proc.wait()
    victim = d / "cases" / f"{ends[0]['task_key']}.json"
    victim.write_text(victim.read_text().replace('"completed"', '"completed" ', 1))
    r = h("resume", "--run", d.name)
    assert r.returncode == 0
    execs = (d / "executions.log").read_text().split()
    assert execs.count(ends[0]["task_key"]) == 2, "hash mismatch must force a fresh execution"


def test_code_identity_ignores_journal(tmp_path):
    """F-0002: journal/ledger/results writes must not change code identity."""
    import sys
    sys.path.insert(0, str(ROOT))
    from harness import config
    before = config.code_identity()
    log = ROOT / "research" / "HYPOTHESES.md"  # tracked, non-code (journal itself is live)
    original = log.read_bytes()
    try:
        log.write_bytes(original + b"\n")
        assert config.code_identity() == before
    finally:
        log.write_bytes(original)
