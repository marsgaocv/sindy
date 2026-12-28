"""M0 gate: success, visible failure, rejection, interrupted resume without double counting,
plus regression tests for docs/reviews/2026-12-26-m0-harness.md findings 1-7 and 13."""
import collections
import json
import os
import signal
import subprocess
import time

import pytest
import yaml
from conftest import ROOT, only_run, read_jsonl

P = ROOT / "experiments"


def executions(d):
    out = []
    for f in (d / "work").glob("*/executions.log"):
        out += f.read_text().split()
    return out


def proto(tmp_path, base, **changes):
    p = yaml.safe_load((P / base).read_text())
    p.update(changes)
    f = tmp_path / f"{p['protocol_id']}.yaml"
    f.write_text(yaml.safe_dump(p))
    return str(f)


def test_synthetic_success(h):
    r = h("bench", "--protocol", str(P / "m0-selftest-ok-v1.yaml"), "--adapter", "synthetic")
    assert r.returncode == 0, r.stdout + r.stderr
    d = only_run(h.runs)
    st = json.loads((d / "status.json").read_text())
    assert st["state"] == "completed" and st["counts"] == {"completed": 3}
    ends = [e for e in read_jsonl(h.log) if e["type"] == "run_end"]
    assert ends[-1]["status"] == "completed"
    assert (d / "manifest.json").exists() and (d / "report.md").exists()
    assert not ((d / "config.json").stat().st_mode & 0o222), "config.json must be read-only"
    res = json.loads(next((d / "cases").glob("*.json")).read_text())
    assert res["provenance"]["executable"].endswith("sindy-dev/bin/python")


def test_failures_are_visible(h):
    r = h("bench", "--protocol", str(P / "m0-selftest-fail-v1.yaml"), "--adapter", "synthetic")
    assert r.returncode == 1
    d = only_run(h.runs)
    by = {}
    for f in (d / "cases").glob("*.json"):
        x = json.loads(f.read_text())
        by[x["case"]["system"]] = x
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


def test_malformed_grid_rejected_not_crashed(h, tmp_path):  # review #7
    f = proto(tmp_path, "m0-selftest-ok-v1.yaml", protocol_id="m0-badgrid-v1", grid={"n": 5})
    r = h("bench", "--protocol", f, "--adapter", "synthetic")
    assert r.returncode == 2 and "REJECTED" in r.stderr, r.stderr
    assert read_jsonl(h.log)[-1]["type"] == "run_rejected"


def test_oversubscribed_cores_rejected(h, tmp_path):  # review #7
    f = proto(tmp_path, "m0-selftest-ok-v1.yaml", protocol_id="m0-cores-v1",
              max_concurrent_jobs=16, threads=8)
    r = h("bench", "--protocol", f, "--adapter", "synthetic")
    assert r.returncode == 2 and "allowed cores" in r.stderr


# ----------------------------------------------------------------------------- interruption
def _run_dir_when_created(h, timeout=30):
    t0 = time.time()
    while time.time() - t0 < timeout:
        ds = list(h.runs.glob("R*/events.jsonl")) if h.runs.exists() else []
        if ds:
            return ds[0].parent
        time.sleep(0.02)
    raise TimeoutError


def _wait_mid_run(d, n_completed, timeout=60):
    """Wait until >= n cases completed AND at least one case is in flight (deterministic kill)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        ev = read_jsonl(d / "events.jsonl")
        done = [e for e in ev if e["type"] == "case_end" and e["status"] == "completed"]
        ended = {(e["task_key"], e["attempt"]) for e in ev if e["type"] == "case_end"}
        inflight = [e for e in ev if e["type"] == "case_start"
                    and (e["task_key"], e["attempt"]) not in ended]
        if len(done) >= n_completed and inflight:
            return done
        time.sleep(0.02)
    raise TimeoutError


def _check_resumed_run(h, d, completed_before, expect_abandoned):
    cfg = json.loads((d / "config.json").read_text())
    keys = [c["task_key"] for c in cfg["cases"]]
    ev = read_jsonl(d / "events.jsonl")
    finals = collections.Counter(e["task_key"] for e in ev
                                 if e["type"] == "case_end" and e["status"] != "interrupted")
    assert sorted(finals) == sorted(keys)
    assert set(finals.values()) == {1}, f"double-counted: {finals}"
    ex = collections.Counter(executions(d))
    for k in completed_before:  # results finished before the interruption were never re-run
        assert ex[k] == 1
    reused = collections.Counter(e["task_key"] for e in ev if e["type"] == "case_reused")
    assert set(reused) == set(completed_before) and set(reused.values()) == {1}
    starts = collections.Counter((e["task_key"], e["attempt"]) for e in ev
                                 if e["type"] == "case_start")
    terms = collections.Counter((e["task_key"], e["attempt"]) for e in ev
                                if e["type"] in ("case_end", "case_abandoned"))
    assert starts == terms and set(starts.values()) == {1}, "one terminal event per attempt"
    assert any(e["type"] == "case_abandoned" for e in ev) == expect_abandoned
    ends = [e for e in read_jsonl(h.log) if e["type"] == "run_end" and e["run_id"] == d.name]
    assert len(ends) == 1 and ends[0]["counts"] == {"completed": 8} and ends[0]["attempt"] == 2


def _start_and_kill(h, sig, n=3):
    proc = h("bench", "--protocol", str(P / "m0-selftest-interrupt-v1.yaml"), "--adapter",
             "synthetic", popen=True)
    d = _run_dir_when_created(h)
    _wait_mid_run(d, n)
    proc.send_signal(sig)
    rc = proc.wait(timeout=30)
    completed_before = {e["task_key"] for e in read_jsonl(d / "events.jsonl")
                        if e["type"] == "case_end" and e["status"] == "completed"}
    return d, rc, completed_before


def _inflight_at_kill(d):
    """True if a case had started but not ended when the run died. The in-flight case seen by
    _wait_mid_run can finish between that check and the signal (F-0018), so whether resume
    must write case_abandoned is decided from the events actually on disk after the kill."""
    ev = read_jsonl(d / "events.jsonl")
    ended = {(e["task_key"], e["attempt"]) for e in ev if e["type"] == "case_end"}
    return any(e["type"] == "case_start" and (e["task_key"], e["attempt"]) not in ended
               for e in ev)


@pytest.mark.standard
def test_hard_kill_then_resume_no_double_counting(h):
    d, _, before = _start_and_kill(h, signal.SIGKILL)
    inflight = _inflight_at_kill(d)
    assert "stale" in h("status").stdout
    r = h("resume", "--run", d.name)
    assert r.returncode == 0, r.stdout + r.stderr
    _check_resumed_run(h, d, before, expect_abandoned=inflight)
    assert [e for e in read_jsonl(h.log) if e["type"] == "run_resume"][0]["prior_state"] == "stale"
    r2 = h("resume", "--run", d.name)  # idempotent
    assert r2.returncode == 0 and "nothing to resume" in r2.stdout


@pytest.mark.standard
def test_sigint_graceful_interrupt_then_resume(h):
    d, rc, before = _start_and_kill(h, signal.SIGINT, n=2)
    assert rc == 3
    assert json.loads((d / "status.json").read_text())["state"] == "interrupted"
    assert any(e["type"] == "run_interrupted" for e in read_jsonl(h.log))
    r = h("resume", "--run", d.name)
    assert r.returncode == 0, r.stdout + r.stderr
    _check_resumed_run(h, d, before, expect_abandoned=False)


@pytest.mark.standard
def test_concurrent_resumes_are_serialized(h):  # review #1 (critical)
    d, _, before = _start_and_kill(h, signal.SIGKILL)
    inflight = _inflight_at_kill(d)
    a = h("resume", "--run", d.name, popen=True)
    b = h("resume", "--run", d.name, popen=True)
    ra, rb = a.wait(timeout=120), b.wait(timeout=120)
    errs = a.stderr.read() + b.stderr.read()
    assert sorted([ra, rb])[0] == 0 and sorted([ra, rb])[1] != 0, errs
    assert "locked by another process" in errs
    _check_resumed_run(h, d, before, expect_abandoned=inflight)


@pytest.mark.standard
def test_tampered_result_is_not_reused(h):
    d, _, before = _start_and_kill(h, signal.SIGKILL, n=2)
    victim_key = sorted(before)[0]
    victim = d / "cases" / f"{victim_key}.json"
    victim.write_text(victim.read_text().replace('"completed"', '"completed" ', 1))
    assert h("resume", "--run", d.name).returncode == 0
    assert collections.Counter(executions(d))[victim_key] == 2, "hash mismatch forces re-execution"


@pytest.mark.standard
def test_tampered_config_refused(h):  # review #4
    d, _, _ = _start_and_kill(h, signal.SIGKILL, n=2)
    cfgp = d / "config.json"
    os.chmod(cfgp, 0o644)
    cfg = json.loads(cfgp.read_text())
    cfg["cases"] = cfg["cases"][:3]
    cfgp.write_text(json.dumps(cfg))
    r = h("resume", "--run", d.name)
    assert r.returncode != 0 and "tampered" in r.stderr


# ----------------------------------------------------------------------------- worker abuse
def _single(h, tmp_path, system, sandbox=True):
    f = proto(tmp_path, "m0-selftest-ok-v1.yaml", protocol_id=f"m0-{system.replace('_', '-')}-v1",
              systems=[system], seeds=[1], sandbox=sandbox)
    r = h("bench", "--protocol", f, "--adapter", "synthetic")
    d = only_run(h.runs)
    return r, d, json.loads(next((d / "cases").glob("*.json")).read_text())


def test_worker_cannot_spoof_results_or_edit_code(h, tmp_path):  # review #2
    r, d, res = _single(h, tmp_path, "synthetic_evil")
    assert res["status"] == "completed"
    assert res["extra"]["ok"] == [], f"sandboxed worker wrote to {res['extra']['ok']}"
    assert json.loads((d / "status.json").read_text())["counts"] == {"completed": 1}


@pytest.mark.standard
def test_spoofed_case_file_is_not_counted(h, tmp_path):  # review #2 (defence in depth)
    r, d, _ = _single(h, tmp_path, "synthetic_fail")
    fake = d / "cases" / "deadbeefdeadbeef.json"
    fake.write_text(json.dumps({"status": "completed"}))
    sys_path = ROOT
    out = subprocess.run([str(ROOT / "h"), "status"], cwd=sys_path, env=h.env,
                         capture_output=True, text=True).stdout
    assert "{'failed': 1}" in out


@pytest.mark.standard
def test_non_utf8_stderr_crash_is_recorded(h, tmp_path):  # review #3
    r, d, res = _single(h, tmp_path, "synthetic_badbytes")
    assert r.returncode == 1 and res["status"] == "failed"
    assert "exited 3 without result" in res["failure_reason"]
    assert json.loads((d / "status.json").read_text())["state"] == "completed_with_failures"


def test_worker_cannot_report_interrupted(h, tmp_path):  # review #6
    r, d, res = _single(h, tmp_path, "synthetic_badstatus")
    assert res["status"] == "failed" and "may not report" in res["failure_reason"]


def test_code_identity_ignores_non_code_files(tmp_path, monkeypatch):  # F-0002
    import sys
    sys.path.insert(0, str(ROOT))
    from harness import config
    repo = tmp_path / "repo"
    (repo / "harness").mkdir(parents=True)
    (repo / "research").mkdir()
    (repo / "harness" / "a.py").write_text("x = 1\n")
    (repo / "research" / "EXPERIMENT_LOG.jsonl").write_text("{}\n")
    g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(g + ["init", "-q"], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "x"], check=True)
    monkeypatch.setattr(config, "ROOT", repo)
    before = config.code_identity()
    assert before["dirty"] is False
    (repo / "research" / "EXPERIMENT_LOG.jsonl").write_text("{}\n{}\n")
    assert config.code_identity() == before
    (repo / "harness" / "a.py").write_text("x = 2\n")
    assert config.code_identity()["dirty"] is True


@pytest.mark.standard
def test_quarantine_is_recorded_and_honoured(h):  # M1 review m-5
    r = h("bench", "--protocol", str(P / "m0-selftest-ok-v1.yaml"), "--adapter", "synthetic")
    assert r.returncode == 0, r.stdout + r.stderr
    d = only_run(h.runs)
    manifest_before = (d / "manifest.json").read_bytes()
    cid = json.loads(next((d / "cases").glob("*.json")).read_text())["case"]["case_id"]
    q = h("quarantine", "--run", d.name, "--cases", cid, "--reason", "test defect")
    assert q.returncode == 0, q.stdout + q.stderr
    ev = [e for e in read_jsonl(h.log) if e["type"] == "case_quarantined"]
    assert ev and ev[-1]["case_ids"] == [cid] and ev[-1]["reason"] == "test defect"
    assert (d / "manifest.json").read_bytes() == manifest_before, "run files must not change"
    report_before = (d / "report.md").read_bytes()
    rep = h("report", "--run", d.name)
    assert rep.returncode == 0 and "QUARANTINED" in rep.stdout
    assert (d / "report.md").read_bytes() == report_before, "finalized run files are immutable"
    assert "QUARANTINED" in (h.runs.parent / "reports" / f"{d.name}.md").read_text()
    bad = h("quarantine", "--run", d.name, "--cases", "no-such-case*", "--reason", "x")
    assert bad.returncode != 0


@pytest.mark.parametrize("value,expect_rc", [(0.0, 0), (2.0, 1)])
@pytest.mark.standard
def test_verdict_checks_preregistered_predicate(h, tmp_path, value, expect_rc):  # M1 review M-4
    f = proto(tmp_path, "m0-selftest-ok-v1.yaml",
              expected={"each_case": [{"metric": "value", "op": ">=", "value": value}]})
    r = h("bench", "--protocol", str(f), "--adapter", "synthetic")
    assert r.returncode == 0, r.stdout + r.stderr
    d = only_run(h.runs)
    v = h("verdict", "--run", d.name)
    assert v.returncode == expect_rc, v.stdout + v.stderr
    ev = [e for e in read_jsonl(h.log) if e["type"] == "verdict"][-1]
    assert ev["ok"] is (expect_rc == 0) and ev["total"] == 3
