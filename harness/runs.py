"""Run lifecycle: validate -> create immutable run dir -> execute cases -> resume -> summarize.

Invariants
* ``config.json`` is written once and made read-only; its sha256 is stored in the run_start event.
* One result file per task key (``cases/<key>.json``), written atomically; a case counts once.
* Every case attempt gets a ``case_start`` and exactly one terminal event (``case_end`` or, after a
  hard kill, a ``case_abandoned`` written by the next ``resume``).
* Resume reuses a completed result only if its file hash matches the journalled ``case_end``,
  and only when code identity, protocol hash and environment hash are unchanged.
* Failed/timeout results are final scientific outcomes and are NOT retried by resume
  (retry-until-success would bias failure rates). Interrupted/abandoned cases are rerun.
"""
from __future__ import annotations

import itertools
import json
import os
import secrets
import signal
import socket
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import config, events, gpu, sandbox, schemas

FINAL = {"completed", "failed", "unsupported", "timeout", "rejected"}
EXIT_OK, EXIT_FAILURES, EXIT_INVALID, EXIT_INTERRUPTED = 0, 1, 2, 3


class InvalidProtocol(Exception):
    pass


# ----------------------------------------------------------------------------- validation
def load_protocol(path: str | Path) -> dict[str, Any]:
    p = config.load_yaml(Path(path))
    if not isinstance(p, dict):
        raise InvalidProtocol("protocol must be a mapping")
    try:
        schemas.validate_protocol(p)
    except Exception as exc:  # jsonschema.ValidationError
        raise InvalidProtocol(f"schema: {getattr(exc, 'message', exc)}") from exc
    return p


def check_budget(p: dict[str, Any], adapter: str) -> None:
    b = config.budget()
    reg = config.adapters()
    if adapter not in reg:
        raise InvalidProtocol(f"unknown adapter {adapter!r}; registered: {sorted(reg)}")
    if "allowed_adapters" in p and adapter not in p["allowed_adapters"]:
        raise InvalidProtocol(f"adapter {adapter!r} not allowed by protocol {p['protocol_id']}")
    if p["allow_paid_jobs"] or b["allow_paid_jobs"]:
        raise InvalidProtocol("paid jobs are not authorized")
    if p["max_concurrent_jobs"] > b["max_concurrent_jobs"]:
        raise InvalidProtocol(f"max_concurrent_jobs {p['max_concurrent_jobs']} > budget "
                              f"{b['max_concurrent_jobs']}")
    if p["threads"] > b["max_threads_per_job"]:
        raise InvalidProtocol(f"threads {p['threads']} > budget {b['max_threads_per_job']}")
    if p.get("timeout_s", b["default_case_timeout_s"]) > b["max_case_timeout_s"]:
        raise InvalidProtocol("timeout_s exceeds budget max_case_timeout_s")
    if p["purpose"] == "test":
        raise InvalidProtocol("test-purpose protocols run only under independent custody (M9)")


def expand_cases(p: dict[str, Any]) -> list[dict[str, Any]]:
    grid = p.get("grid", {})
    names = list(grid)
    cases = []
    for system, task, mode, seed, rep, *gvals in itertools.product(
            p["systems"], p["tasks"], p.get("modes") or [None], p["seeds"],
            range(p.get("replicates", 1)), *[grid[n] for n in names]):
        params = {**p.get("params", {}), **p.get("case_params", {}).get(system, {})}
        case = {"system": system, "task": task, "mode": mode, "seed": seed, "replicate": rep,
                **dict(zip(names, gvals)), "params": params, "dtype": p["dtype"]}
        case["case_id"] = "/".join(str(x) for x in [system, task, mode, f"s{seed}", f"r{rep}",
                                                    *[f"{n}={v}" for n, v in zip(names, gvals)]]
                                   if x is not None)
        cases.append(case)
    ids = [c["case_id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise InvalidProtocol("duplicate case ids after expansion")
    return cases


def task_key(case: dict, protocol_hash: str, code: dict, env_hash: str, adapter: str) -> str:
    return schemas.canonical_hash({"case": case, "protocol": protocol_hash, "code": code["commit"],
                                   "dirty": code["dirty_hash"], "env": env_hash,
                                   "adapter": adapter})[:16]


# ----------------------------------------------------------------------------- creation
def create(protocol_path: str | Path, adapter: str, note: str | None = None) -> Path:
    """Validate and create a run directory. Raises InvalidProtocol (and logs a rejection)."""
    try:
        p = load_protocol(protocol_path)
        check_budget(p, adapter)
        cases = expand_cases(p)
    except InvalidProtocol as exc:
        events.append(config.GLOBAL_LOG, "run_rejected", protocol=str(protocol_path),
                      adapter=adapter, reason=str(exc))
        raise
    reg = config.adapters()[adapter]
    env = config.env_identity(reg["env"])
    code = config.code_identity()
    phash = schemas.canonical_hash(p)
    run_id = (f"R{time.strftime('%Y%m%d-%H%M%S')}-{p['protocol_id']}-{adapter}-"
              f"{secrets.token_hex(2)}")
    rdir = config.RUNS / run_id
    (rdir / "cases").mkdir(parents=True)
    (rdir / "logs").mkdir()
    (rdir / "work").mkdir()
    for c in cases:
        c["task_key"] = task_key(c, phash, code, env["freeze_sha256"], adapter)
    cfg = {"schema": "run_config/v1", "run_id": run_id, "created": events.now(),
           "host": socket.gethostname(), "protocol_path": str(protocol_path), "protocol": p,
           "protocol_sha256": phash, "adapter": adapter, "adapter_spec": reg,
           "env": {k: v for k, v in env.items() if k != "freeze"}, "code": code,
           "budget_id": config.budget()["budget_id"], "note": note, "cases": cases}
    (rdir / "env_freeze.txt").write_text(env["freeze"])
    cpath = rdir / "config.json"
    cpath.write_text(json.dumps(cfg, indent=1))
    os.chmod(cpath, 0o444)
    _write_status(rdir, "created", attempt=0)
    events.append(config.GLOBAL_LOG, "run_start", run_id=run_id, protocol_id=p["protocol_id"],
                  protocol_sha256=phash, adapter=adapter, code=code, n_cases=len(cases),
                  config_sha256=schemas.file_sha256(cpath), env_freeze_sha256=env["freeze_sha256"])
    return rdir


def load_config(rdir: Path) -> dict[str, Any]:
    return json.loads((rdir / "config.json").read_text())


def _write_status(rdir: Path, state: str, **kw: Any) -> None:
    tmp = rdir / f".status.tmp.{os.getpid()}"
    tmp.write_text(json.dumps({"state": state, "pid": os.getpid(), "ts": events.now(), **kw}))
    os.replace(tmp, rdir / "status.json")


def read_status(rdir: Path) -> dict[str, Any]:
    st = json.loads((rdir / "status.json").read_text())
    if st["state"] == "running" and not _pid_alive(st["pid"]):
        st["state"] = "stale"
    return st


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ----------------------------------------------------------------------------- execution
def _done_keys(rdir: Path) -> dict[str, dict]:
    """Keys with a verified final result: file exists, hash matches the journalled case_end."""
    ends = {}
    for ev in events.iter_events(rdir / "events.jsonl", "case_end"):
        ends[ev["task_key"]] = ev
    done = {}
    for key, ev in ends.items():
        f = rdir / "cases" / f"{key}.json"
        if ev["status"] in FINAL and f.exists() and schemas.file_sha256(f) == ev["result_sha256"]:
            done[key] = ev
    return done


def execute(rdir: Path, attempt: int = 1) -> int:
    cfg = load_config(rdir)
    p = cfg["protocol"]
    b = config.budget()
    jlog = rdir / "events.jsonl"
    done = _done_keys(rdir)
    todo = [c for c in cfg["cases"] if c["task_key"] not in done]
    for c in cfg["cases"]:
        if c["task_key"] in done and attempt > 1:
            events.append(jlog, "case_reused", prefix="C", run_id=cfg["run_id"],
                          task_key=c["task_key"], attempt=attempt,
                          from_attempt=done[c["task_key"]]["attempt"])
    _write_status(rdir, "running", attempt=attempt)
    stop = threading.Event()
    procs: dict[str, subprocess.Popen] = {}
    plock = threading.Lock()
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

    def on_signal(signum, _frame):
        stop.set()
        with plock:
            for pr in procs.values():
                if pr.poll() is None:
                    pr.terminate()

    if threading.current_thread() is threading.main_thread():
        for s in old:
            signal.signal(s, on_signal)

    n_slots = p["max_concurrent_jobs"]
    cores = _parse_cores(b["cpu_cores_allowed"])
    slots: list[int] = list(range(n_slots))
    slot_lock = threading.Lock()
    timeout = p.get("timeout_s", b["default_case_timeout_s"])
    reg = cfg["adapter_spec"]
    py = config.env_python(reg["env"])
    use_sandbox = p.get("sandbox", True)
    if use_sandbox and not sandbox.available():
        raise RuntimeError("sandbox requested but unavailable; refusing to run unsandboxed")

    def run_one(case: dict) -> str:
        if stop.is_set():
            return "skipped"
        with slot_lock:
            slot = slots.pop()
        key = case["task_key"]
        try:
            my_cores = cores[slot * p["threads"]:(slot + 1) * p["threads"]] or cores[:1]
            env = {**os.environ, "PYTHONPATH": str(config.ROOT), "PYTHONHASHSEED": "0",
                   **{k: str(p["threads"]) for k in
                      ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                       "NUMEXPR_NUM_THREADS")}}
            gpu_id = None
            if p["hardware"] == "gpu":
                gpu_id = gpu.acquire(b)
                if gpu_id is None:
                    return _finish(rdir, cfg, case, attempt, "unsupported",
                                   "no idle GPU available under budget policy", 0.0, None)
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""
            work = rdir / "work"
            inp_path = work / f"{key}.input.json"
            out_path = work / f"{key}.a{attempt}.result.json"
            inp = {"run_id": cfg["run_id"], "task_key": key, "case": case,
                   "protocol_id": p["protocol_id"], "output_dir": str(rdir / "cases"),
                   "artifact_dir": str(rdir / "artifacts" / key), "attempt": attempt}
            inp_path.write_text(json.dumps(inp))
            cmd = [py, str(config.ROOT / reg["script"]), *reg.get("args", []),
                   "--input", str(inp_path), "--output", str(out_path)]
            cmd = ["taskset", "-c", ",".join(map(str, my_cores)), *cmd]
            if use_sandbox:
                cmd = sandbox.wrap(cmd)
            log_base = rdir / "logs" / f"{key}.a{attempt}"
            t0 = time.perf_counter()
            with open(f"{log_base}.out", "w") as fo, open(f"{log_base}.err", "w") as fe:
                pr = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env, cwd=config.ROOT,
                                      start_new_session=True)
                with plock:
                    procs[key] = pr
                # pgid recorded so a later `resume` can kill orphans left by a hard-killed runner
                events.append(jlog, "case_start", prefix="C", run_id=cfg["run_id"], task_key=key,
                              case_id=case["case_id"], attempt=attempt, cores=my_cores,
                              gpu=gpu_id, pgid=pr.pid)
                try:
                    rc = pr.wait(timeout=timeout)
                    status_override = None
                except subprocess.TimeoutExpired:
                    os.killpg(pr.pid, signal.SIGKILL)
                    pr.wait()
                    rc, status_override = -9, "timeout"
                finally:
                    with plock:
                        procs.pop(key, None)
            wall = time.perf_counter() - t0
            if stop.is_set() and status_override is None and rc != 0:
                return _finish(rdir, cfg, case, attempt, "interrupted", "runner received signal",
                               wall, None)
            if status_override == "timeout":
                return _finish(rdir, cfg, case, attempt, "timeout", f"exceeded {timeout}s", wall,
                               None)
            result = None
            if out_path.exists():
                try:
                    result = json.loads(out_path.read_text())
                    schemas.validate_case_result(result)
                    if result["task_key"] != key:
                        raise ValueError("task_key mismatch")
                except Exception as exc:
                    return _finish(rdir, cfg, case, attempt, "failed",
                                   f"invalid worker result: {exc}", wall, None)
            if result is None:
                tail = Path(f"{log_base}.err").read_text()[-500:]
                return _finish(rdir, cfg, case, attempt, "failed",
                               f"worker exited {rc} without result; stderr tail: {tail}", wall,
                               None)
            return _finish(rdir, cfg, case, attempt, result["status"], result.get("failure_reason"),
                           wall, result)
        finally:
            if p["hardware"] == "gpu":
                gpu.release(locals().get("gpu_id"))
            with slot_lock:
                slots.append(slot)

    try:
        with ThreadPoolExecutor(max_workers=n_slots) as ex:
            outcomes = list(ex.map(run_one, todo))
    finally:
        if threading.current_thread() is threading.main_thread():
            for s, h in old.items():
                signal.signal(s, h)
    del outcomes
    counts = summarize_counts(rdir)
    if stop.is_set():
        _write_status(rdir, "interrupted", attempt=attempt, counts=counts)
        events.append(config.GLOBAL_LOG, "run_interrupted", run_id=cfg["run_id"],
                      attempt=attempt, counts=counts, reason="signal")
        return EXIT_INTERRUPTED
    status = "completed" if counts.get("completed", 0) + counts.get("unsupported", 0) == len(
        cfg["cases"]) else "completed_with_failures"
    write_manifest(rdir)
    _write_status(rdir, status, attempt=attempt, counts=counts)
    events.append(config.GLOBAL_LOG, "run_end", run_id=cfg["run_id"], status=status,
                  attempt=attempt, counts=counts,
                  manifest_sha256=schemas.file_sha256(rdir / "manifest.json"))
    return EXIT_OK if status == "completed" else EXIT_FAILURES


def _finish(rdir, cfg, case, attempt, status, reason, wall, result) -> str:
    key = case["task_key"]
    if result is None:
        result = {"schema": "case_result/v1", "task_key": key, "status": status,
                  "failure_reason": reason, "metrics": {}, "timings": {}, "provenance": {}}
    result["status"] = status
    result["failure_reason"] = reason
    result.setdefault("timings", {})["harness_wall_s"] = wall
    result["case"] = case
    result["attempt"] = attempt
    jlog = rdir / "events.jsonl"
    if status == "interrupted":
        # Not a final result: do not write into cases/, so resume reruns it.
        events.append(jlog, "case_end", prefix="C", run_id=cfg["run_id"], task_key=key,
                      status=status, result_sha256="none", attempt=attempt, reason=reason)
        return status
    path = rdir / "cases" / f"{key}.json"
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, path)
    events.append(jlog, "case_end", prefix="C", run_id=cfg["run_id"], task_key=key,
                  case_id=case["case_id"], status=status, attempt=attempt,
                  result_sha256=schemas.file_sha256(path), reason=reason, wall_s=wall)
    return status


def _parse_cores(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    avail = os.sched_getaffinity(0)
    return [c for c in out if c in avail]


# ----------------------------------------------------------------------------- resume
def resume(rdir: Path) -> int:
    cfg = load_config(rdir)
    st = read_status(rdir)
    if st["state"] == "running":
        raise RuntimeError(f"run {cfg['run_id']} is still running (pid {st['pid']})")
    if st["state"] in ("completed", "completed_with_failures"):
        print(f"run {cfg['run_id']} already {st['state']}; nothing to resume")
        return EXIT_OK
    code = config.code_identity()
    env = config.env_identity(cfg["adapter_spec"]["env"])
    if (code["commit"], code["dirty_hash"]) != (cfg["code"]["commit"], cfg["code"]["dirty_hash"]):
        raise RuntimeError("code identity changed since run creation; start a new run instead "
                           f"(was {cfg['code']}, now {code})")
    if env["freeze_sha256"] != cfg["env"]["freeze_sha256"]:
        raise RuntimeError("environment changed since run creation; start a new run instead")
    if schemas.canonical_hash(cfg["protocol"]) != cfg["protocol_sha256"]:
        raise RuntimeError("config protocol hash mismatch: config.json was altered")
    attempt = int(st.get("attempt", 0)) + 1
    # Reconcile: any case_start without a terminal event from earlier attempts was abandoned.
    jlog = rdir / "events.jsonl"
    started, ended = {}, set()
    for ev in events.read(jlog):
        if ev.get("type") == "case_start":
            started[(ev["task_key"], ev["attempt"])] = ev
        elif ev.get("type") in ("case_end", "case_abandoned"):
            ended.add((ev["task_key"], ev["attempt"]))
    abandoned = [k for k in started if k not in ended]
    for key, att in abandoned:
        pgid = started[(key, att)].get("pgid")
        if pgid:
            try:
                os.killpg(pgid, signal.SIGKILL)  # orphaned worker of the dead runner
            except (ProcessLookupError, PermissionError):
                pass
        events.append(jlog, "case_abandoned", prefix="C", run_id=cfg["run_id"], task_key=key,
                      attempt=att, reason=f"no terminal event; prior runner state {st['state']}")
    events.append(config.GLOBAL_LOG, "run_resume", run_id=cfg["run_id"], attempt=attempt,
                  prior_state=st["state"], abandoned_cases=len(abandoned),
                  reused_cases=len(_done_keys(rdir)))
    return execute(rdir, attempt=attempt)


def abandon(rdir: Path, reason: str) -> None:
    """Close a run that cannot be resumed (e.g. code changed). Evidence is kept, not deleted."""
    cfg = load_config(rdir)
    st = read_status(rdir)
    if st["state"] == "running":
        raise RuntimeError("run is still running")
    if st["state"] in ("completed", "completed_with_failures", "abandoned"):
        raise RuntimeError(f"run already {st['state']}")
    counts = summarize_counts(rdir)
    write_manifest(rdir)
    _write_status(rdir, "abandoned", attempt=st.get("attempt", 0), counts=counts, reason=reason)
    events.append(config.GLOBAL_LOG, "run_end", run_id=cfg["run_id"], status="abandoned",
                  attempt=st.get("attempt", 0), counts=counts, reason=reason,
                  prior_state=st["state"],
                  manifest_sha256=schemas.file_sha256(rdir / "manifest.json"))


# ----------------------------------------------------------------------------- summaries
def summarize_counts(rdir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for f in (rdir / "cases").glob("*.json"):
        s = json.loads(f.read_text())["status"]
        counts[s] = counts.get(s, 0) + 1
    return counts


def write_manifest(rdir: Path) -> Path:
    cfg = load_config(rdir)
    files = {}
    for f in sorted(rdir.rglob("*")):
        if f.is_file() and f.name not in ("manifest.json", "status.json") and \
                "work" not in f.relative_to(rdir).parts[:1]:
            files[str(f.relative_to(rdir))] = schemas.file_sha256(f)
    man = {"schema": "manifest/v1", "run_id": cfg["run_id"], "created": events.now(),
           "n_cases": len(cfg["cases"]), "counts": summarize_counts(rdir), "files": files}
    path = rdir / "manifest.json"
    path.write_text(json.dumps(man, indent=1))
    return path


def verify_manifest(rdir: Path) -> list[str]:
    man = json.loads((rdir / "manifest.json").read_text())
    bad = []
    for rel, h in man["files"].items():
        f = rdir / rel
        if not f.exists() or schemas.file_sha256(f) != h:
            bad.append(rel)
    return bad


def results(rdir: Path) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted((rdir / "cases").glob("*.json"))]


def find_run(run_id: str) -> Path:
    cands = [d for d in config.RUNS.glob(f"{run_id}*") if d.is_dir()]
    if len(cands) != 1:
        raise SystemExit(f"run id {run_id!r} matches {len(cands)} runs")
    return cands[0]
