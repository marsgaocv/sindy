"""Run lifecycle: validate -> create immutable run dir -> execute cases -> resume -> summarize.

Invariants (hardened after review docs/reviews/2026-12-26-m0-harness.md)
* ``config.json`` is written once, made read-only, and its sha256 is stored in the global
  ``run_start`` event; execute/resume refuse a config whose hash no longer matches.
* An exclusive ``flock`` on ``<run>/.lock`` is held by whichever process executes, resumes or
  abandons the run, so two processes can never execute the same run concurrently.
* Workers never write into ``cases/``: each case gets a private writable directory
  ``work/<key>/`` (the rest of ``$HOME`` is read-only inside the sandbox). The runner validates
  the worker's result and writes ``cases/<key>.json`` atomically.
* Counts are derived from the config's case list: a case counts only if its key is in the
  config, its result file exists and its hash matches the latest journalled ``case_end``.
* Every case attempt gets a ``case_start`` and exactly one terminal event (``case_end`` or, after
  a hard kill, a ``case_abandoned`` written by the next ``resume``). Any exception inside a case
  is converted into a ``failed`` terminal event.
* Failed/timeout results are final scientific outcomes and are NOT retried by resume
  (retry-until-success would bias failure rates). Only cases killed by the runner's own
  interruption (or abandoned by a dead runner) are rerun.
"""
from __future__ import annotations

import fcntl
import itertools
import json
import os
import secrets
import signal
import socket
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import case_v2, config, events, gpu, sandbox, schemas

FINAL = {"completed", "failed", "unsupported", "timeout", "rejected"}
WORKER_STATUSES = {"completed", "failed", "unsupported"}
EXIT_OK, EXIT_FAILURES, EXIT_INVALID, EXIT_INTERRUPTED = 0, 1, 2, 3


class InvalidProtocol(Exception):
    pass


class RunLocked(RuntimeError):
    pass


# ----------------------------------------------------------------------------- validation
def load_protocol(path: str | Path) -> dict[str, Any]:
    try:
        p = config.load_yaml(Path(path))
    except Exception as exc:
        raise InvalidProtocol(f"unreadable protocol: {exc}") from exc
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
    cores = _parse_cores(b["cpu_cores_allowed"])
    if p["max_concurrent_jobs"] * p["threads"] > len(cores):
        raise InvalidProtocol(f"{p['max_concurrent_jobs']} jobs x {p['threads']} threads exceeds "
                              f"{len(cores)} allowed cores")
    if p["hardware"] == "gpu":
        if not gpu.idle_ids(b):
            raise InvalidProtocol("hardware: gpu but no idle allowed GPU exists right now")
        if p["max_concurrent_jobs"] > len(b.get("gpu_ids_allowed", [])):
            raise InvalidProtocol("more concurrent GPU jobs than allowed GPUs")
    if p.get("sandbox", True) and not sandbox.available():
        raise InvalidProtocol("sandbox requested but unavailable")


def expand_cases(p: dict[str, Any]) -> list[dict[str, Any]]:
    grid = p.get("grid", {})
    for n, vals in grid.items():
        if not isinstance(vals, list) or not vals:
            raise InvalidProtocol(f"grid axis {n!r} must be a non-empty list")
    names = list(grid)
    cases = []
    for system, task, mode, seed, rep, *gvals in itertools.product(
            p["systems"], p["tasks"], p.get("modes") or [None], p["seeds"],
            range(p.get("replicates", 1)), *[grid[n] for n in names]):
        params = _deep_merge(p.get("params", {}), p.get("case_params", {}).get(system, {}))
        g = dict(zip(names, gvals))
        for n, v in g.items():  # grid values override params via dotted keys, e.g. method.threshold
            if n == "preset":   # named parameter bundle from the protocol's `presets` table
                if v not in p.get("presets", {}):
                    raise InvalidProtocol(f"unknown preset {v!r}")
                params = _deep_merge(params, p["presets"][v])
                continue
            _set_dotted(params, n, v)
        flat = {"system": system, "task": task, "mode": mode, "seed": seed, **g}
        if any(all(flat.get(k, object()) == v for k, v in ex.items())
               for ex in p.get("exclude", [])):
            continue
        case = {"system": system, "task": task, "mode": mode, "seed": seed, "replicate": rep,
                "grid": g, "params": params, "dtype": p["dtype"]}
        case["case_id"] = "/".join(str(x) for x in [system, task, mode, f"s{seed}", f"r{rep}",
                                                    *[f"{n}={v}" for n, v in g.items()]]
                                   if x is not None)
        cases.append(case)
    ids = [c["case_id"] for c in cases]
    if len(set(ids)) != len(ids):
        raise InvalidProtocol("duplicate case ids after expansion")
    return cases


def _deep_merge(a: dict, b: dict) -> dict:
    out = json.loads(json.dumps(a))
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) \
            else json.loads(json.dumps(v))
    return out


def _set_dotted(d: dict, dotted: str, value: Any) -> None:
    *head, last = dotted.split(".")
    for h in head:
        d = d.setdefault(h, {})
    d[last] = value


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


def verify_config(rdir: Path) -> None:
    """The config file must match the hash journalled at creation (tamper check)."""
    starts = [e for e in events.iter_events(config.GLOBAL_LOG, "run_start")
              if e.get("run_id") == rdir.name]
    if len(starts) != 1:
        raise RuntimeError(f"expected exactly one run_start event for {rdir.name}, "
                           f"found {len(starts)}")
    if schemas.file_sha256(rdir / "config.json") != starts[0]["config_sha256"]:
        raise RuntimeError("config.json does not match the journalled config_sha256 (tampered)")


@contextmanager
def run_lock(rdir: Path):
    fd = os.open(rdir / ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RunLocked(f"run {rdir.name} is locked by another process") from exc
        yield
    finally:
        os.close(fd)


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
def verified_results(rdir: Path, cfg: dict | None = None) -> dict[str, dict]:
    """Final results for config keys whose file hash matches the latest journalled case_end."""
    cfg = cfg or load_config(rdir)
    ends: dict[str, dict] = {}
    for ev in events.iter_events(rdir / "events.jsonl", "case_end"):
        ends[ev["task_key"]] = ev
    out = {}
    for key in (c["task_key"] for c in cfg["cases"]):
        ev = ends.get(key)
        f = rdir / "cases" / f"{key}.json"
        if ev and ev["status"] in FINAL and f.exists() and \
                schemas.file_sha256(f) == ev["result_sha256"]:
            out[key] = ev
    return out


def execute(rdir: Path, attempt: int = 1) -> int:
    with run_lock(rdir):
        verify_config(rdir)
        return _execute_locked(rdir, attempt)


def _execute_locked(rdir: Path, attempt: int) -> int:
    cfg = load_config(rdir)
    p = cfg["protocol"]
    b = config.budget()
    jlog = rdir / "events.jsonl"
    done = verified_results(rdir, cfg)
    todo = [c for c in cfg["cases"] if c["task_key"] not in done]
    if attempt > 1:
        for c in cfg["cases"]:
            if c["task_key"] in done:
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
                    try:
                        os.killpg(pr.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

    main_thread = threading.current_thread() is threading.main_thread()
    if main_thread:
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

    def run_one(case: dict) -> str:
        if stop.is_set():
            return "skipped"
        with slot_lock:
            slot = slots.pop()
        reservation = None
        started = False
        key = case["task_key"]
        t0 = time.perf_counter()

        def start_event(**kw):
            nonlocal started
            events.append(jlog, "case_start", prefix="C", run_id=cfg["run_id"], task_key=key,
                          case_id=case["case_id"], attempt=attempt, **kw)
            started = True

        core_locks: list[int] = []
        try:
            my_cores = cores[slot * p["threads"]:(slot + 1) * p["threads"]]
            v2 = case_v2.config_of(case)             # SINDy-Bench v2 rules (harness/case_v2.py)
            if v2 is not None:                       # host-wide exclusive cores across runs
                got, core_locks = case_v2.claim_cores(cores, p["threads"])
                my_cores = got or my_cores
            wdir = rdir / "work" / key
            wdir.mkdir(parents=True, exist_ok=True)
            (wdir / ".tmp").mkdir(exist_ok=True)
            env = sandbox.scrubbed_env({
                "PYTHONPATH": str(config.ROOT), "PYTHONHASHSEED": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
                "XDG_CACHE_HOME": str(wdir / ".cache"), "MPLCONFIGDIR": str(wdir / ".mpl"),
                "TMPDIR": str(wdir / ".tmp"),
                **{k: str(p["threads"]) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                  "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}})
            gpu_id = None
            if p["hardware"] == "gpu":
                reservation = gpu.acquire(b, wait_s=timeout, stop=stop)
                if reservation is None:
                    start_event()
                    st = "interrupted" if stop.is_set() else "failed"
                    return _finish(rdir, cfg, case, attempt, st,
                                   "no idle GPU became available within the case timeout",
                                   0.0, None)
                gpu_id = reservation.index
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""
            out_path = wdir / f"result.a{attempt}.json"
            inp = {"run_id": cfg["run_id"], "task_key": key, "case": case,
                   "protocol_id": p["protocol_id"], "output_dir": str(wdir),
                   "artifact_dir": str(wdir / "artifacts"), "attempt": attempt}
            isolate = bool(v2 and v2.get("worker_isolation"))
            if isolate:
                if not use_sandbox:
                    raise RuntimeError("bench_v2 worker_isolation requires sandbox: true")
                inp["case"] = case_v2.worker_case(case)
            prep = None
            if reg.get("bench"):
                from . import bench_bridge
            if reg.get("bench") and bench_bridge.applies(case):
                prep = bench_bridge.prepare(case, wdir / "artifacts")
                inp["spec"] = prep["spec"]
            inp_path = wdir / f"input.a{attempt}.json"
            inp_path.write_text(json.dumps(inp))
            cmd = [py, str(config.ROOT / reg["script"]), *reg.get("args", []),
                   "--input", str(inp_path), "--output", str(out_path)]
            cmd = ["taskset", "-c", ",".join(map(str, my_cores)), *cmd]
            if use_sandbox and isolate:
                cmd = sandbox.wrap(cmd, writable=[], isolate=case_v2.isolation(rdir, wdir))
            elif use_sandbox:
                cmd = sandbox.wrap(cmd, writable=[wdir])
            log_base = rdir / "logs" / f"{key}.a{attempt}"
            with open(f"{log_base}.out", "w") as fo, open(f"{log_base}.err", "w") as fe:
                pr = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env, cwd=wdir,
                                      start_new_session=True)
                with plock:
                    procs[key] = pr
                start_event(cores=my_cores, gpu=gpu_id, pgid=pr.pid)
                tinfo = None
                try:
                    if v2 is not None:               # CPU accounting and the v2 timeout rule
                        rc, timed_out, tinfo = case_v2.wait(
                            pr, timeout, rule=v2.get("timeout_rule", "cpu"),
                            backstop_factor=float(v2.get("wall_backstop_factor", 3.0)))
                    else:
                        rc = pr.wait(timeout=timeout)
                        timed_out = False
                except subprocess.TimeoutExpired:
                    os.killpg(pr.pid, signal.SIGKILL)
                    pr.wait()
                    rc, timed_out = -9, True
                finally:
                    with plock:
                        procs.pop(key, None)
            wall = time.perf_counter() - t0

            def fin(*a, _tinfo=tinfo):               # v2 timings ride along (None: v1 path)
                return _finish(*a, timings_extra=_tinfo)
            if timed_out and tinfo is not None:
                return fin(rdir, cfg, case, attempt, "timeout",
                           case_v2.timeout_reason(tinfo), wall, None)
            if timed_out:
                return fin(rdir, cfg, case, attempt, "timeout", f"exceeded {timeout}s", wall,
                           None)
            if stop.is_set() and rc in (-signal.SIGTERM, 128 + signal.SIGTERM, -signal.SIGINT):
                # killed by our own interruption: not a scientific outcome, rerun on resume
                return fin(rdir, cfg, case, attempt, "interrupted",
                           "runner received signal", wall, None)
            result = None
            if out_path.exists():
                try:
                    result = json.loads(out_path.read_text())
                    schemas.validate_case_result(result)
                    if result["task_key"] != key:
                        raise ValueError("task_key mismatch")
                    if result["status"] not in WORKER_STATUSES:
                        raise ValueError(f"worker may not report status {result['status']!r}")
                except Exception as exc:
                    return fin(rdir, cfg, case, attempt, "failed",
                               f"invalid worker result: {exc}", wall, None)
            if result is None:
                tail = Path(f"{log_base}.err").read_bytes()[-500:].decode("utf-8", "replace")
                return fin(rdir, cfg, case, attempt, "failed",
                           f"worker exited {rc} without result; stderr tail: {tail}", wall,
                           None)
            if prep is not None:
                from . import bench_bridge
                try:
                    result["metrics"].update(bench_bridge.score(prep, result))
                except Exception as exc:  # scoring failure is visible, never silent
                    return fin(rdir, cfg, case, attempt, "failed",
                               f"scoring error: {type(exc).__name__}: {exc}", wall, result)
            return fin(rdir, cfg, case, attempt, result["status"], result.get("failure_reason"),
                       wall, result)
        except Exception as exc:
            if not started:
                start_event()
            return _finish(rdir, cfg, case, attempt, "failed",
                           f"harness error: {type(exc).__name__}: {exc}\n"
                           f"{traceback.format_exc()[-800:]}", time.perf_counter() - t0, None)
        finally:
            case_v2.release_cores(core_locks)
            if reservation is not None:
                reservation.release()
            with slot_lock:
                slots.append(slot)

    try:
        with ThreadPoolExecutor(max_workers=n_slots) as ex:
            list(ex.map(run_one, todo))
    finally:
        if main_thread:
            for s, h in old.items():
                signal.signal(s, h)
    counts = summarize_counts(rdir, cfg)
    if stop.is_set() or sum(counts.values()) < len(cfg["cases"]):
        _write_status(rdir, "interrupted", attempt=attempt, counts=counts)
        events.append(config.GLOBAL_LOG, "run_interrupted", run_id=cfg["run_id"],
                      attempt=attempt, counts=counts,
                      reason="signal" if stop.is_set() else "cases without final result")
        return EXIT_INTERRUPTED
    status = "completed" if counts.get("completed", 0) + counts.get("unsupported", 0) == len(
        cfg["cases"]) else "completed_with_failures"
    write_manifest(rdir)
    _write_status(rdir, status, attempt=attempt, counts=counts)
    events.append(config.GLOBAL_LOG, "run_end", run_id=cfg["run_id"], status=status,
                  attempt=attempt, counts=counts,
                  manifest_sha256=schemas.file_sha256(rdir / "manifest.json"))
    return EXIT_OK if status == "completed" else EXIT_FAILURES


def _finish(rdir, cfg, case, attempt, status, reason, wall, result,
            timings_extra: dict | None = None) -> str:
    key = case["task_key"]
    if result is None:
        result = {"schema": "case_result/v1", "task_key": key, "status": status,
                  "failure_reason": reason, "metrics": {}, "timings": {}, "provenance": {}}
    result["status"] = status
    result["failure_reason"] = reason
    result.setdefault("timings", {})["harness_wall_s"] = wall
    if timings_extra is not None:                # SINDy-Bench v2: CPU time, host load, timeout
        result["timings"].update(timings_extra)
    result["case"] = case
    result["attempt"] = attempt
    jlog = rdir / "events.jsonl"
    if status == "interrupted":
        # Not a final result: nothing written into cases/, so resume reruns it.
        events.append(jlog, "case_end", prefix="C", run_id=cfg["run_id"], task_key=key,
                      status=status, result_sha256="none", attempt=attempt, reason=reason)
        return status
    path = rdir / "cases" / f"{key}.json"
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(result, indent=1, default=str))
    os.replace(tmp, path)
    events.append(jlog, "case_end", prefix="C", run_id=cfg["run_id"], task_key=key,
                  case_id=case["case_id"], status=status, attempt=attempt,
                  result_sha256=schemas.file_sha256(path), reason=(reason or "")[:2000],
                  wall_s=wall)
    return status


def _parse_cores(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    avail = os.sched_getaffinity(0)
    return [c for c in out if c in avail]


# ----------------------------------------------------------------------------- resume
def _kill_orphan(pgid: int, key: str) -> None:
    """Kill a stale worker group only if its leader still looks like our worker (pid reuse)."""
    try:
        cmdline = Path(f"/proc/{pgid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return
    if key in cmdline:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def resume(rdir: Path) -> int:
    with run_lock(rdir):
        verify_config(rdir)
        cfg = load_config(rdir)
        st = read_status(rdir)
        if st["state"] == "running":
            raise RuntimeError(f"run {cfg['run_id']} is still running (pid {st['pid']})")
        if st["state"] in ("completed", "completed_with_failures", "abandoned"):
            print(f"run {cfg['run_id']} already {st['state']}; nothing to resume")
            return EXIT_OK
        code = config.code_identity()
        env = config.env_identity(cfg["adapter_spec"]["env"])
        if (code["commit"], code["dirty_hash"]) != (cfg["code"]["commit"],
                                                    cfg["code"]["dirty_hash"]):
            raise RuntimeError("code identity changed since run creation; start a new run "
                               f"instead (was {cfg['code']}, now {code})")
        if env["freeze_sha256"] != cfg["env"]["freeze_sha256"]:
            raise RuntimeError("environment changed since run creation; start a new run instead")
        attempt = int(st.get("attempt", 0)) + 1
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
                _kill_orphan(pgid, key)
            events.append(jlog, "case_abandoned", prefix="C", run_id=cfg["run_id"],
                          task_key=key, attempt=att,
                          reason=f"no terminal event; prior runner state {st['state']}")
        events.append(config.GLOBAL_LOG, "run_resume", run_id=cfg["run_id"], attempt=attempt,
                      prior_state=st["state"], abandoned_cases=len(abandoned),
                      reused_cases=len(verified_results(rdir, cfg)))
        return _execute_locked(rdir, attempt)


def abandon(rdir: Path, reason: str) -> None:
    """Close a run that cannot be resumed (e.g. code changed). Evidence is kept, not deleted."""
    with run_lock(rdir):
        cfg = load_config(rdir)
        st = read_status(rdir)
        if st["state"] == "running":
            raise RuntimeError("run is still running")
        if st["state"] in ("completed", "completed_with_failures", "abandoned"):
            raise RuntimeError(f"run already {st['state']}")
        counts = summarize_counts(rdir, cfg)
        write_manifest(rdir)
        _write_status(rdir, "abandoned", attempt=st.get("attempt", 0), counts=counts,
                      reason=reason)
        events.append(config.GLOBAL_LOG, "run_end", run_id=cfg["run_id"], status="abandoned",
                      attempt=st.get("attempt", 0), counts=counts, reason=reason,
                      prior_state=st["state"],
                      manifest_sha256=schemas.file_sha256(rdir / "manifest.json"))


# ----------------------------------------------------------------------------- summaries
def summarize_counts(rdir: Path, cfg: dict | None = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ev in verified_results(rdir, cfg).values():
        counts[ev["status"]] = counts.get(ev["status"], 0) + 1
    return counts


def write_manifest(rdir: Path) -> Path:
    cfg = load_config(rdir)
    files = {}
    for f in sorted(rdir.rglob("*")):
        rel = f.relative_to(rdir)
        if f.is_file() and f.name not in ("manifest.json", "status.json", ".lock") and \
                rel.parts[0] != "work":
            files[str(rel)] = schemas.file_sha256(f)
    man = {"schema": "manifest/v1", "run_id": cfg["run_id"], "created": events.now(),
           "n_cases": len(cfg["cases"]), "counts": summarize_counts(rdir, cfg), "files": files}
    path = rdir / "manifest.json"
    path.write_text(json.dumps(man, indent=1))
    return path


def verify_manifest(rdir: Path) -> list[str]:
    man = json.loads((rdir / "manifest.json").read_text())
    return [rel for rel, h in man["files"].items()
            if not (rdir / rel).exists() or schemas.file_sha256(rdir / rel) != h]


def quarantines(run_id: str) -> list[dict]:
    """Quarantine events for a run. They live in the global journal, so a completed run's own
    files (and its manifest) are never rewritten."""
    return [ev for ev in events.read(config.GLOBAL_LOG)
            if ev.get("type") == "case_quarantined" and ev.get("run_id") == run_id]


def quarantine(rdir: Path, case_glob: str, reason: str) -> list[str]:
    import fnmatch
    cfg = load_config(rdir)
    ids = sorted(json.loads((rdir / "cases" / f"{k}.json").read_text())["case"]["case_id"]
                 for k in verified_results(rdir, cfg))
    hit = [c for c in ids if fnmatch.fnmatchcase(c, case_glob)]
    if not hit:
        raise SystemExit(f"no case of {cfg['run_id']} matches {case_glob!r}")
    events.append(config.GLOBAL_LOG, "case_quarantined", run_id=cfg["run_id"],
                  case_glob=case_glob, case_ids=hit, reason=reason)
    return hit


def results(rdir: Path) -> list[dict]:
    """Verified case results. Quarantined cases are returned with ``quarantine`` set (reason);
    consumers must report them, never score them silently."""
    cfg = load_config(rdir)
    keys = verified_results(rdir, cfg)
    q = {}
    for ev in quarantines(cfg["run_id"]):
        for c in ev["case_ids"]:
            q[c] = ev["reason"]
    out = []
    for k in sorted(keys):
        r = json.loads((rdir / "cases" / f"{k}.json").read_text())
        if r["case"]["case_id"] in q:
            r["quarantine"] = q[r["case"]["case_id"]]
        out.append(r)
    return out


def find_run(run_id: str) -> Path:
    cands = [d for d in config.RUNS.glob(f"{run_id}*") if d.is_dir()]
    if len(cands) != 1:
        raise SystemExit(f"run id {run_id!r} matches {len(cands)} runs")
    return cands[0]
