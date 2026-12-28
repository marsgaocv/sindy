"""Runner-side rules of SINDy-Bench protocol v2 (docs/bench/SINDY_BENCH_PROTOCOL_v2.md §3-§4).

Active only for cases carrying the opt-in parameter `bench_v2` (every v2 protocol); every other
case runs exactly as before (harness/runs.py keeps the v1 code path).

* Worker isolation (`worker_isolation: true`; review M7-R7). The worker input carries a redacted
  case (system, task, mode, dtype: no seed, parameters, grid, replicate or case id, which embeds
  the seed); the evaluator drops `data_hash` from the worker-visible spec (evaluate_v2). Inside
  the sandbox (`isolation`):
    - every module of `sindy-bench/sindy_bench` except the allowlist WORKER_MODULES is replaced
      by a stub that raises ImportError (deny by default: the generator, evaluator, scorers,
      reference scales and panel truth tables are unimportable), and its __pycache__ is hidden;
    - the runs tree is hidden except the case's own work directory (other cases' records, the
      run config with every seed, other work directories);
    - research/, experiments/ and docs/ of this checkout (catalog with data hashes and truth
      terms, reference-scale table, protocols with seed lists, generator documentation), the
      git object store, and every other checkout of the repository are hidden.
  Residual channels (documented, not closed here): the generator can be re-implemented from
  public knowledge and the adapter source is under code review; copies outside the repository's
  checkouts (e.g. files elsewhere in $HOME) stay readable (same-UID caveat of sandbox.py).
* Core allocation (M7-R19 root cause). The v1 runner pins slot k of *every* run to the k-th
  allowed core, so concurrent runs stack their workers on the same few cores (the four v1
  baseline runs put ~32 workers on cores 0-7 of the 64 allowed; CPU/wall ~ 0.25). v2 cases claim
  exclusive cores host-wide (`claim_cores`, flock per core, highest core first).
* CPU accounting and the v2 timeout rule (`timeout_rule: cpu`; review M7-R19). The worker's CPU
  time (user + system of the worker process and its reaped children) and the host load (1-min
  load average at start, end and the maximum sampled every 5 s) are recorded per case. The case
  budget `timeout_s` is counted in worker CPU seconds; a wall-clock backstop of
  `wall_backstop_factor` x timeout_s (default 3) stops a worker that does not consume CPU (hang,
  I/O stall, starvation). Both kills are `timeout` (consumed budget, failed, final, never
  retried, protocol §7). A backstop kill with CPU/wall < HOST_SUSPECT_RATIO is flagged
  `host_induced_suspect`; its disposition goes through `./h quarantine` with a reason.
"""
from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import time
from pathlib import Path

from . import config

V2_KEY = "bench_v2"
WORKER_CASE_KEYS = ("system", "task", "mode", "dtype")
WORKER_MODULES = frozenset({"variants.py"})       # sindy_bench modules adapters may import
HIDDEN_DIRS = ("research", "experiments", "docs")
OTHER_CHECKOUT_DIRS = ("sindy-bench", "research", "experiments", "docs", "results")
STUB = config.ROOT / "harness" / "masked_module.py.stub"
HOST_SUSPECT_RATIO = 0.5
LOAD_SAMPLE_S = 5.0


def config_of(case: dict) -> dict | None:
    v = (case.get("params") or {}).get(V2_KEY)
    return v if isinstance(v, dict) else None


def worker_case(case: dict) -> dict:
    """The case as an isolated worker sees it (no seed, params, grid, replicate, case id)."""
    return {**{k: case.get(k) for k in WORKER_CASE_KEYS}, "isolated": True}


def _git_dirs(root: Path) -> tuple[list[Path], Path | None]:
    """(other checkouts of this repository, git common dir); empty without git."""
    try:
        r = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=root,
                           capture_output=True, text=True, timeout=30)
        c = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=root,
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return [], None
    trees = [Path(line.split(" ", 1)[1]).resolve() for line in r.stdout.splitlines()
             if line.startswith("worktree ")] if r.returncode == 0 else []
    common = (root / c.stdout.strip()).resolve() if c.returncode == 0 and c.stdout.strip() \
        else None
    return [t for t in trees if t != root.resolve()], common


def isolation(rdir: Path, wdir: Path) -> dict:
    """Mask plan for sandbox.wrap(isolate=...): stubbed files, hidden directories and the
    directory hidden except the work-directory hole."""
    root = config.ROOT.resolve()
    wdir = Path(wdir).resolve()
    runs = Path(config.RUNS).resolve()
    results = root / "results"
    hole_parent = results if wdir.is_relative_to(results) else runs
    pkg = root / "sindy-bench" / "sindy_bench"
    files = sorted(p for p in pkg.glob("*.py") if p.name not in WORKER_MODULES)
    dirs = [root / d for d in HIDDEN_DIRS] + [pkg / "__pycache__"]
    if hole_parent != results:
        dirs.append(results)
    others, common = _git_dirs(root)
    for t in others:
        if root.is_relative_to(t):              # an enclosing checkout: hide its content dirs
            dirs += [t / d for d in OTHER_CHECKOUT_DIRS]
        else:
            dirs.append(t)
    if common is not None:
        dirs.append(common)
    dirs = sorted({d for d in dirs if d.exists() and not wdir.is_relative_to(d)
                   and not root.is_relative_to(d) and not d.is_relative_to(wdir)})
    return {"stub": STUB, "files": files, "dirs": dirs, "hole_parent": hole_parent,
            "hole": wdir}


def claim_cores(allowed: list[int], n: int, lockdir: Path | None = None
                ) -> tuple[list[int], list[int]]:
    """Claim n allowed cores exclusively across every v2 run on this host (flock per core in
    <runs>/.core_locks), scanning from the highest allowed core down so v2 workers avoid the
    low cores that v1 runs pin by slot. -> (cores, lock fds); ([], []) when fewer than n are
    free (the caller keeps the v1 slot cores)."""
    lockdir = Path(config.RUNS) / ".core_locks" if lockdir is None else lockdir
    lockdir.mkdir(parents=True, exist_ok=True)
    got, fds = [], []
    for c in sorted(allowed, reverse=True):
        fd = os.open(lockdir / f"core{c}.lock", os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        got.append(c)
        fds.append(fd)
        if len(got) == n:
            return sorted(got), fds
    release_cores(fds)
    return [], []


def release_cores(fds: list[int]) -> None:
    for fd in fds:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _proc_cpu(pid: int) -> float | None:
    """utime + stime + cutime + cstime of a live process (seconds) from /proc."""
    try:
        s = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    f = s[s.rindex(")") + 2:].split()
    return sum(int(v) for v in f[11:15]) / os.sysconf("SC_CLK_TCK")


def wait(pr: subprocess.Popen, budget_s: float, rule: str = "cpu",
         backstop_factor: float = 3.0, stop=None) -> tuple[int, bool, dict]:
    """Wait for the worker with CPU accounting. -> (returncode, timed_out, timings info).
    rule 'cpu': kill when worker CPU > budget_s or wall > backstop_factor * budget_s;
    rule 'wall': kill when wall > budget_s (the v1 rule, with CPU and load recorded)."""
    if rule not in ("cpu", "wall"):
        raise ValueError(f"unknown timeout_rule {rule!r}")
    t0 = time.monotonic()
    load0 = os.getloadavg()[0]
    load_max, t_load = load0, t0
    cpu, kind, dt = 0.0, None, 0.02
    rc = None
    while True:
        try:
            pid, status, ru = os.wait4(pr.pid, os.WNOHANG)
        except ChildProcessError:                # reaped by Popen.poll (signal handler)
            rc = pr.wait()
            break
        if pid:
            rc = os.waitstatus_to_exitcode(status)
            pr.returncode = rc
            cpu = ru.ru_utime + ru.ru_stime
            break
        c = _proc_cpu(pr.pid)
        cpu = c if c is not None else cpu
        now = time.monotonic()
        if now - t_load >= LOAD_SAMPLE_S:
            load_max, t_load = max(load_max, os.getloadavg()[0]), now
        wall = now - t0
        if rule == "cpu" and cpu > budget_s:
            kind = "cpu_budget"
        elif rule == "cpu" and wall > backstop_factor * budget_s:
            kind = "wall_backstop"
        elif rule == "wall" and wall > budget_s:
            kind = "wall"
        if kind is not None:
            try:
                os.killpg(pr.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                _, status, ru = os.wait4(pr.pid, 0)
                cpu = ru.ru_utime + ru.ru_stime
                pr.returncode = os.waitstatus_to_exitcode(status)
            except ChildProcessError:
                pr.wait()
            rc = -9
            break
        time.sleep(dt)
        dt = min(dt * 1.5, 0.5)
    wall = time.monotonic() - t0
    load1 = os.getloadavg()[0]
    info = {"worker_cpu_s": cpu, "worker_wall_s": wall,
            "cpu_wall_ratio": cpu / wall if wall > 0 else None,
            "host_load_start": load0, "host_load_end": load1,
            "host_load_max": max(load_max, load1), "timeout_rule": rule,
            "timeout_budget_s": budget_s}
    if rule == "cpu":
        info["timeout_backstop_s"] = backstop_factor * budget_s
    if kind is not None:
        info["timeout_kind"] = kind
        info["host_induced_suspect"] = bool(kind == "wall_backstop" and wall > 0 and
                                            cpu / wall < HOST_SUSPECT_RATIO)
    return rc, kind is not None, info


def timeout_reason(info: dict) -> str:
    k, cpu, wall = info["timeout_kind"], info["worker_cpu_s"], info["worker_wall_s"]
    if k == "cpu_budget":
        return (f"exceeded CPU budget {info['timeout_budget_s']}s (cpu {cpu:.1f}s, wall "
                f"{wall:.1f}s)")
    if k == "wall_backstop":
        return (f"exceeded wall backstop {info['timeout_backstop_s']}s with cpu {cpu:.1f}s "
                f"below the budget {info['timeout_budget_s']}s"
                + (" (host-induced suspect: quarantine review)"
                   if info["host_induced_suspect"] else ""))
    return f"exceeded {info['timeout_budget_s']}s (wall; cpu {cpu:.1f}s)"
