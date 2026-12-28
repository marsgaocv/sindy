"""Command-line runner: doctor, status, test, bench, resume, compare, report, validate, ci."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from . import config, events, gpu, runs, sandbox, schemas


# ----------------------------------------------------------------------------- doctor
def cmd_doctor(args) -> int:
    rep: dict = {"ts": events.now(), "code": config.code_identity(), "envs": {}, "problems": []}
    lockdir = config.ROOT / "envs"
    for name, spec in config.envs().items():
        py = spec["python"]
        if not Path(py).exists():
            rep["problems"].append(f"env {name}: missing interpreter {py}")
            continue
        probe = ("import importlib,json,sys;out={}\n"
                 f"for m in {spec['probe']!r}:\n"
                 "  try:\n    mod=importlib.import_module(m);"
                 "out[m]={'version':getattr(mod,'__version__','?'),'file':getattr(mod,'__file__','?')}\n"
                 "  except Exception as e: out[m]={'error':repr(e)}\n"
                 "print(json.dumps(out))")
        r = subprocess.run([py, "-c", probe], capture_output=True, text=True,
                           cwd="/")  # cwd=/ so no local package shadows the import
        mods = json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr[-300:]}
        ident = config.env_identity(name)
        lock = lockdir / f"{name}.txt"
        drift = None
        if lock.exists():
            drift = lock.read_text() != ident["freeze"]
            if drift:
                rep["problems"].append(f"env {name}: pip freeze differs from envs/{name}.txt")
        if args.write_locks:
            lockdir.mkdir(exist_ok=True)
            lock.write_text(ident["freeze"])          # identity record (exact pip freeze)
            # Installable lock (review R-1): `pip freeze` can emit `pkg @ file:///conda-build/...`
            # URLs that do not exist on other machines; `pip list --format=freeze` gives name==ver.
            inst = subprocess.run([config.env_python(name), "-m", "pip", "list",
                                   "--format=freeze"], capture_output=True, text=True).stdout
            (lockdir / f"{name}.install.txt").write_text(inst)
            drift = False
        rep["envs"][name] = {"python": ident["python"], "freeze_sha256": ident["freeze_sha256"],
                             "modules": mods, "lock_drift": drift}
        for m, info in mods.items():
            if isinstance(info, dict) and "error" in info:
                rep["problems"].append(f"env {name}: cannot import {m}: {info['error']}")
    if "sindy-dev" in rep["envs"]:
        # candidate environment must not contain the reference package
        mods = rep["envs"]["sindy-dev"]["modules"]
        r = subprocess.run([config.env_python("sindy-dev"), "-c", "import pysindy"],
                           capture_output=True, cwd="/")
        rep["candidate_env_has_pysindy"] = r.returncode == 0
        if r.returncode == 0:
            rep["problems"].append("sindy-dev can import pysindy (reference leak)")
    rep["gpus"] = gpu.inventory()
    rep["gpus_idle_allowed"] = gpu.idle_ids(config.budget())
    rep["sandbox_available"] = sandbox.available()
    if not rep["sandbox_available"]:
        rep["problems"].append("sandbox (unshare) unavailable")
    pd = config.PRIVATE_DIR
    rep["private_dir"] = {"path": str(pd), "exists": pd.exists(),
                          "mode": oct(pd.stat().st_mode & 0o777) if pd.exists() else None,
                          "inside_tree": pd.resolve().is_relative_to(config.ROOT.resolve())}
    if rep["private_dir"]["inside_tree"]:
        rep["problems"].append("private dir is inside the working tree")
    up = config.UPSTREAM_DIR / "pysindy"
    rep["upstream"] = {"path": str(up), "exists": up.exists(),
                       "writable": os.access(up, os.W_OK) if up.exists() else None}
    if up.exists() and os.access(up, os.W_OK):
        rep["problems"].append("upstream clone is writable (should be read-only)")
    bad = validate_all(quiet=True)
    rep["journal_problems"] = bad
    rep["problems"].extend(bad)
    rep["load"] = os.getloadavg()
    out = config.ROOT / "results" / "env"
    out.mkdir(parents=True, exist_ok=True)
    (out / "doctor-latest.json").write_text(json.dumps(rep, indent=1))
    for name, e in rep["envs"].items():
        mods = ", ".join(f"{m} {v.get('version', 'ERR')}" for m, v in e["modules"].items()
                         if isinstance(v, dict))
        print(f"env {name:12s} py{e['python']}  {mods}  freeze={e['freeze_sha256']} "
              f"drift={e['lock_drift']}")
    print(f"gpus: {len(rep['gpus'])} total, idle+allowed: {rep['gpus_idle_allowed']}")
    print(f"sandbox: {rep['sandbox_available']}  private dir: {rep['private_dir']}")
    print(f"code: {rep['code']}  load: {rep['load']}")
    for prob in rep["problems"]:
        print("PROBLEM:", prob)
    print("doctor:", "OK" if not rep["problems"] else f"{len(rep['problems'])} problem(s)")
    events.append(config.GLOBAL_LOG, "doctor", problems=len(rep["problems"]),
                  report="results/env/doctor-latest.json")
    return 0 if not rep["problems"] else 1


# ----------------------------------------------------------------------------- status
def cmd_status(args) -> int:
    print((config.RESEARCH / "PROGRESS.md").read_text().strip())
    print()
    rows = []
    for d in sorted(config.RUNS.glob("R*")):
        if not (d / "status.json").exists():
            continue
        st = runs.read_status(d)
        cfg = runs.load_config(d)
        counts = runs.summarize_counts(d)
        rows.append((d.name, st["state"], f"{sum(counts.values())}/{len(cfg['cases'])}", counts))
    print(f"runs ({len(rows)}):")
    for r in rows[-args.n:]:
        flag = "  <-- needs `./h resume`" if r[1] in ("stale", "interrupted") else ""
        print(f"  {r[0]:70s} {r[1]:24s} {r[2]:>8s} {r[3]}{flag}")
    stale = [r for r in rows if r[1] in ("stale", "interrupted")]
    print(f"\nunresolved interrupted/stale runs: {len(stale)}")
    nxt = config.RESEARCH / "NEXT.md"
    print("\nNEXT.md:\n" + nxt.read_text().strip())
    return 0


# ----------------------------------------------------------------------------- test
def cmd_test(args) -> int:
    marker = {"quick": "not standard and not slow and not reference",   # docs/TESTING.md
              "standard": "not slow and not reference", "full": ""}[args.suite]
    ts = time.strftime("%Y%m%d-%H%M%S")
    outdir = config.ROOT / "results" / "tests"
    outdir.mkdir(parents=True, exist_ok=True)
    junit = outdir / f"{ts}-{args.suite}.xml"
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
           f"--junitxml={junit}", *(["-m", marker] if marker else []), *args.pytest_args]
    events.append(config.GLOBAL_LOG, "test_start", suite=args.suite, cmd=" ".join(cmd),
                  code=config.code_identity())
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=config.ROOT)
    wall = time.perf_counter() - t0
    summary = _junit_summary(junit)
    events.append(config.GLOBAL_LOG, "test_end", suite=args.suite, status="passed"
                  if r.returncode == 0 else "failed", exit_code=r.returncode, wall_s=wall,
                  junit=str(junit.relative_to(config.ROOT)), **summary)
    return r.returncode


def _junit_summary(path: Path) -> dict:
    if not path.exists():
        return {"tests": "unavailable"}
    import xml.etree.ElementTree as ET
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    return {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}


# ----------------------------------------------------------------------------- bench
def cmd_bench(args) -> int:
    try:
        rdir = runs.create(args.protocol, args.adapter, note=args.note)
    except runs.InvalidProtocol as exc:
        print(f"REJECTED: {exc}", file=sys.stderr)
        return runs.EXIT_INVALID
    print(f"run {rdir.name}", flush=True)
    rc = runs.execute(rdir)
    _print_counts(rdir)
    if rc == 0 or rc == 1:
        write_report(rdir)
    return rc


def cmd_resume(args) -> int:
    rdir = runs.find_run(args.run)
    rc = runs.resume(rdir)
    _print_counts(rdir)
    if rc in (0, 1):
        write_report(rdir)
    return rc


def cmd_quarantine(args) -> int:
    hit = runs.quarantine(runs.find_run(args.run), args.cases, args.reason)
    print(f"quarantined {len(hit)} case(s) of {args.run}: " + ", ".join(hit))
    return 0


_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b,
        ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


def cmd_verdict(args) -> int:
    """Check every case against the protocol's preregistered `expected.each_case` predicates
    (all must hold). Records a `verdict` event; exit 0 iff every case satisfies them."""
    rdir = runs.find_run(args.run)
    cfg = runs.load_config(rdir)
    exp = cfg["protocol"].get("expected", {}).get("each_case")
    if not exp:
        raise SystemExit(f"{rdir.name}: protocol declares no expected.each_case")
    preds = exp if isinstance(exp, list) else [exp]
    per, ok_all = {}, True
    res = runs.results(rdir)
    n_cases = len(runs.expand_cases(cfg["protocol"]))
    for r in res:
        cid = r["case"]["case_id"]
        if r.get("quarantine") or r["status"] != "completed":
            per[cid] = {"ok": False, "why": r.get("quarantine") or r["status"]}
            ok_all = False
            continue
        fails = []
        for pr in preds:
            v = r.get("metrics", {}).get(pr["metric"])
            if v is None or not _OPS[pr["op"]](v, pr["value"]):
                fails.append(f"{pr['metric']}={v} not {pr['op']} {pr['value']}")
        per[cid] = {"ok": not fails, "why": "; ".join(fails)}
        ok_all &= not fails
    if len(res) != n_cases:
        ok_all = False
    for cid, v in sorted(per.items()):
        print(f"{'PASS' if v['ok'] else 'FAIL'} {cid} {v['why']}")
    n_ok = sum(v["ok"] for v in per.values())
    print(f"verdict {rdir.name}: {n_ok}/{n_cases} cases satisfy {preds}")
    events.append(config.GLOBAL_LOG, "verdict", run_id=cfg["run_id"], predicates=preds,
               satisfied=n_ok, total=n_cases, ok=ok_all,
               failing=[c for c, v in per.items() if not v["ok"]])
    return 0 if ok_all else 1


def _git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def cmd_log(args) -> int:
    """Append a decision / attempt / milestone / review event to the global journal.
    Attempts keep a durable identity even when they never become an accepted commit (plan 10.1):
    pass --patch to store the diff hash and --disposition accepted|rejected|reverted|pending."""
    fields = {"summary": args.summary, "commit": _git_head()}
    for k in ("ref", "milestone", "disposition", "hypothesis", "evidence", "reviewer"):
        v = getattr(args, k)
        if v:
            fields[k] = v
    if args.patch:
        import hashlib
        data = Path(args.patch).read_bytes()
        fields["patch_sha256"] = hashlib.sha256(data).hexdigest()
        fields["patch_path"] = str(args.patch)
    if args.metrics:
        fields["metrics"] = json.loads(args.metrics)
    ev = events.append(config.GLOBAL_LOG, args.type, **fields)
    print(f"{ev['event_id']} {args.type}: {args.summary}")
    return 0


def cmd_abandon(args) -> int:
    runs.abandon(runs.find_run(args.run), args.reason)
    print(f"abandoned {args.run}: {args.reason}")
    return 0


def _print_counts(rdir: Path) -> None:
    st = runs.read_status(rdir)
    print(f"{rdir.name}: {st['state']} {runs.summarize_counts(rdir)}")
    for r in runs.results(rdir):
        if r["status"] not in ("completed",) or r.get("quarantine"):
            st = "quarantined" if r.get("quarantine") else r["status"]
            print(f"  {st:11s} {r['case']['case_id']}: "
                  f"{r.get('quarantine') or r.get('failure_reason')}")


# ----------------------------------------------------------------------------- report/compare
def _flat_metrics(r: dict) -> dict:
    out = {}
    for k, v in {**r.get("metrics", {}), **{f"t.{k}": v for k, v in r.get("timings", {}).items()}
                 }.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = v
    return out


def write_report(rdir: Path, dest: Path | None = None) -> Path:
    cfg = runs.load_config(rdir)
    res = runs.results(rdir)
    lines = [f"# Run report {cfg['run_id']}", "",
             f"- protocol: `{cfg['protocol']['protocol_id']}` sha256 `{cfg['protocol_sha256'][:12]}`",
             f"- adapter: `{cfg['adapter']}` env `{cfg['env']['env']}` freeze `{cfg['env']['freeze_sha256']}`",
             f"- code: `{cfg['code']}`",
             f"- state: `{runs.read_status(rdir)['state']}` counts `{runs.summarize_counts(rdir)}`",
             "", "| case | status | metrics | reason |", "|---|---|---|---|"]
    for r in sorted(res, key=lambda r: r["case"]["case_id"]):
        m = ", ".join(f"{k}={_fmt(v)}" for k, v in _flat_metrics(r).items())
        st = r["status"] + (" **QUARANTINED**" if r.get("quarantine") else "")
        why = r.get("quarantine") or r.get("failure_reason") or ""
        lines.append(f"| {r['case']['case_id']} | {st} | {m} | {why[:120]} |")
    path = dest or rdir / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _fmt(v) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def cmd_report(args) -> int:
    rdir = runs.find_run(args.run)
    # A finalized run's files are immutable evidence (review R-3): regenerated reports, e.g. after
    # a quarantine, go to <runs>/../reports/<run>.md instead of overwriting rdir/report.md.
    final = runs.read_status(rdir)["state"] in ("completed", "completed_with_failures", "abandoned")
    dest = config.RUNS.parent / "reports" / f"{rdir.name}.md" if final else None
    print(write_report(rdir, dest).read_text())
    return 0


def cmd_compare(args) -> int:
    base, cand = runs.find_run(args.base), runs.find_run(args.candidate)
    rb = {r["case"]["case_id"]: r for r in runs.results(base)}
    rc = {r["case"]["case_id"]: r for r in runs.results(cand)}
    lines = [f"# Compare base `{base.name}` vs candidate `{cand.name}`", "",
             "| case | base status | cand status | metric | base | cand | cand/base |",
             "|---|---|---|---|---|---|---|"]
    rows = []
    for cid in sorted(set(rb) | set(rc)):
        b, c = rb.get(cid), rc.get(cid)
        if (b and b.get("quarantine")) or (c and c.get("quarantine")):
            lines.append(f"| {cid} | QUARANTINED | QUARANTINED | | | | |")
            continue
        if b is None or c is None:
            lines.append(f"| {cid} | {b and b['status'] or 'unmeasured'} | "
                         f"{c and c['status'] or 'unmeasured'} | | | | |")
            continue
        mb, mc = _flat_metrics(b), _flat_metrics(c)
        for k in sorted(set(mb) & set(mc)):
            ratio = mc[k] / mb[k] if mb[k] not in (0, 0.0) and math.isfinite(mb[k]) else None
            rows.append({"case": cid, "metric": k, "base": mb[k], "cand": mc[k], "ratio": ratio})
            lines.append(f"| {cid} | {b['status']} | {c['status']} | {k} | {_fmt(mb[k])} | "
                         f"{_fmt(mc[k])} | {_fmt(ratio) if ratio is not None else '–'} |")
    out = config.ROOT / "results" / "compare"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{base.name}__vs__{cand.name}"
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n")
    (out / f"{stem}.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))
    return 0


def cmd_diff(args) -> int:
    """Differential test of two runs of the same protocol (paired by case id)."""
    from . import bench_bridge  # noqa: F401  (puts sindy-bench on sys.path)
    import numpy as np
    from sindy_bench import differential
    base, cand = runs.find_run(args.base), runs.find_run(args.candidate)
    rb = {r["case"]["case_id"]: r for r in runs.results(base)}
    rc = {r["case"]["case_id"]: r for r in runs.results(cand)}
    outroot = Path(args.out) if args.out else config.RUNS.parent / "differential"
    outdir = outroot / f"{base.name}__vs__{cand.name}"
    rows, counts = [], {}
    for cid in sorted(set(rb) | set(rc)):
        b, c = rb.get(cid), rc.get(cid)
        if (b and b.get("quarantine")) or (c and c.get("quarantine")):
            res = {"class": "quarantined", "reason": (b or {}).get("quarantine") or
                   (c or {}).get("quarantine")}
            counts[res["class"]] = counts.get(res["class"], 0) + 1
            rows.append((cid, res))
            continue
        if not b or not c or b["status"] != "completed" or c["status"] != "completed":
            res = {"class": "missing", "base": b and b["status"], "cand": c and c["status"]}
            counts[res["class"]] = counts.get(res["class"], 0) + 1
            differential.write_reproducer(outdir, cid, {"base_run": base.name,
                                                        "cand_run": cand.name, **res})
            rows.append((cid, res))
            continue
        ab = base / "work" / b["task_key"] / "artifacts"
        ac = cand / "work" / c["task_key"] / "artifacts"
        fb, fc = differential.input_fingerprint(ab), differential.input_fingerprint(ac)
        if fb != fc:
            res = {"class": "input_mismatch", "input_base": fb, "input_cand": fc}
        else:
            ob, oc = ab / "output.npz", ac / "output.npz"
            thr = b["case"]["params"].get("method", {}).get("optimizer", {}).get("threshold")
            res = differential.compare_coefs(differential.load_coef(ob),
                                             differential.load_coef(oc), thr,
                                             rtol=args.rtol, atol=args.atol)
            nb, nc = np.load(ob), np.load(oc)
            arrays = {}
            for key in ("deriv_pred", "forecast"):
                if key in nb.files and key in nc.files:
                    arrays[key] = differential.compare_arrays(nb[key], nc[key], rtol=args.rtol,
                                                              atol=args.atol)
                elif (key in nb.files) != (key in nc.files):
                    arrays[key] = {"class": "missing_output",
                                   "present_in": "base" if key in nb.files else "candidate"}
            res = differential.classify_case(res, arrays)
            res["input_fingerprint"] = fb
        counts[res["class"]] = counts.get(res["class"], 0) + 1
        if res["class"] != "agree":
            differential.write_reproducer(outdir, cid, {"base_run": base.name,
                                                        "cand_run": cand.name, **res})
        rows.append((cid, res))
    outdir.mkdir(parents=True, exist_ok=True)
    lines = [f"# Differential `{base.name}` vs `{cand.name}`", "",
             f"rtol={args.rtol} atol={args.atol}; counts {counts}", "",
             "| case | class | max abs coef diff | deriv | forecast | support diff |",
             "|---|---|---|---|---|---|"]
    for cid, r in rows:
        lines.append(f"| {cid} | {r['class']} | {_fmt(r.get('max_abs_coef_diff', ''))} | "
                     f"{r.get('deriv_pred', {}).get('max_rel', '')} | "
                     f"{r.get('forecast', {}).get('max_rel', '')} | "
                     f"{', '.join(r.get('support_diff_terms', []))} |")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if set(counts) <= {"agree"} else 1


# ----------------------------------------------------------------------------- validate / ci
def validate_all(quiet: bool = False) -> list[str]:
    bad: list[str] = []
    journals = [config.GLOBAL_LOG, *sorted(config.RUNS.glob("R*/events.jsonl"))]
    for j in journals:
        ids = set()
        for ev in events.read(j):
            if ev.get("type") == "corrupt_line":
                bad.append(f"{j}: corrupt line {ev['line']}")
                continue
            try:
                schemas.validate_event(ev)
            except Exception as exc:
                bad.append(f"{j}: {ev.get('event_id')}: {getattr(exc, 'message', exc)}")
            if ev.get("event_id") in ids:
                bad.append(f"{j}: duplicate event id {ev.get('event_id')}")
            ids.add(ev.get("event_id"))
    # referential integrity: every run_start has a run dir; every case file is journalled
    for ev in events.iter_events(config.GLOBAL_LOG, "run_start"):
        if not (config.RUNS / ev["run_id"]).exists():
            bad.append(f"run_start {ev['run_id']} has no run directory")
    for d in sorted(config.RUNS.glob("R*")):
        ends = {e["task_key"]: e for e in events.iter_events(d / "events.jsonl", "case_end")}
        for f in (d / "cases").glob("*.json"):
            e = ends.get(f.stem)
            if e is None or e["result_sha256"] != schemas.file_sha256(f):
                bad.append(f"{d.name}: case file {f.name} not matched by a case_end hash")
        if (d / "manifest.json").exists():
            for rel in runs.verify_manifest(d):
                bad.append(f"{d.name}: manifest mismatch {rel}")
    for pf in sorted((config.ROOT / "experiments").glob("*.yaml")):
        if pf.name == "budget.yaml":
            continue
        try:
            runs.load_protocol(pf)
        except runs.InvalidProtocol as exc:
            if "invalid" not in pf.name:  # deliberately-invalid fixtures are named *invalid*
                bad.append(f"{pf.name}: {exc}")
    if not quiet:
        for b in bad:
            print("INVALID:", b)
        print(f"validate: {len(journals)} journals, {len(bad)} problem(s)")
    return bad


def cmd_validate(args) -> int:
    return 1 if validate_all() else 0


def cmd_ci(args) -> int:
    steps = [("validate", cmd_validate(args) == 0)]
    targs = argparse.Namespace(suite=args.suite, pytest_args=[])
    steps.append((f"test:{args.suite}", cmd_test(targs) == 0))
    for name, ok in steps:
        print(f"ci step {name}: {'PASS' if ok else 'FAIL'}")
    return 0 if all(ok for _, ok in steps) else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("doctor"); s.add_argument("--write-locks", action="store_true")
    s.set_defaults(f=cmd_doctor)
    s = sub.add_parser("status"); s.add_argument("-n", type=int, default=25)
    s.set_defaults(f=cmd_status)
    s = sub.add_parser("test"); s.add_argument("--suite", default="quick",
                                               choices=["quick", "standard", "full"])
    s.add_argument("pytest_args", nargs="*"); s.set_defaults(f=cmd_test)
    s = sub.add_parser("bench"); s.add_argument("--protocol", required=True)
    s.add_argument("--adapter", required=True); s.add_argument("--note")
    s.set_defaults(f=cmd_bench)
    s = sub.add_parser("resume"); s.add_argument("--run", required=True)
    s.set_defaults(f=cmd_resume)
    s = sub.add_parser("abandon"); s.add_argument("--run", required=True)
    s.add_argument("--reason", required=True); s.set_defaults(f=cmd_abandon)
    s = sub.add_parser("verdict"); s.add_argument("--run", required=True)
    s.set_defaults(f=cmd_verdict)
    s = sub.add_parser("quarantine"); s.add_argument("--run", required=True)
    s.add_argument("--cases", required=True, help="fnmatch pattern over case ids")
    s.add_argument("--reason", required=True); s.set_defaults(f=cmd_quarantine)
    s = sub.add_parser("compare"); s.add_argument("--base", required=True)
    s.add_argument("--candidate", required=True); s.set_defaults(f=cmd_compare)
    s = sub.add_parser("diff"); s.add_argument("--base", required=True)
    s.add_argument("--candidate", required=True); s.add_argument("--rtol", type=float, default=1e-6)
    s.add_argument("--atol", type=float, default=1e-9)
    s.add_argument("--out", default=None, help="output root (default: <runs dir>/../differential)")
    s.set_defaults(f=cmd_diff)
    s = sub.add_parser("report"); s.add_argument("--run", required=True)
    s.set_defaults(f=cmd_report)
    s = sub.add_parser("log"); s.add_argument("type", choices=["decision", "attempt", "milestone", "review"])
    s.add_argument("summary"); s.add_argument("--ref"); s.add_argument("--milestone")
    s.add_argument("--disposition"); s.add_argument("--hypothesis"); s.add_argument("--evidence")
    s.add_argument("--reviewer"); s.add_argument("--patch"); s.add_argument("--metrics", help="JSON")
    s.set_defaults(f=cmd_log)
    s = sub.add_parser("validate"); s.set_defaults(f=cmd_validate)
    s = sub.add_parser("ci"); s.add_argument("--suite", default="quick")
    s.set_defaults(f=cmd_ci)
    args = ap.parse_args(argv)
    return args.f(args)
