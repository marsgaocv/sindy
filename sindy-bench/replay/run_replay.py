#!/usr/bin/env python3
"""Upstream PySINDy v2.1.0 test replay against the candidate (MASTER_PLAN §4.1 C).

    python sindy-bench/replay/run_replay.py            # primary + negative controls + diagnostic
    python sindy-bench/replay/run_replay.py --no-negative-control

Copies the read-only upstream test/ tree to a fresh temp dir, runs pytest per file and tier with
PYTHONPATH=<bridge>:<candidate src> in the replay environment (candidate env + upstream test
deps, no PySINDy), and classifies every inventory test into exactly one replay outcome.
Writes results/replay/<YYYYmmdd-HHMMSS>/. See README.md for the rules.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BRIDGE = HERE / "bridge"
sys.path.insert(0, str(BRIDGE))
import _replay_table as TBL  # noqa: E402
sys.path.insert(0, str(HERE))
from diagnoses import PASS_NOTES, diagnose  # noqa: E402

UPSTREAM = Path("/home/mars/sindy_upstream/pysindy-v2.1.0")
REPLAY_PY = Path("/home/mars/anaconda3/envs/sindy-replay/bin/python")
INV = ROOT / "research/upstream"
OUTCOMES = ("unchanged pass", "adapted pass", "failure", "intentional exclusion",
            "pending implementation", "missing environment", "upstream failure", "collection error")
# M4 gate (finding of research/upstream/REPLAY_RECONCILIATION_M4.md): M4 capabilities are
# implemented, so their failures are failures, not "pending implementation".
# M5 gate (research/upstream/REPLAY_RECONCILIATION_M5.md): M5 is merged per capability. A
# native-M5 row listed in M5_MERGED is reclassified to the disposition MERGED_M5 (implemented);
# one in M5_NOT_MERGED stays native-M5 (pending). When an M5c branch lands, move its IDs from
# M5_NOT_MERGED to M5_MERGED (nothing else changes). Every native-M5 row must be in exactly
# one of the two sets (checked in load_inventory).
M5_MERGED = {  # M5b PDE capabilities, merged at fdbe12a4
    "DAT-09", "DAT-10", "DIF-08", "DIF-10", "PDE-01", "PDE-02", "PDE-03", "PDE-04", "PDE-06",
    "PDE-07", "PDE-08", "PDE-09", "PDE-11", "PDE-M1", "PDE-M2", "PDE-M4",
    # M5c variants, merged at 74a147c7 (compat wrappers in sindy.compat.pysindy)
    "OPT-10", "OPT-13", "OPT-17", "ENS-01", "ENS-02", "ENS-03", "LIB-17", "UTL-11"}
M5_NOT_MERGED = {  # plan-only row with no upstream test; not part of the M5c compat flip
    "PR-29"}
MERGED_M5 = "native-M5 (merged)"
PENDING = {"native-M5", "native-M6"}
EXCLUDED = {"benchmark-adapter-only", "deferred", "omit-with-reason"}
M3 = {"native-M3", "compat-shim"}
IMPLEMENTED = M3 | {"native-M4", MERGED_M5}
FIXTURE_CAPS = {"UTL-14", "UTL-18"}
DIAG_FILES = ["test/test_pysindy.py"]
TIERS = {"default": [], "slow-or-notebooks": ["-m", "slow or notebooks"]}
PER_TEST_TIMEOUT, PER_FILE_TIMEOUT = 120, 600
# negative control: one deliberate small break in a *copy* of src/sindy (never the real tree)
BREAKS = {
    # M4: patterns follow the refactored code (same semantic breaks as at M3)
    "coef-scale": ("model.py", 'coef = np.array(coef, dtype=np.float64)',
                   'coef = 1.01 * np.array(coef, dtype=np.float64)'),
    "fd-scale": ("differentiation.py", "return finite_difference(x, dt, self.order, self.d, self.boundary)",
                 "return 1.01 * finite_difference(x, dt, self.order, self.d, self.boundary)"),
    # (M5c rewrote the line for sparse_ind; same single-problem threshold test)
    "stlsq-threshold-x2": ("optimizers.py", "big = np.abs(raws[k] / units[k]) >= cfg.threshold",
                           "big = np.abs(raws[k] / units[k]) >= 2 * cfg.threshold"),
    # M5: spatial derivatives x1.01 in sindy.pde.derivative_along. pde-dx-scale: finite
    # differences on non-periodic axes (PDE libraries; compat FiniteDifference along an array
    # axis is not affected, it uses the time-axis kernel that fd-scale breaks);
    # pde-spectral-scale: the spectral derivative (compat SpectralDerivative, spectral PDELibrary)
    "pde-dx-scale": ("pde.py", "    return np.moveaxis(r.reshape((n,) + rest), 0, ax)",
                     "    return 1.01 * np.moveaxis(r.reshape((n,) + rest), 0, ax)"),
    "pde-spectral-scale": (
        "pde.py", "return np.fft.irfft(np.fft.rfft(f, axis=ax) * mult.reshape(shape), n=n, axis=ax)",
        "return 1.01 * np.fft.irfft(np.fft.rfft(f, axis=ax) * mult.reshape(shape), n=n, axis=ax)"),
}


# ----------------------------------------------------------------------------- running
def tree_hash(p: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
        h.update(str(f.relative_to(p)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def prepare_workdir() -> Path:
    work = Path(tempfile.mkdtemp(prefix="sindy-replay-"))
    shutil.copytree(UPSTREAM / "test", work / "test",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(UPSTREAM / "pyproject.toml", work / "pyproject.toml")  # markers, addopts
    for p in work.rglob("*"):
        p.chmod(p.stat().st_mode | 0o200)
    return work


def env_for(src: Path, logs: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CONDA"))}
    env.update(PYTHONPATH=f"{BRIDGE}:{src}", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PATH=f"{REPLAY_PY.parent}:{env.get('PATH', '')}")
    return env


def provenance(py: Path, env: dict, work: Path) -> dict:
    code = ("import json,sys,pysindy,sindy,sklearn,pytest,numpy,scipy;"
            "print(json.dumps({'python':sys.version.split()[0],'executable':sys.executable,"
            "'pysindy_file':pysindy.__file__,'bridge':getattr(pysindy,'__replay_bridge__',False),"
            "'sindy_file':sindy.__file__,'compat_file':pysindy.__candidate__,"
            "'sklearn':sklearn.__version__,'pytest':pytest.__version__,"
            "'numpy':numpy.__version__,'scipy':scipy.__version__}))")
    r = subprocess.run([str(py), "-c", code], env=env, cwd=work, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"bridge provenance probe failed:\n{r.stderr}")
    p = json.loads(r.stdout)
    if not p["bridge"] or not p["pysindy_file"].startswith(str(BRIDGE)):
        raise SystemExit(f"pysindy did not resolve to the bridge: {p}")
    # M5-R7: record the code revision; dirty = uncommitted changes under src/ or sindy-bench/
    repo = Path(__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()
    p["commit"] = git("rev-parse", "HEAD")
    p["dirty"] = bool(git("status", "--porcelain", "--", "src", "sindy-bench"))
    return p


def run_job(py, env, work, out, file, tier):
    tag = f"{tier}__{file.replace('/', '_')}"
    env = dict(env, REPLAY_TOUCH_LOG=str(out / f"touch__{tag}.jsonl"),
               REPLAY_RESULTS_LOG=str(out / f"results__{tag}.jsonl"))
    cmd = [str(py), "-m", "pytest", file, "-p", "no:cacheprovider", "-p", "_replay_plugin",
           "-q", "-rfEs", f"--timeout={PER_TEST_TIMEOUT}", f"--junitxml={out / f'junit__{tag}.xml'}",
           *TIERS[tier]]
    t0 = time.time()
    with open(out / f"stdout__{tag}.log", "w") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        try:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=PER_FILE_TIMEOUT).returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
    return {"file": file, "tier": tier, "rc": rc, "timed_out": timed_out,
            "seconds": round(time.time() - t0, 1), "tag": tag}


def run_suite(src: Path, out: Path, files, jobs: int, label: str, extra_env=None) -> dict:
    out.mkdir(parents=True)
    work = prepare_workdir()
    env = dict(env_for(src, out), **(extra_env or {}))
    prov = provenance(REPLAY_PY, env, work)
    prov.update(label=label, workdir=str(work), candidate_src=str(src), extra_env=extra_env or {})
    before = tree_hash(UPSTREAM)
    with cf.ThreadPoolExecutor(jobs) as ex:
        futs = [ex.submit(run_job, REPLAY_PY, env, work, out, f, tier)
                for tier in TIERS for f in files]
        res = [f.result() for f in futs]
    prov["upstream_tree_sha256_before"], prov["upstream_tree_sha256_after"] = before, tree_hash(UPSTREAM)
    if before != prov["upstream_tree_sha256_after"]:
        raise SystemExit("UPSTREAM TREE CHANGED DURING REPLAY")
    shutil.rmtree(work, ignore_errors=True)
    return {"provenance": prov, "jobs": sorted(res, key=lambda r: (r["tier"], r["file"]))}


# ----------------------------------------------------------------------------- classification
def load_inventory():
    tests = [json.loads(l) for l in open(INV / "tests.jsonl")]
    val = {}
    # M3 validation, then the M4, M5 (PDE) and M5c (variants) corrections on top
    for name in ("test_link_validation_m3.jsonl", "test_link_validation_m4.jsonl",
                 "test_link_validation_m5.jsonl", "test_link_validation_m5c.jsonl"):
        p = INV / name
        if p.exists():
            for l in open(p):
                v = json.loads(l)
                val[v["id"]] = v
    disp = {}
    for l in open(INV / "capability_rows.jsonl"):
        c = json.loads(l)
        disp[c["id"]] = c.get("disposition") or c.get("target")
    m5 = {k for k, d in disp.items() if d == "native-M5"}
    if M5_MERGED & M5_NOT_MERGED or m5 != M5_MERGED | M5_NOT_MERGED:
        raise SystemExit(f"M5 merge table out of date: native-M5 rows {sorted(m5)}; merged "
                         f"{sorted(M5_MERGED)}; not merged {sorted(M5_NOT_MERGED)}")
    for k in M5_MERGED:
        disp[k] = MERGED_M5
    return tests, val, disp


def caps_of(t, val):
    v = val.get(t["id"])
    if v is not None and v.get("validated_ids"):
        return list(v["validated_ids"]), "validated"
    if v is not None and v.get("verdict") == "unlinked-from-M3":
        return list(t["capability_ids"]), "heuristic (unlinked from M3 by validation)"
    return list(t["capability_ids"]), "heuristic"


def collect_raw(out: Path, suite: dict):
    """Merge per-job logs -> {nodeid: raw}, collect errors by file, touches by nodeid."""
    raw, cerr, touches, collected, extra_info = {}, {}, collections.defaultdict(list), set(), {}
    for j in suite["jobs"]:
        rl = out / f"results__{j['tag']}.jsonl"
        recs = [json.loads(l) for l in open(rl)] if rl.exists() else []
        deselected = set()
        for r in recs:
            if r["type"] == "deselected":
                deselected.update(r["nodeids"])
        for r in recs:
            if r["type"] == "collect-error":
                cerr[r["nodeid"] or j["file"]] = r["longrepr"]
            elif r["type"] == "collected":
                collected.update(r["nodeids"])
            elif r["type"] == "report":
                d = raw.setdefault(r["nodeid"], {"phases": {}, "tier": j["tier"]})
                d["phases"][r["when"]] = r
        tl = out / f"touch__{j['tag']}.jsonl"
        if tl.exists():
            for l in open(tl):
                r = json.loads(l)
                nid = r["test"].rsplit(" (", 1)[0]
                touches[nid].append(r)
        extra_info[j["tag"]] = {"timed_out": j["timed_out"], "file": j["file"]}
    final = {}
    for nid, d in raw.items():
        ph = d["phases"]
        bad = [w for w in ("setup", "call", "teardown") if w in ph and ph[w]["outcome"] == "failed"]
        skip = [w for w in ("setup", "call") if w in ph and ph[w]["outcome"] == "skipped"]
        if bad:
            w = bad[0]
            outcome = "failed" if w == "call" else "error"
        elif skip:
            w, outcome = skip[0], "skipped"
        else:
            w, outcome = "call", "passed"
        r = ph.get(w, {})
        final[nid] = {"outcome": outcome, "when": w, "longrepr": r.get("longrepr", ""),
                      "crash": r.get("crash", ""), "tier": d["tier"],
                      "duration": round(sum(p["duration"] for p in ph.values()), 3)}
    timed_out_files = {v["file"] for v in extra_info.values() if v["timed_out"]}
    return final, cerr, touches, collected, timed_out_files


def first_lines(s, n=3):
    s = s or ""
    lines = [l for l in s.splitlines() if l.strip()]
    # prefer the "E   ..." lines pytest prints for the failing assertion
    e = [l for l in lines if l.lstrip().startswith("E ")]
    return "\n".join((e or lines[-n:])[:n])


def _by_disposition(cap, disp, why):
    d = disp.get(cap)
    if d in PENDING:
        return "pending implementation", f"{why} -> {cap} is {d}"
    if d in EXCLUDED:
        return "intentional exclusion", f"{why} -> {cap} is {d}"
    return "failure", f"{why} -> {cap} is {d} (implemented scope: compat-layer gap)"


def _touch_cap(tr, ph_caps):
    """Capability of a logged touch; compat 'of type X' errors map to X's placeholder."""
    if tr["kind"] == "compat-nyi":
        m = re.search(r"of type (\w+)", tr["name"])
        if tr["cap"] == "MOD-11" and m and m.group(1) in ph_caps:
            return ph_caps[m.group(1)], f"compat refused placeholder {m.group(1)} ({tr['name']})"
        return tr["cap"], f"compat NotImplementedError: {tr['name']}"
    return tr["cap"], f"bridge placeholder {tr['name']}"


def classify(t, raw, cerr, touches, timed_out_files, val, disp, ph_caps):
    caps, link = caps_of(t, val)
    ref = t["outcome"]
    r = raw.get(t["nodeid"])
    cand = r["outcome"] if r else "not-run"
    tch = touches.get(t["nodeid"], [])
    kinds = {x["kind"] for x in tch}
    base = {"id": t["id"], "nodeid": t["nodeid"], "file": t["file"], "tier": t["tier"],
            "reference_outcome": ref, "candidate_raw_outcome": cand, "capability_ids": caps,
            "capability_link": link, "dispositions": {c: disp.get(c) for c in caps},
            "touches": sorted({f"{x['kind']}:{x['name']}" for x in tch})[:12],
            "message": first_lines(r["longrepr"] if r else "", 6)[:1500],
            "crash": (r or {}).get("crash", "")[:500]}

    def out(o, why, **kw):
        return dict(base, replay_outcome=o, reason=why, **kw)

    if ref in ("failed", "skipped"):
        detail = "reference failed" if ref == "failed" else "reference skipped (skip preserved)"
        return out("upstream failure", f"{detail}: {t.get('outcome_reason')}; candidate raw: {cand}",
                   reference_detail=detail)
    if r is None:
        err = cerr.get(t["file"])
        if err is not None:
            m = re.search(r"No module named '([\w.]+)'", err)
            if m and m.group(1).split(".")[0] in {d.split(".")[0] for d in TBL.OPTIONAL_DEPS}:
                return out("missing environment", f"module not collected: {m.group(1)} not installed")
            return out("collection error", "module not collected: " + first_lines(err, 2))
        if t["file"] in timed_out_files:
            return out("failure", f"not run: whole-file timeout ({PER_FILE_TIMEOUT}s)")
        return out("collection error", "test id not collected (no collection error reported)")
    if "missing-env" in kinds:
        miss = sorted({x["name"] for x in tch if x["kind"] == "missing-env"})
        return out("missing environment", f"used third-party stub {miss} (raw {cand})")
    if cand == "passed":
        spur = [x for x in tch if x["kind"] in ("placeholder", "placeholder-init", "compat-nyi")]
        if spur:
            cap, why = _touch_cap(spur[0], ph_caps)
            o, why = _by_disposition(cap, disp, f"spurious pass (passed although {why})")
            return out(o, why)
        if caps and set(caps) <= FIXTURE_CAPS:
            return out("intentional exclusion", f"passed only against the bridge fixture shim "
                       f"({caps}, benchmark-only); not candidate evidence")
        return out("unchanged pass", "test body unchanged; pysindy symbols via bridge")
    # failed / error / skipped in candidate
    msg = (r["longrepr"] or "") + r["crash"]
    m = re.search(r"No module named '([\w.]+)'", msg)
    if m and m.group(1).split(".")[0] in {d.split(".")[0] for d in TBL.OPTIONAL_DEPS}:
        return out("missing environment", f"{m.group(1)} not installed (raw {cand})")
    pend = [c for c in caps if disp.get(c) in PENDING]
    # benchmark fixtures (UTL-14/18) never turn a failure into an "intentional exclusion"
    excl = [c for c in caps if disp.get(c) in EXCLUDED and c not in FIXTURE_CAPS]
    ph = [x for x in tch if x["kind"] in ("placeholder", "compat-nyi")] or \
        [x for x in tch if x["kind"] == "placeholder-init"]
    ph_note = f"; first placeholder/NYI: {_touch_cap(ph[0], ph_caps)[1]}" if ph else ""
    is_nyi = "NotImplementedError" in msg or bool(ph)
    review = not is_nyi        # a non-NotImplemented failure hidden under pending/exclusion
    if pend:
        return out("pending implementation", f"raw {cand}; capabilities {pend} are "
                   f"{sorted({disp[c] for c in pend})}{ph_note}", needs_review=review)
    if excl:
        return out("intentional exclusion", f"raw {cand}; capabilities {excl} are "
                   f"{sorted({disp[c] for c in excl})}{ph_note}", needs_review=review)
    if ph:
        cap, why = _touch_cap(ph[0], ph_caps)
        o, why = _by_disposition(cap, disp, f"raw {cand}; {why}")
        if o != "failure" and cap not in caps:
            # M5-R9 / re-review: the disposition comes only from the compat layer's own refusal
            # label, not from the test's linked capabilities -> counted as a failure (compat gap
            # or convention), never as an exclusion
            return out("failure", why + f"; {cap} comes only from the compat refusal label, not "
                       f"from the test's linked capabilities {caps} (would have been '{o}')",
                       via_compat_label=True)
        return out(o, why)
    return out("failure", f"raw {cand} with only implemented (M3/M4/M5-merged/compat) "
               f"capabilities {caps}")


def classify_suite(out: Path, suite: dict):
    tests, val, disp = load_inventory()
    ph_caps = TBL.placeholder_caps()
    raw, cerr, touches, collected, tof = collect_raw(out, suite)
    rows = [classify(t, raw, cerr, touches, tof, val, disp, ph_caps) for t in tests]
    for r in rows:
        if r["replay_outcome"] == "failure":
            r["diagnosis"] = diagnose(r)
    inv_ids = {t["nodeid"] for t in tests}
    extra = sorted((set(raw) | collected) - inv_ids)
    extra_rows = [{"nodeid": n, "candidate_raw_outcome": raw.get(n, {}).get("outcome", "collected"),
                   "message": first_lines(raw.get(n, {}).get("longrepr", ""), 3)} for n in extra]
    with open(out / "outcomes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out / "extra_collected.jsonl", "w") as f:
        for r in extra_rows:
            f.write(json.dumps(r) + "\n")
    return rows, extra_rows, cerr, disp


# ----------------------------------------------------------------------------- report
def norm_cause(r):
    s = r["crash"] or r["message"]
    s = s.splitlines()[0] if s else "(no message)"
    s = re.sub(r"0x[0-9a-f]+", "0x…", s)
    s = re.sub(r"[-+]?\d+(\.\d+)?(e[-+]?\d+)?", "#", s)
    return s[:160]


def counts(rows):
    c = collections.Counter(r["replay_outcome"] for r in rows)
    return {o: c.get(o, 0) for o in OUTCOMES}


def table(header, data):
    L = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    L += ["| " + " | ".join(str(x) for x in row) + " |" for row in data]
    return L


def m3_subsets(rows):
    any_m3 = [r for r in rows if any(d in M3 for d in r["dispositions"].values())]
    only_m3 = [r for r in rows if r["dispositions"] and all(d in M3 for d in r["dispositions"].values())]
    return any_m3, only_m3


def impl_subsets(rows):
    any_i = [r for r in rows if any(d in IMPLEMENTED for d in r["dispositions"].values())]
    only_i = [r for r in rows if r["dispositions"] and
              all(d in IMPLEMENTED for d in r["dispositions"].values())]
    return any_i, only_i


def write_report(outdir, primary, rows, extra, cerr, disp, negs=None, diag_rows=None):
    ab = [o[:12] for o in OUTCOMES]
    L = ["# Upstream test replay (PySINDy v2.1.0 tests -> candidate)", "",
         f"Run `{outdir.name}`; generated by `sindy-bench/replay/run_replay.py`. Rules: "
         "`sindy-bench/replay/README.md`. Raw per-test records: `outcomes.jsonl`; raw junit and "
         "stdout per file/tier: `primary/`.", "", "## Provenance", ""]
    for k, v in primary["provenance"].items():
        L.append(f"- {k}: `{v}`")
    L += ["", "## Jobs (one pytest process per file and tier)", ""]
    L += table(["tier", "file", "exit", "timed out", "s"],
               [[j["tier"], j["file"], j["rc"], j["timed_out"], j["seconds"]] for j in primary["jobs"]])
    c = counts(rows)
    any_m3, only_m3 = m3_subsets(rows)
    any_i, only_i = impl_subsets(rows)
    L += ["", "## Outcome denominators", ""]
    L += table(["subset", "n", *OUTCOMES],
               [["all inventory tests", len(rows), *counts(rows).values()],
                ["any M3/compat capability", len(any_m3), *counts(any_m3).values()],
                ["only M3/compat capabilities", len(only_m3), *counts(only_m3).values()],
                ["any implemented (M3/M4/M5-merged/compat) capability", len(any_i), *counts(any_i).values()],
                ["only implemented (M3/M4/M5-merged/compat) capabilities", len(only_i),
                 *counts(only_i).values()],
                *[[f"tier {tier}", len(rr), *counts(rr).values()] for tier in ("default", "slow-or-notebooks")
                  for rr in [[r for r in rows if r["tier"] == tier]]]])
    assert sum(c.values()) == len(rows)
    L += ["", f"Extra collected IDs not in the inventory: {len(extra)}"
          + ("" if not extra else " (listed in `extra_collected.jsonl`)"), ""]
    L += ["Upstream-failure split: " + ", ".join(
        f"{k}: {v}" for k, v in collections.Counter(r.get("reference_detail") for r in rows
                                                    if r["replay_outcome"] == "upstream failure").items()), ""]
    L += ["## Per file", ""]
    files = sorted({r["file"] for r in rows})
    L += table(["file", "n", *ab], [[f, len(rr), *counts(rr).values()] for f in files
                                    for rr in [[r for r in rows if r["file"] == f]]])
    L += ["", "## Per capability (a test counts under each of its linked capabilities)", ""]
    capd = collections.defaultdict(list)
    for r in rows:
        for cp in r["capability_ids"]:
            capd[cp].append(r)
    L += table(["capability", "disposition", "n", *ab],
               [[cp, disp.get(cp), len(rr), *counts(rr).values()] for cp, rr in sorted(capd.items())])
    if cerr:
        L += ["", "## Collection errors (raw)", ""]
        for k, v in sorted(cerr.items()):
            L += [f"- `{k}`: `{first_lines(v, 1)[:300]}`"]
    fails = [r for r in rows if r["replay_outcome"] == "failure"]
    L += ["", f"## `failure` cases ({len(fails)}), grouped by root cause", "",
          "Category: (a) candidate bug, (b) compat-layer gap in M3 scope, (c) documented "
          "convention difference, (d) test depends on upstream internals. Rules: `diagnoses.py`.", ""]
    L += failure_groups(fails)
    ups = [r for r in rows if r["replay_outcome"] == "unchanged pass"]
    L += [f"## `unchanged pass` cases ({len(ups)})", ""]
    L += [f"- `{r['nodeid']}` {r['capability_ids']}" + (f" — NOTE: {PASS_NOTES[r['nodeid']]}"
                                                       if r["nodeid"] in PASS_NOTES else "") for r in ups]
    L += [""]
    rev = [r for r in rows if r.get("needs_review")]
    L += [f"## Non-NotImplemented failures classified pending/exclusion by capability ({len(rev)})",
          "", "These failed for a reason other than a placeholder or compat NotImplementedError; "
          "they are classified by their capability links, but listed so no candidate defect "
          "hides behind a non-M3 link.", ""]
    for r in rev:
        L += [f"- `{r['nodeid']}` [{r['replay_outcome']}] {r['candidate_raw_outcome']}: "
              f"`{norm_cause(r)}`"]
    lab = [r for r in rows if r.get("via_compat_label")]
    L += ["", f"## Outcomes resting only on a compat refusal label ({len(lab)})", "",
          "The compat layer refused with NotImplementedError naming a capability that is not "
          "among the test's linked capabilities. Such outcomes are counted as `failure` (they "
          "are also in the failure groups above), not as exclusions (review M5-R9, re-review).",
          ""]
    for r in lab:
        L += [f"- `{r['nodeid']}` [{r['replay_outcome']}] {r['candidate_raw_outcome']}: "
              f"`{norm_cause(r)}`"]
    prim = {r["id"]: r["replay_outcome"] for r in rows}
    for brk, (neg, neg_rows, ndiag) in (negs or {}).items():
        nc = counts(neg_rows)
        f, old, new = BREAKS[brk]
        L += ["", f"## Negative control `{brk}`", "",
              f"Applied to a temporary copy of `src/sindy` (`{f}`: `{old}` -> `{new}`); candidate "
              f"imported from `{neg['provenance']['sindy_file']}`. Raw: `negative_control_{brk}/`.", ""]
        L += table(["run", *OUTCOMES], [["primary", *c.values()], ["broken copy", *nc.values()]])
        flipped = [r for r in neg_rows if prim[r["id"]] == "unchanged pass"
                   and r["replay_outcome"] != "unchanged pass"]
        gained = [r for r in neg_rows if prim[r["id"]] != "unchanged pass"
                  and r["replay_outcome"] == "unchanged pass"]
        verdict = "DETECTED the break" if flipped else "did NOT detect the break"
        L += ["", f"`unchanged pass` {c['unchanged pass']} -> {nc['unchanged pass']}: "
              f"{len(flipped)} stop passing, {len(gained)} start passing. Control {verdict}.", ""]
        for r in flipped:
            L += [f"- `{r['nodeid']}` -> {r['replay_outcome']}: `{norm_cause(r)}`"]
        if ndiag is not None and diag_rows is not None:
            dprim = {r["id"]: r["replay_outcome"] for r in diag_rows}
            dfl = [r for r in ndiag if dprim[r["id"]] == "unchanged pass"
                   and r["replay_outcome"] != "unchanged pass"]
            L += ["", f"Diagnostic test_pysindy.py run (not counted) with this break: "
                  f"{sum(v == 'unchanged pass' for v in dprim.values())} -> "
                  f"{sum(r['replay_outcome'] == 'unchanged pass' for r in ndiag)} passes "
                  f"({len(dfl)} stop passing)."]
    if diag_rows is not None:
        L += ["", "## DIAGNOSTIC ONLY: test_pysindy.py with a lazy WrappedOptimizer (not counted)", "",
              "`test/test_pysindy.py` builds `WrappedOptimizer(...)` objects in `@parametrize` "
              "lists at import. Up to M4 the compat layer raised NotImplementedError (OPT-29) in "
              "the constructor, so the primary run could not collect the module; since M5 the "
              "refusal is deferred to `fit` and the module collects (its primary outcomes are "
              "the official ones). This diagnostic run (bridge env "
              "`REPLAY_DIAGNOSTIC=lazy-wrapped`) is kept for continuity with earlier runs. Its "
              "outcomes are NOT replay results. Raw: `diagnostic_lazy_wrapped/`.", ""]
        L += table(["subset", "n", *OUTCOMES], [["test_pysindy.py (diagnostic)", len(diag_rows),
                                                *counts(diag_rows).values()]])
        L += ["", "Would-be `unchanged pass`: " + ", ".join(
            f"`{r['nodeid'].split('::')[1]}`" for r in diag_rows if r["replay_outcome"] == "unchanged pass"), ""]
        L += failure_groups([r for r in diag_rows if r["replay_outcome"] == "failure"])
        L += ["", "Would-be pending/exclusion with a non-NotImplemented failure:", ""]
        L += [f"- `{r['nodeid']}` [{r['replay_outcome']}]: `{norm_cause(r)}`"
              for r in diag_rows if r.get("needs_review")]
    (outdir / "REPLAY.md").write_text("\n".join(L) + "\n")


def failure_groups(fails):
    L, groups = [], collections.defaultdict(list)
    for r in fails:
        d = r.get("diagnosis") or diagnose(r)
        groups[(d["category"], d["root_cause"], d["needed"])].append(r)
    L += table(["category", "root cause", "n"], [[k[0], k[1], len(v)] for k, v in
                                                sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1])))])
    for (cat, cause, need), rr in sorted(groups.items(), key=lambda kv: (kv[0][0], -len(kv[1]))):
        L += ["", f"### ({cat}) {cause} — {len(rr)}", "", f"Needed: {need}" if need else "", "",
              "```", first_lines(rr[0]["message"] or rr[0]["crash"] or rr[0]["reason"], 4)[:600], "```", ""]
        L += [f"- `{r['nodeid']}` — {r['reason'][:200]}" for r in rr]
    return L


def make_broken_copy(brk: str) -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="sindy-negctl-"))
    shutil.copytree(ROOT / "src/sindy", tmp / "sindy", ignore=shutil.ignore_patterns("__pycache__"))
    f, old, new = BREAKS[brk]
    p = tmp / "sindy" / f
    s = p.read_text()
    if s.count(old) != 1:
        raise SystemExit(f"negative control: pattern for {brk} found {s.count(old)} times in {f}")
    p.write_text(s.replace(old, new))
    return tmp


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=str(ROOT / "src"), help="directory containing `sindy`")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--break", dest="brk", nargs="+", default=sorted(BREAKS), choices=sorted(BREAKS))
    ap.add_argument("--no-negative-control", action="store_true")
    ap.add_argument("--no-diagnostic", action="store_true",
                    help="skip the diagnostic lazy-WrappedOptimizer run of test_pysindy.py")
    ap.add_argument("--files", nargs="*", help="debug: restrict to these test files (partial run)")
    a = ap.parse_args()
    if not REPLAY_PY.exists():
        raise SystemExit(f"replay env missing: {REPLAY_PY} (see README.md, 'Environment')")
    outdir = Path(a.out) if a.out else ROOT / "results/replay" / time.strftime("%Y%m%d-%H%M%S")
    outdir.mkdir(parents=True, exist_ok=False)
    tests, _, _ = load_inventory()
    files = sorted({t["file"] for t in tests} |
                   {str(p.relative_to(UPSTREAM)) for p in (UPSTREAM / "test").rglob("test_*.py")})
    if a.files:
        files = a.files
    t0 = time.time()
    breaks = [] if a.no_negative_control else a.brk
    copies = {b: make_broken_copy(b) for b in breaks}
    diag_env = {"REPLAY_DIAGNOSTIC": "lazy-wrapped"}
    with cf.ThreadPoolExecutor(2 + 2 * len(breaks)) as ex:
        fp = ex.submit(run_suite, Path(a.src), outdir / "primary", files, a.jobs, "primary")
        fd = None if a.no_diagnostic else ex.submit(
            run_suite, Path(a.src), outdir / "diagnostic_lazy_wrapped", DIAG_FILES, a.jobs,
            "DIAGNOSTIC lazy WrappedOptimizer (not a replay result)", diag_env)
        fn = {b: (ex.submit(run_suite, src, outdir / f"negative_control_{b}", files, a.jobs,
                            f"negative control ({b})"),
                  None if a.no_diagnostic else ex.submit(
                      run_suite, src, outdir / f"negative_control_{b}_diagnostic", DIAG_FILES,
                      a.jobs, f"DIAGNOSTIC negative control ({b})", diag_env))
              for b, src in copies.items()}
        primary, diag = fp.result(), (fd.result() if fd else None)
        neg = {b: (x.result(), y.result() if y else None) for b, (x, y) in fn.items()}
    for d in copies.values():
        shutil.rmtree(d, ignore_errors=True)
    rows, extra, cerr, disp = classify_suite(outdir / "primary", primary)
    shutil.copy(outdir / "primary/outcomes.jsonl", outdir / "outcomes.jsonl")

    def diag_classify(sub, suite):
        return [r for r in classify_suite(outdir / sub, suite)[0] if r["file"] in DIAG_FILES]
    diag_rows = diag_classify("diagnostic_lazy_wrapped", diag) if diag else None
    negs = {b: (s_, classify_suite(outdir / f"negative_control_{b}", s_)[0],
                diag_classify(f"negative_control_{b}_diagnostic", d_) if d_ else None)
            for b, (s_, d_) in neg.items()}
    summary = {"run": outdir.name, "seconds": round(time.time() - t0, 1),
               "primary": {"provenance": primary["provenance"], "jobs": primary["jobs"],
                           "counts": counts(rows), "extra_collected": len(extra),
                           "m3_any": counts(m3_subsets(rows)[0]),
                           "m3_only": counts(m3_subsets(rows)[1])},
               "negative_controls": {b: {"break": BREAKS[b], "provenance": s_["provenance"],
                                         "counts": counts(r_),
                                         "diagnostic_counts": counts(d_) if d_ else None}
                                     for b, (s_, r_, d_) in negs.items()}}
    if diag_rows is not None:
        summary["diagnostic_lazy_wrapped"] = {"files": DIAG_FILES, "counts": counts(diag_rows)}
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    write_report(outdir, primary, rows, extra, cerr, disp, negs, diag_rows)
    for raw in outdir.glob("*/*__*"):          # raw junit / stdout / plugin / touch logs
        if raw.suffix != ".gz":
            with open(raw, "rb") as fi, gzip.open(f"{raw}.gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
            raw.unlink()
    print(json.dumps({"counts": counts(rows), "negative_controls": {
        b: v["counts"]["unchanged pass"] for b, v in summary["negative_controls"].items()}}, indent=1))
    print(f"report: {outdir / 'REPLAY.md'}")


if __name__ == "__main__":
    main()
