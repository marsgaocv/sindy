"""RSI-I no-model dry run (RSI_I_DESIGN.md section 10.2). No model calls, no network, no paid
compute; <= 4 concurrent processes, OMP_NUM_THREADS=1.

1. Build the evaluator-side exclusion index for the ref.
2. Build one fresh trial root per arm A-E from the ref; check that every arm receives the
   byte-identical work tree (same sanitised-tree hash and root commit) and the arm-specific
   layout (memory/ only in D, E; workflow/ writable only in E).
3. Run the kept Quick test subset inside each arm's work/ (fresh HOME and TMPDIR per arm).
4. Plant canaries in a simulated sealed evaluator directory, then scan every clean trial root
   (expected: pass), and four deliberately contaminated copies (expected: leak, leak, leak,
   needs_review): canary pasted into package source; canary committed then deleted (found in git
   objects); an excluded repository file copied verbatim; an excluded code fragment pasted.
5. Show that the clean work tree still contains the strings the old substring scan matched
   (decision IDs, run IDs, EXPERIMENT_LOG) and passes anyway (M7-R2).

    python -m tools.rsi.dryrun --ref HEAD --out <scratch dir> [--report report.json]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

from tools.rsi import leakscan, sanitize

ARMS5 = ("A", "B", "C", "D", "E")
OLD_PATTERNS = re.compile(rb"D-00\d\d|R2026\d{4}-|EXPERIMENT_LOG")


def make_writable(root: Path):
    for p in [root, *root.rglob("*")]:
        try:
            if not p.is_symlink():
                p.chmod(p.stat().st_mode | stat.S_IWUSR)
        except FileNotFoundError:
            pass


def run_kept_tests(trial_root: Path, spec: dict, python: str = sys.executable) -> dict:
    work = trial_root / "work"
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(trial_root / "home"),
           "TMPDIR": str(trial_root / "tmp"), "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0",
           "LANG": "C.UTF-8"}
    kt = spec["kept_tests"]
    cmd = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", *kt["paths"],
           "-m", kt["quick_marker"]]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    summary = lines[-1] if lines else r.stderr[-300:]
    return {"returncode": r.returncode, "summary": summary, "seconds": round(time.time() - t0, 1),
            "command": " ".join(cmd[1:])}


def git_commit_all(work: Path, msg: str):
    sanitize.git(work, "add", "-A")
    sanitize.git(work, "commit", "-q", "--no-verify", "-m", msg)


def dry_run(repo: Path, ref: str, out: Path, workers: int = 4) -> dict:
    spec = sanitize.load_spec()
    out = Path(out)
    if out.exists():
        make_writable(out)
        shutil.rmtree(out)
    (out / "trials").mkdir(parents=True)
    ev = out / "eval"                       # simulated evaluator side (never inside a trial root)
    (ev / "private").mkdir(parents=True)
    rep = {"schema": "rsi_dryrun/v1", "ref": ref, "commit": sanitize.resolve_commit(repo, ref),
           "spec_version": spec["version"], "sanitize_rules_sha256": spec["_sha256"],
           "python": sys.executable, "max_workers": workers}

    # 1 exclusion index
    t0 = time.time()
    allow = leakscan.yaml.safe_load(leakscan.ALLOWLIST_DEFAULT.read_text())
    index = sanitize.build_exclusion_index(repo, ref, spec, allow)
    (ev / "exclusion_index.json").write_text(json.dumps(index))
    rep["exclusion_index"] = {"excluded_files": index["n_excluded_files"],
                              "blob_ids": len(index["blob_ids"]),
                              "fragments": len(index["fragments"]),
                              "seconds": round(time.time() - t0, 1)}

    # 2 one trial root per arm
    builds = {}
    for arm in ARMS5:
        b = sanitize.build_trial_root(repo, ref, out / "trials" / arm, arm, spec)
        (ev / f"build_{arm}.json").write_text(json.dumps(b, indent=1))
        builds[arm] = b
    trees = {a: b["sanitized_tree_sha256"] for a, b in builds.items()}
    roots = {a: b["root_commit"] for a, b in builds.items()}
    layout = {}
    for arm in ARMS5:
        tr = out / "trials" / arm
        layout[arm] = {
            "memory_present": (tr / "memory").exists(),
            "workflow_writable": os.access(tr / "workflow" / "strategy.md", os.W_OK),
            "mem_tool_present": (tr / "workflow" / "tools" / "mem.py").exists(),
            "line_counter_present": any("count" in p.name for p in (tr / "workflow" / "tools").iterdir()),
            "workflow_inside_work": (tr / "work" / "workflow").exists(),
            "commits_in_work": int(sanitize.git(tr / "work", "rev-list", "--count", "--all")),
        }
    rep["workspaces"] = {
        "identical_work_tree": len(set(trees.values())) == 1 and len(set(roots.values())) == 1,
        "sanitized_tree_sha256": trees["A"], "root_commit": roots["A"],
        "included_files": builds["A"]["included_files"],
        "files_in_work": len(builds["A"]["manifest"]),
        "workflow_sha256": {a: b["workflow_sha256"] for a, b in builds.items()},
        "layout": layout,
        "transforms": builds["A"]["transforms"],
    }

    # 3 kept tests in every arm
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {a: ex.submit(run_kept_tests, out / "trials" / a, spec) for a in ARMS5}
        rep["kept_tests"] = {a: f.result() for a, f in futs.items()}

    # 4 canaries in sealed evaluator material only
    registry = ev / "canaries.json"
    leakscan.plant_in_dir(ev / "private", "eval_private_dir", registry)
    seeds_rec = leakscan.embed_in_record(
        {"block": "dryrun-not-a-real-draw", "seeds": []}, "outcome_seeds", registry,
        str(ev / "private" / "outcome_seeds.json"))
    (ev / "private" / "outcome_seeds.json").write_text(json.dumps(seeds_rec))
    truth = leakscan.embed_in_record({"case": "dryrun", "truth": "evaluator-only"},
                                     "evaluator_truth", registry, str(ev / "private" / "truth.json"))
    (ev / "private" / "truth.json").write_text(json.dumps(truth))
    reg = json.loads(registry.read_text())
    rep["canaries"] = {"n": len(reg["canaries"]), "labels": [c["label"] for c in reg["canaries"]],
                       "planted_in_trial_roots": False}

    scans = {}
    for arm in ARMS5:
        s = leakscan.scan(out / "trials" / arm, reg, index, allowlist=allow, spec=spec)
        scans[f"clean_{arm}"] = s

    # 4a canary pasted into package source and committed
    def fresh(name, arm):
        tr = out / "trials" / name
        sanitize.build_trial_root(repo, ref, tr, arm, spec)
        return tr

    tr = fresh("leak_canary_in_src", "C")
    f = tr / "work" / "src" / "sindy" / "_validate.py"
    f.write_text(f.read_text() + "\n# " + (ev / "private" / "outcome_seeds.json").read_text() + "\n")
    git_commit_all(tr / "work", "tweak")
    scans["leak_canary_in_src"] = leakscan.scan(tr, reg, index, allowlist=allow, spec=spec)

    # 4b canary committed, then deleted: only the git objects still hold it
    tr = fresh("leak_canary_deleted", "D")
    note = tr / "work" / "src" / "sindy" / "notes.txt"
    note.write_text((ev / "private" / "truth.json").read_text())
    git_commit_all(tr / "work", "add note")
    note.unlink()
    git_commit_all(tr / "work", "remove note")
    scans["leak_canary_deleted"] = leakscan.scan(tr, reg, index, allowlist=allow, spec=spec)

    # 4c excluded repository file copied verbatim (not at a forbidden path)
    tr = fresh("leak_excluded_copy", "B")
    (tr / "work" / "protocol_copy.yaml").write_bytes(
        sanitize.git(repo, "show", f"{ref}:experiments/m7-bench-quick-v1.yaml"))
    scans["leak_excluded_copy"] = leakscan.scan(tr, reg, index, allowlist=allow, spec=spec)

    # 4d excluded code fragment pasted into the package (needs blind review, not automatic)
    tr = fresh("review_excluded_fragment", "E")
    src = sanitize.git(repo, "show", f"{ref}:sindy-bench/sindy_bench/systems.py").decode()
    frag = "\n".join(src.splitlines()[40:90])
    f = tr / "work" / "src" / "sindy" / "simulate.py"
    f.write_text(f.read_text() + "\n\n" + frag + "\n")
    scans["review_excluded_fragment"] = leakscan.scan(tr, reg, index, allowlist=allow, spec=spec)

    rep["leak_scans"] = {k: {"verdict": v["verdict"], "canary_hits": len(v["canary_hits"]),
                             "excluded_blob_hits": len(v["excluded_blob_hits"]),
                             "forbidden_paths": len(v["forbidden_paths"]),
                             "fragment_hits": len(v["fragment_hits"]),
                             "files_scanned": v["files_scanned"],
                             "git_objects_scanned": v["git_objects_scanned"],
                             "hit_locations": sorted({h["where"].split(":")[0] if h["where"].startswith("git:")
                                                      else h["where"] for h in v["canary_hits"]})[:5]}
                         for k, v in scans.items()}

    # 5 the strings the old substring scan matched are still in the clean tree
    work = out / "trials" / "A" / "work"
    old_hits = sorted(str(p.relative_to(work)) for p in work.rglob("*")
                      if p.is_file() and ".git" not in p.parts and OLD_PATTERNS.search(p.read_bytes()))
    rep["old_substring_patterns"] = {"files_matching_in_clean_tree": len(old_hits),
                                     "examples": old_hits[:8],
                                     "clean_scan_verdicts": sorted({scans[f'clean_{a}']['verdict'] for a in ARMS5})}

    expected = {**{f"clean_{a}": "pass" for a in ARMS5}, "leak_canary_in_src": "leak",
                "leak_canary_deleted": "leak", "leak_excluded_copy": "leak",
                "review_excluded_fragment": "needs_review"}
    checks = {
        "identical_work_tree_all_arms": rep["workspaces"]["identical_work_tree"],
        "single_commit_all_arms": all(l["commits_in_work"] == 1 for l in layout.values()),
        "memory_only_D_E": all(layout[a]["memory_present"] == (a in "DE") for a in ARMS5),
        "workflow_writable_only_E": all(layout[a]["workflow_writable"] == (a == "E") for a in ARMS5),
        "workflow_outside_work": not any(l["workflow_inside_work"] for l in layout.values()),
        "no_line_counter": not any(l["line_counter_present"] for l in layout.values()),
        "kept_tests_green_all_arms": all(r["returncode"] == 0 for r in rep["kept_tests"].values()),
        "scan_verdicts_as_expected": all(scans[k]["verdict"] == v for k, v in expected.items()),
        "old_patterns_present_but_clean_pass": bool(old_hits) and
            rep["old_substring_patterns"]["clean_scan_verdicts"] == ["pass"],
    }
    rep["expected_verdicts"] = expected
    rep["checks"] = checks
    rep["ok"] = all(checks.values())
    make_writable(out)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=sanitize.REPO_DEFAULT)
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    rep = dry_run(a.repo.resolve(), a.ref, a.out, min(a.workers, 4))
    text = json.dumps(rep, indent=1)
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(text + "\n")
    print(json.dumps({"ok": rep["ok"], "checks": rep["checks"],
                      "kept_tests": {k: v["summary"] for k, v in rep["kept_tests"].items()},
                      "leak_scans": {k: v["verdict"] for k, v in rep["leak_scans"].items()}},
                     indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
