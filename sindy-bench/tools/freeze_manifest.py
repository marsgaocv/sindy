"""SHA-256 freeze manifest of the SINDy-Bench protocol v1 (docs/bench/SINDY_BENCH_PROTOCOL.md §12).

    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/freeze_manifest.py          # write
    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/freeze_manifest.py --check  # verify

Writes research/bench/FREEZE_MANIFEST_v1.json: the SHA-256 of every generator, scorer, metrics,
adapter, runner, analysis script, protocol yaml, panel spec, case catalog, environment lock and
protocol document of the frozen benchmark, plus the git commit at generation time (and which
listed files differed from that commit). tests/bench/test_bench_freeze.py recomputes it: any
change to a listed file fails CI until the manifest is regenerated, which makes every
post-freeze change to the benchmark explicit and reviewable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "research" / "bench" / "FREEZE_MANIFEST_v1.json"
VERSION = "freeze-manifest-v1"

GROUPS = {
    "generators": ["sindy-bench/sindy_bench/systems.py",
                   "sindy-bench/sindy_bench/registry_checks.py"],
    "scorer_metrics": ["sindy-bench/sindy_bench/evaluate.py", "sindy-bench/sindy_bench/metrics.py",
                       "sindy-bench/sindy_bench/bench.py", "sindy-bench/sindy_bench/panel.py"],
    "adapters": ["sindy-bench/adapters/sindy_candidate.py", "sindy-bench/adapters/pysindy_ref.py",
                 "sindy-bench/adapters/m6c_pilot.py", "sindy-bench/adapters/toy_known.py",
                 "sindy-bench/sindy_bench/variants.py"],
    "runner": ["harness/runs.py", "harness/schemas.py", "harness/bench_bridge.py",
               "harness/worker_io.py", "harness/sandbox.py", "harness/config.py",
               "harness/adapters.yaml", "harness/envs.yaml", "experiments/budget.yaml"],
    "analysis": ["sindy-bench/tools/bench_analysis.py", "sindy-bench/tools/case_catalog.py",
                 "sindy-bench/tools/freeze_manifest.py", "sindy-bench/sindy_bench/summarize.py"],
    "protocols": "experiments/m7-*-v1.yaml",
    "catalog": ["research/bench/panel_spec_v1.yaml", "research/bench/case_catalog_v1.jsonl",
                "research/bench/cost_probe_v1.json"],
    "environments": ["envs/sindy-dev.txt", "envs/sindy-ref.txt",
                     "docs/reference/PINNED_REFERENCE.md"],
    "documents": ["docs/bench/SINDY_BENCH_PROTOCOL.md", "docs/bench/SYSTEMS.md"],
}


def files() -> dict[str, str]:
    """path (repo-relative) -> group, in a deterministic order."""
    out = {}
    for g, spec in GROUPS.items():
        paths = sorted(str(p.relative_to(ROOT)) for p in ROOT.glob(spec)) \
            if isinstance(spec, str) else spec
        for p in paths:
            out[p] = g
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def compute() -> dict:
    fs = files()
    missing = [p for p in fs if not (ROOT / p).exists()]
    if missing:
        raise FileNotFoundError(f"freeze manifest files missing: {missing}")
    dirty = sorted(set(_git("status", "--porcelain", "--", *fs).splitlines()))
    return {"manifest_version": VERSION,
            "status": "FROZEN at M7 - candidate (the lead freezes)",
            "git_commit": _git("rev-parse", "HEAD"),
            "files_differing_from_commit": [d[3:] for d in dirty],
            "files": {p: {"group": g, "sha256": sha256(ROOT / p)} for p, g in fs.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    m = compute()
    if a.check:
        old = json.loads(MANIFEST.read_text())
        bad = sorted(p for p in set(m["files"]) | set(old["files"])
                     if m["files"].get(p, {}).get("sha256") != old["files"].get(p, {}).get("sha256"))
        print(json.dumps({"differing": bad}))
        return 1 if bad else 0
    MANIFEST.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    print(f"{len(m['files'])} files; commit {m['git_commit'][:12]}; "
          f"{len(m['files_differing_from_commit'])} differing from it")
    return 0


if __name__ == "__main__":
    sys.exit(main())
