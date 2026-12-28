"""The SINDy-Bench v1 freeze manifest (research/bench/FREEZE_MANIFEST_v1.json) matches the files it
lists: any change to a generator, scorer, adapter, runner, analysis script, protocol, catalog or
protocol document fails here until the manifest is regenerated with
sindy-bench/tools/freeze_manifest.py (docs/bench/SINDY_BENCH_PROTOCOL.md §12)."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench" / "tools"))
import freeze_manifest as F  # noqa: E402


def test_manifest_matches_listed_files():
    old = json.loads(F.MANIFEST.read_text())
    assert old["manifest_version"] == F.VERSION
    now = F.files()
    assert set(old["files"]) == set(now), "file list changed: regenerate the manifest"
    for p, rec in old["files"].items():
        assert rec["group"] == now[p]
        assert F.sha256(ROOT / p) == rec["sha256"], f"{p} changed since the freeze manifest"


def test_manifest_covers_every_required_group_and_commit():
    old = json.loads(F.MANIFEST.read_text())
    groups = {r["group"] for r in old["files"].values()}
    assert {"generators", "scorer_metrics", "analysis", "protocols", "catalog"} <= groups
    assert re.fullmatch(r"[0-9a-f]{40}", old["git_commit"])
    pids = {Path(p).stem for p, r in old["files"].items() if r["group"] == "protocols"}
    assert {"m7-baseline-default-v1", "m7-baseline-selected-v1", "m7-baseline-reference-v1",
            "m7-baseline-history-v1"} <= pids
    r = subprocess.run(["git", "merge-base", "--is-ancestor", old["git_commit"], "HEAD"],
                       cwd=ROOT, capture_output=True)
    if r.returncode not in (0, 1) or b"not a git repository" in r.stderr:
        return                                   # no git history available (e.g. an sdist)
    assert r.returncode == 0, "manifest commit is not an ancestor of HEAD"
