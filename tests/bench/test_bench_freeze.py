"""The SINDy-Bench v1 freeze manifest (research/bench/FREEZE_MANIFEST_v1.json) matches the files it
lists: any change to a generator, scorer, adapter, runner, analysis script, protocol, catalog or
protocol document fails here until the manifest is regenerated with
sindy-bench/tools/freeze_manifest.py (docs/bench/SINDY_BENCH_PROTOCOL.md §12)."""
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench" / "tools"))
import freeze_manifest as F  # noqa: E402


def _v2_declared_changes() -> dict:
    """Frozen-v1 files that the SINDy-Bench v2 draft edits (additive, opt-in; declared with a
    reason in research/bench/panel_spec_v2.yaml `changed_frozen_files`)."""
    spec = ROOT / "research" / "bench" / "panel_spec_v2.yaml"
    if not spec.exists():
        return {}
    return yaml.safe_load(spec.read_text()).get("changed_frozen_files") or {}


def _blob_sha256(commit: str, path: str) -> str | None:
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None


def test_manifest_matches_listed_files():
    old = json.loads(F.MANIFEST.read_text())
    assert old["manifest_version"] == F.VERSION
    now = F.files()
    assert set(old["files"]) == set(now), "file list changed: regenerate the manifest"
    declared = _v2_declared_changes()
    for p, rec in old["files"].items():
        assert rec["group"] == now[p]
        if F.sha256(ROOT / p) == rec["sha256"]:
            continue
        # a v2 edit of a frozen file must be declared, and the frozen version must still be
        # the one at the manifest commit (the v1 manifest stays valid historical evidence)
        assert p in declared, f"{p} changed since the freeze manifest (undeclared)"
        blob = _blob_sha256(old["git_commit"], p)
        if blob is not None:
            assert blob == rec["sha256"], f"{p} at {old['git_commit'][:9]} != manifest"


def test_v2_declared_changes_are_real_and_never_touch_scorer_or_generator():
    """Declared v2 edits are limited to the runner bridge files; the v1 generator, evaluator,
    scorers, adapters, analysis, protocols and catalog stay byte-identical."""
    old = json.loads(F.MANIFEST.read_text())
    for p in _v2_declared_changes():
        assert p in old["files"], f"{p} is not a frozen-manifest file"
        assert old["files"][p]["group"] not in ("generators", "scorer_metrics", "analysis",
                                                 "protocols", "catalog", "adapters"), p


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


def test_freeze_manifest_v2_matches_the_tree():
    """Protocol v2 / M7 construction checkpoint (D-0031): every hashed file is unchanged."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "freeze_manifest_v2", ROOT / "sindy-bench" / "tools" / "freeze_manifest_v2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if not m.MANIFEST.exists():
        pytest.skip("v2 manifest not yet written")
    assert m.check() == []
