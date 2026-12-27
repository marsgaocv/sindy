"""Consistency checks for the committed upstream inventories in research/upstream/.

These tests read the generated files only (no upstream clone or reference env needed).
Regenerate the inventories with the command recorded in research/upstream/reference.lock.json.
"""
import collections
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "research" / "upstream"
JSONL = ("files", "api", "capabilities", "tests", "examples", "regressions", "release_deltas")

PLAN_DISPOSITIONS = {"native", "compatibility adapter", "benchmark-only", "deferred", "intentionally omitted"}
REPLAY = {"unchanged replay via import bridge", "adapted assertion", "intentional exclusion", "reference-only"}
FILE_ROLES = {"source", "test", "notebook", "example", "doc", "fixture/data", "config/ci", "other"}
CLASSIFIER = {  # inventory -> (field, predicate)
    "files": ("role", lambda v: v in FILE_ROLES),
    "api": ("visibility", lambda v: v in {"public", "private"}),
    "capabilities": ("disposition", lambda v: v in PLAN_DISPOSITIONS),
    "tests": ("replay_strategy", lambda v: v in REPLAY),
    "examples": ("classification", lambda v: isinstance(v, str) and v != ""),
    "regressions": ("touches_numerics", lambda v: isinstance(v, bool)),
    "release_deltas": ("change", lambda v: v in {"added", "removed", "signature-changed"}),
}


def load(name):
    with open(UP / f"{name}.jsonl") as fh:
        return [json.loads(line) for line in fh]


@pytest.fixture(scope="module")
def inv():
    return {n: load(n) for n in JSONL}


def matrix_ids():
    spec = importlib.util.spec_from_file_location("inventory", UP / "inventory.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows, prs = mod.parse_matrix(ROOT / "FEATURE_MATRIX.md")
    return [r["id"] for r in rows], [r["id"] for r in prs]


@pytest.mark.parametrize("name", JSONL)
def test_jsonl_parses_and_ids_unique(name, inv):
    recs = inv[name]
    assert recs, f"{name}.jsonl is empty"
    ids = [r["id"] for r in recs]
    dup = [i for i, c in collections.Counter(ids).items() if c > 1]
    assert not dup, f"duplicate IDs in {name}.jsonl: {dup[:10]}"
    assert ids == sorted(ids), f"{name}.jsonl is not sorted by id (determinism)"


@pytest.mark.parametrize("name", JSONL)
def test_every_record_classified(name, inv):
    field, ok = CLASSIFIER[name]
    bad = [r["id"] for r in inv[name] if not ok(r.get(field))]
    assert not bad, f"unclassified {name} records ({field}): {bad[:10]}"


def test_capability_ids_equal_feature_matrix(inv):
    rows, prs = matrix_ids()
    assert len(rows) == len(set(rows))
    assert sorted(c["id"] for c in inv["capabilities"]) == sorted(rows)
    assert not set(prs) & {c["id"] for c in inv["capabilities"]}


def test_capability_fields(inv):
    for c in inv["capabilities"]:
        assert c["implementation_status"] == "pending", c["id"]
        assert c["owner"] == "candidate", c["id"]
        assert c["matrix_disposition"], c["id"]
        native = c["matrix_disposition"].startswith("native-")
        assert (c["disposition"] == "native") == native, c["id"]
        if native:
            assert c["target_milestone"] == c["matrix_disposition"].split("-", 1)[1], c["id"]
        if c["disposition"] in ("intentionally omitted", "deferred"):
            assert c["limitations_rationale"], f"{c['id']} omitted/deferred without a reason"


def test_cross_references_resolve(inv):
    caps = {c["id"] for c in inv["capabilities"]}
    api = {a["id"] for a in inv["api"]}
    tests = {t["id"] for t in inv["tests"]}
    examples = {e["id"] for e in inv["examples"]}
    for name in ("api", "tests", "examples", "regressions"):
        for r in inv[name]:
            missing = set(r.get("capability_ids") or []) - caps
            assert not missing, f"{r['id']} links unknown capabilities {missing}"
    for c in inv["capabilities"]:
        assert set(c["related_api_ids"]) <= api, c["id"]
        assert set(c["test_ids"]) <= tests, c["id"]
        assert set(c["example_ids"]) <= examples, c["id"]
    for a in inv["api"]:
        if a["kind"] == "export" and a["target"] and a["target"].startswith("API:"):
            assert a["target"] in api, a["id"]


def test_tests_reconcile_with_junit(inv):
    tests = inv["tests"]
    assert all(t["outcome"] in {"passed", "failed", "skipped", "error"} for t in tests), \
        [t["id"] for t in tests if t["outcome"] not in {"passed", "failed", "skipped", "error"}][:10]
    for t in tests:
        if t["replay_strategy"] == "intentional exclusion":
            assert t["exclusion_capability"], t["id"]
        assert t["link_method"] is None or set(t["link_method"]) == set(t["capability_ids"]), t["id"]
        assert re.fullmatch(r"test/[\w/]+\.py::\w+(\[.*\])?", t["nodeid"]), t["nodeid"]


def test_files_cover_tree_and_locations_versioned(inv):
    lock = json.loads((UP / "reference.lock.json").read_text())
    assert len(inv["files"]) == lock["primary"]["tracked_files"]
    ref = lock["primary"]["tag"]
    for f in inv["files"]:
        assert f["location"] == f"{ref}:{f['path']}"
    for a in inv["api"]:
        if a.get("location"):
            assert re.fullmatch(rf"{re.escape(ref)}:pysindy/[\w/]+\.py(:L\d+(-L\d+)?)?", a["location"]), a["id"]


def test_lock_file(inv):
    lock = json.loads((UP / "reference.lock.json").read_text())
    assert lock["upstream"]["status_clean"] is True
    assert lock["upstream"]["is_shallow"] == "false"
    assert re.fullmatch(r"[0-9a-f]{40}", lock["primary"]["commit"])
    assert re.fullmatch(r"[0-9a-f]{40}", lock["primary"]["tree"])
    assert re.fullmatch(r"[0-9a-f]{40}", lock["drift"]["head_commit"])
    assert len(lock["secondary"]) >= 1
    for name in JSONL:
        assert lock["outputs"][f"{name}.jsonl"]["records"] == len(inv[name])


def test_accounting_report_complete():
    text = (UP / "ACCOUNTING.md").read_text()
    for name in JSONL:
        m = re.search(rf"\| {name}\.jsonl \| `\w+` \| (\d+) \| (\d+) \| ([\d.]+)% \| (\d+) \|", text)
        assert m, f"no accounting row for {name}"
        num, den, pct, dup = m.groups()
        assert num == den and pct == "100.0" and dup == "0", f"{name}: {m.group(0)}"
    assert "public API symbols not mapped" in text
