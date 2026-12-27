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
JSONL = ("files", "api", "capabilities", "tests", "examples", "regressions", "release_deltas", "github_issues")

PLAN_DISPOSITIONS = {"native", "compatibility adapter", "benchmark-only", "deferred", "intentionally omitted"}
REPLAY = {"unchanged replay via import bridge", "adapted (module shim)", "adapted assertion", "skip-preserved",
          "intentional exclusion", "reference-only"}
FILE_ROLES = {"source", "test", "notebook", "example", "doc", "fixture/data", "config/ci", "other"}
CLASSIFIER = {  # inventory -> (field, predicate)
    "files": ("role", lambda v: v in FILE_ROLES),
    "api": ("visibility", lambda v: v in {"public", "private"}),
    "capabilities": ("disposition", lambda v: v in PLAN_DISPOSITIONS),
    "tests": ("replay_strategy", lambda v: v in REPLAY),
    "examples": ("classification", lambda v: isinstance(v, str) and v != ""),
    "regressions": ("touches_numerics", lambda v: isinstance(v, bool)),
    "release_deltas": ("change", lambda v: v in {"added", "removed", "signature-changed"}),
    "github_issues": ("priority_class", lambda v: v in {"silent-numerical", "boundary", "other"}),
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
    rows, prs = mod.load_capability_rows(UP / "capability_rows.jsonl")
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
        assert set(c["placeholders"]) == {"owner", "candidate_entry_point"}, c["id"]  # pending M3 (review m-11)
        assert c["source_record"].startswith("research/upstream/capability_rows.jsonl:L"), c["id"]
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


def test_replay_strategy_feasibility(inv):
    """Review M-1 / m-13: module-level imports and fixtures decide whether a replay can be unchanged."""
    for t in inv["tests"]:
        s = t["replay_strategy"]
        if t["outcome"] == "skipped" and "skipif" not in t["markers"]:
            assert s == "skip-preserved", t["id"]
        if s == "skip-preserved":
            assert t["outcome"] == "skipped", t["id"]
        if s == "unchanged replay via import bridge":
            assert not t["module_blocking_imports"] and not t["blocked_fixtures"], t["id"]
            assert t["outcome"] == "passed", t["id"]
        if s == "adapted (module shim)":
            assert t["module_blocking_imports"] or t["blocked_fixtures"], t["id"]
        if t["file"] != "test/test_notebooks.py" and s not in ("skip-preserved", "intentional exclusion",
                                                               "reference-only", "adapted assertion"):
            # every test of a module with blocking module-level imports needs at least a module shim
            if t["module_blocking_imports"]:
                assert s == "adapted (module shim)", t["id"]


def test_link_overrides_applied(inv):
    overrides = [json.loads(l) for l in open(UP / "test_link_overrides.jsonl")]
    by_id = {t["nodeid"]: t for t in inv["tests"]}
    def matches(o, n):
        return n == o["match"] or ("[" not in o["match"] and n.split("[")[0] == o["match"]) or \
            bool(o.get("match_regex") and re.fullmatch(o["match_regex"], n))

    def effective(n):                       # inventory._override_for: an exact match wins
        hits = [o for o in overrides if matches(o, n)]
        exact = [o for o in hits if o["match"] == n]
        return (exact or hits)[0] if hits else None

    for o in overrides:
        hits = [t for n, t in by_id.items() if matches(o, n)]
        assert hits, f"override matches no test: {o['match']}"
        for t in hits:
            if effective(t["nodeid"]) is not o:
                continue                    # superseded for this test by a more specific line
            if o["primary"] is not None:
                assert t["primary_capability"] == o["primary"], t["id"]
                assert t["link_method"][o["primary"]] == "manual-override", t["id"]
            assert not set(o.get("remove", [])) & set(t["capability_ids"]), t["id"]
            assert t["link_override_reason"] == o["reason"], t["id"]
    # review m-1 named mislinks
    assert by_id["test/test_differentiation.py::test_centered_difference_hot_axis"]["primary_capability"] != "DIF-10"
    assert by_id["test/test_optimizers/test_optimizers.py::test_fit_warn[optimizer2]"]["primary_capability"] == "OPT-17"
    assert by_id["test/test_optimizers/test_optimizers.py::test_remove_and_decrement"]["primary_capability"] == "OPT-10"
    assert by_id["test/test_pysindy.py::test_linear_constraints"]["primary_capability"] == "OPT-17"


def test_examples_index_every_script(inv):
    files = {f["path"] for f in inv["files"]}
    scripts = {p for p in files if p.endswith((".py", ".ipynb")) and not p.startswith(("pysindy/", "test/"))}
    indexed = {e["path"] for e in inv["examples"] if e["kind"] != "external"}
    assert indexed == scripts
    assert {"examples/data/vonKarman_pod/neksuite.py", "asv_bench/benchmarks/inference.py",
            "asv_bench/benchmarks/finite_difference_1D.py"} <= indexed
    text = (UP / "ACCOUNTING.md").read_text()
    ran = [e for e in inv["examples"] if e["upstream_test"] and e["outcome"] in ("passed", "failed")]
    npass = sum(e["outcome"] == "passed" for e in ran)
    assert f"**Only {npass} of {len(ran)} executed upstream example workflows pass**" in text


def test_release_notes_and_github_links(inv):
    lock = json.loads((UP / "reference.lock.json").read_text())
    notes = lock["regression_scope"]["release_notes"]
    assert len(notes) >= 6
    for n in notes:
        assert (UP / n["file"]).is_file(), n["file"]
        for fl in n["fix_links"]:
            assert fl["commits"], f"unmatched release-note fix line {n['tag']}: {fl['line']}"
    regs = {r["sha"]: r for r in inv["regressions"]}
    linked = {c for n in notes for fl in n["fix_links"] for c in fl["commits"]}
    assert linked <= set(regs)
    assert all(regs[c]["release_note_refs"] for c in linked)
    joined = " ".join(lock["regression_scope"]["unavailable_sources"])
    assert "release notes (not fetched" not in joined and "no network used" not in joined
    gh = lock["regression_scope"]["github"]
    assert "items" in gh or "status" in gh  # either a snapshot or the recorded reason it is unavailable
    ghids = {g["id"] for g in inv["github_issues"]}
    for r in inv["regressions"]:
        for g in r["github_refs"]:
            if r["era"] != "pysindy":
                raise AssertionError(f"sparsereg-era commit linked to GitHub: {r['id']}")
    for g in inv["github_issues"]:
        for rid in g["linked_regression_ids"]:
            assert any(x["number"] == g["number"] for x in next(r for r in inv["regressions"] if r["id"] == rid)
                       ["github_refs"]), (g["id"], rid)
    assert ghids


def test_lock_pins_derived_from_env_file():
    import hashlib
    lock = json.loads((UP / "reference.lock.json").read_text())
    env = lock["reference_env"]
    data = (ROOT / env["lock_file"]).read_bytes()
    assert env["lock_sha256"] == hashlib.sha256(data).hexdigest()
    pins = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==(\S+)$", data.decode(), re.M))
    pins = {k.lower().replace("_", "-"): v for k, v in pins.items()}
    for k, v in env["lock_pins"].items():
        assert pins.get(k) == v, k
        assert f"{k}=={v}" in env["install_command"], k
    assert not env["lock_vs_runtime_mismatches"]
    assert any("PyPI wheel" in d for d in env["stated_deviations"])
