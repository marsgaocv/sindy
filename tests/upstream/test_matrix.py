"""FEATURE_MATRIX.md is generated from research/upstream/capability_rows.jsonl (review M-3).

These tests need neither the upstream clone nor the reference env. They check that the committed matrix equals
the render of the curated rows and that the section 16 consistency checks (inventory.matrix_checks) hold, and
that the checks actually catch the violations they claim to catch.
"""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "research" / "upstream"


@pytest.fixture(scope="module")
def inv():
    spec = importlib.util.spec_from_file_location("inventory_mod", UP / "inventory.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def data(inv):
    rows, prs = inv.load_capability_rows(UP / "capability_rows.jsonl")
    return rows, prs, (ROOT / "FEATURE_MATRIX.md").read_text()


def test_matrix_equals_render(inv, data):
    rows, prs, text = data
    new, where, problems = inv.render_matrix(text, rows, prs)
    assert not problems
    assert new == text, "FEATURE_MATRIX.md differs from the render; run research/upstream/inventory.py"
    assert set(where) == {r["id"] for r in rows + prs}


def test_consistency_checks_pass(inv, data):
    rows, prs, text = data
    assert inv.matrix_checks(rows, prs, text) == []


def test_no_duplicates_and_one_record_per_row(data):
    rows, prs, _ = data
    ids = [r["id"] for r in rows + prs]
    assert len(ids) == len(set(ids))
    recs = [json.loads(l) for l in open(UP / "capability_rows.jsonl")]
    assert len(recs) == len(ids)
    for r in recs:
        assert r["table"] in ("upstream", "plan-requirement") and r["section"], r["id"]


def test_required_rows_never_omitted_or_deferred(inv, data):
    rows, prs, _ = data
    for r in rows:
        if inv.plan_class_of(r["cells"][5]) in ("Core", "SciPath"):
            assert r["cells"][6] not in ("omit-with-reason", "deferred"), r["id"]


def test_deferred_only_on_deferred_rows(inv, data):
    rows, prs, _ = data
    for r in rows:
        if r["cells"][6] == "deferred":
            assert inv.plan_class_of(r["cells"][5]) == "Deferred", r["id"]
    for r in prs:
        if r["cells"][5].startswith("deferred"):
            assert inv.plan_class_of(r["cells"][4]) == "Deferred", r["id"]


def _mutate(rows, rid, idx, value):
    rows = copy.deepcopy(rows)
    for r in rows:
        if r["id"] == rid:
            r["cells"][idx] = value
    return rows


@pytest.mark.parametrize("mutation, expect", [
    (("MOD-01", 6, "omit-with-reason"), "Required-core/scientific-path row is omit-with-reason"),
    (("MOD-01", 6, "deferred"), "'deferred' used on a Core-class row"),
    (("MOD-01", 7, "P9"), "unknown priority"),
    (("MOD-01", 6, "native-M9"), "unknown disposition"),
])
def test_checks_catch_violations(inv, data, mutation, expect):
    rows, prs, text = data
    bad = _mutate(rows, *mutation)
    problems = inv.matrix_checks(bad, prs, inv.render_matrix(text, bad, prs)[0])
    assert any(expect in p for p in problems), problems


def test_checks_catch_duplicate_and_drift(inv, data):
    rows, prs, text = data
    dup = rows + [copy.deepcopy(rows[0])]
    assert any("duplicate row IDs" in p for p in inv.matrix_checks(dup, prs, text))
    edited = _mutate(rows, "MOD-02", 8, rows[1]["cells"][8] + " (edited)")
    assert inv.render_matrix(text, edited, prs)[0] != text  # a source edit changes the render
    hand = text.replace(inv.render_row(rows[1]["cells"]), inv.render_row(rows[1]["cells"][:-1] + ["hand edit"]))
    assert inv.render_matrix(hand, rows, prs)[0] == text  # a hand edit inside a block is overwritten
