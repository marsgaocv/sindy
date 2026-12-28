"""docs/contracts/CONTRACT_TESTS.md and the `cap` contract markers agree (M7 contract freeze)."""
import ast
import collections
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "contracts" / "CONTRACT_TESTS.md"
ITEMS = [f"C{i}" for i in range(1, 10)]
_ROW = re.compile(r"^\| (C[1-9])\.\d+ \| [^|]+ \| (.+) \|$")


def _doc_map():
    listed = collections.defaultdict(set)          # test id -> contract items
    for line in DOC.read_text(encoding="utf-8").splitlines():
        m = _ROW.match(line)
        if m:
            for t in re.findall(r"`([^`]+::[^`]+)`", m.group(2)):
                listed[t].add(m.group(1))
    return listed


def _cap_ids(fn):
    ids = set()
    for d in fn.decorator_list:
        if isinstance(d, ast.Call):
            name = ast.unparse(d.func)
            if name in ("cap", "pytest.mark.cap"):
                ids |= {a.value for a in d.args if isinstance(a, ast.Constant)}
    return ids


def _marked():
    out = {}
    for f in sorted((ROOT / "tests").rglob("test_*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
                out[f"{f.relative_to(ROOT)}::{node.name}"] = _cap_ids(node)
    return out


def test_every_contract_item_has_a_listed_test():
    covered = {c for cs in _doc_map().values() for c in cs}
    assert covered == set(ITEMS), set(ITEMS) - covered


def test_listed_tests_exist_and_carry_the_contract_marker():
    marked = _marked()
    problems = []
    for t, cs in sorted(_doc_map().items()):
        if t not in marked:
            problems.append(f"{t}: listed in CONTRACT_TESTS.md but not found")
        elif not cs <= marked[t]:
            problems.append(f"{t}: cap marker lacks {sorted(cs - marked[t])}")
    assert not problems, "\n".join(problems)


def test_every_contract_marked_test_is_listed():
    listed = _doc_map()
    problems = [f"{t}: cap names {sorted(c)} but CONTRACT_TESTS.md does not list it there"
                for t, ids in sorted(_marked().items())
                for c in [{i for i in ids if i in ITEMS} - listed.get(t, set())] if c]
    assert not problems, "\n".join(problems)
