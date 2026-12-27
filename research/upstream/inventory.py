#!/usr/bin/env python3
"""Deterministic upstream PySINDy inventory (MASTER_PLAN.md section 4.1 B and C).

Regenerate every machine-readable inventory in ``research/upstream/`` with one command:

    python research/upstream/inventory.py --upstream /home/mars/sindy_upstream/pysindy \
        --ref v2.1.0 --out research/upstream/

Inputs (read-only unless stated):
  * the upstream full clone (``git`` read-only commands only; nothing is written inside it),
  * the reference interpreter (``--ref-python``, default the ``sindy-ref`` conda env) for the
    runtime API cross-check and for ``pytest --collect-only`` on a disposable copy of the tests,
  * ``research/upstream/capability_rows.jsonl``: the curated source of every capability row (cells verbatim),
  * ``research/upstream/test_link_overrides.jsonl``: committed manual test -> capability link corrections,
  * ``research/upstream/github/``: a saved read-only GitHub issue/PR snapshot (``github_fetch.py``),
  * ``envs/sindy-ref.txt`` (reference env lock), ``results/reference/*.xml`` (saved junit outcomes),
  * ``docs/reference/audit/tests_examples_history.md`` (curated historical fixes).

Outputs: files.jsonl, api.jsonl, capabilities.jsonl, tests.jsonl, examples.jsonl, regressions.jsonl,
release_deltas.jsonl, github_issues.jsonl, release_deltas.md, release_notes/*.txt, reference.lock.json,
ACCOUNTING.md, and ``FEATURE_MATRIX.md`` (rendered in place: every capability row table and the section 16
count tables between ``<!-- BEGIN/END GENERATED -->`` markers; the prose is curated by hand). The section 16
consistency checks run on every regeneration and fail it (exit 2) on any violation.
Every output is sorted and contains no wall-clock timestamps, so two runs on the same inputs
produce byte-identical files. Uses only the standard library (plus the reference interpreter in
a subprocess). No network access is used; the GitHub snapshot is fetched separately by github_fetch.py.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

DEV_PYTHON = os.path.expanduser("~/anaconda3/envs/sindy-dev/bin/python")
if sys.version_info < (3, 10) and os.path.exists(DEV_PYTHON) and __name__ == "__main__":
    # ast.unparse needs Python >= 3.9; the base `python` on this host is 3.8. Re-run unchanged
    # under the project dev interpreter (stdlib only is used either way).
    os.execv(DEV_PYTHON, [DEV_PYTHON, os.path.abspath(__file__), *sys.argv[1:]])

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = "upstream-inventory/1"
REGEN_CMD = ("python research/upstream/inventory.py --upstream /home/mars/sindy_upstream/pysindy "
             "--ref v2.1.0 --out research/upstream/")

DISPOSITION_MAP = {  # FEATURE_MATRIX vocabulary -> MASTER_PLAN 4.1 B vocabulary
    "native": "native",
    "compat-shim": "compatibility adapter",
    "benchmark-adapter-only": "benchmark-only",
    "deferred": "deferred",
    "omit-with-reason": "intentionally omitted",
}
PLAN_DISPOSITIONS = ("native", "compatibility adapter", "benchmark-only", "deferred",
                     "intentionally omitted")
REPLAY = ("unchanged replay via import bridge", "adapted (module shim)", "adapted assertion", "skip-preserved",
          "intentional exclusion", "reference-only")
REPLAY_SHIM, REPLAY_ADAPT, REPLAY_SKIP, REPLAY_EXCL, REPLAY_REF = REPLAY[1:]
FILE_ROLES = ("source", "test", "notebook", "example", "doc", "fixture/data", "config/ci", "other")
PUBLIC_DUNDERS = {"__init__", "__call__", "__add__", "__mul__", "__rmul__"}
# Evidence codes of the FEATURE_MATRIX legend -> example paths in the v2.1.0 tree.
EXAMPLE_CODES = {
    "E1": ["examples/1_feature_overview/example.py", "examples/1_feature_overview/example.ipynb"],
    "Et1": ["examples/tutorial_1/example.py", "examples/tutorial_1/example.ipynb"],
    "Et2": ["examples/tutorial_2/example.py", "examples/tutorial_2/example.ipynb"],
    "E4": ["examples/4_scikit_learn_compatibility.ipynb"],
    "E5": ["examples/5_differentiation/example.py", "examples/5_differentiation/example.ipynb"],
    "E6": ["examples/6_deeptime_compatibility.ipynb"],
    "E9": ["examples/9_sindypi_with_sympy.ipynb"],
    "E10": ["examples/10_PDEFIND_examples.ipynb"],
    "E11": ["examples/11_SSR_FROLS_examples.ipynb"],
    "E12": ["examples/12_weakform_SINDy_examples.ipynb"],
    "E13": ["examples/13_ensembling.ipynb"],
    "E15": ["examples/15_pysindy_lectures.ipynb"],
}
TEST_CODES = {
    "T-core": "test/test_pysindy.py", "T-ctrl": "test/test_sindyc.py",
    "T-lib": "test/test_feature_library.py", "T-diff": "test/test_differentiation.py",
    "T-opt": "test/test_optimizers/test_optimizers.py",
    "T-trap": "test/test_optimizers/test_trapping.py",
    "T-cplx": "test/test_optimizers_complexity.py", "T-dt": "test/test_scikit_time.py",
    "T-axes": "test/utils/test_axes.py", "T-utils": "test/utils/test_utils.py",
    "T-odes": "test/utils/test_odes.py", "T-conf": "test/conftest.py",
}
# Fallback capability per test module (link_method = "module-default").
MODULE_DEFAULT = {
    "test/test_pysindy.py": "MOD-01", "test/test_sindyc.py": "CTL-01",
    "test/test_feature_library.py": "LIB-01", "test/test_differentiation.py": "DIF-01",
    "test/test_optimizers/test_optimizers.py": "OPT-01",
    "test/test_optimizers/test_trapping.py": "OPT-20",
    "test/test_optimizers_complexity.py": "MOD-06", "test/test_scikit_time.py": "INT-08",
    "test/utils/test_axes.py": "UTL-01", "test/utils/test_utils.py": "UTL-09",
    "test/utils/test_odes.py": "UTL-13",
}
MODULE_AREA = {
    "test/test_pysindy.py": ("MOD", "DAT", "SIM", "PRT", "DSC", "PDE"),
    "test/test_sindyc.py": ("CTL", "DSC", "SIM"), "test/test_feature_library.py": ("LIB", "PDE", "IMP"),
    "test/test_differentiation.py": ("DIF",), "test/test_optimizers/test_optimizers.py": ("OPT", "ENS", "IMP"),
    "test/test_optimizers/test_trapping.py": ("OPT",), "test/test_optimizers_complexity.py": ("MOD", "OPT"),
    "test/test_scikit_time.py": ("INT",), "test/utils/test_axes.py": ("UTL",),
    "test/utils/test_utils.py": ("UTL",), "test/utils/test_odes.py": ("UTL",),
}
OPTIONAL_DEPS = ("jax", "numpyro", "cvxpy", "gurobipy", "derivative", "hypothesis", "sympy",
                 "nbformat", "nbconvert", "ipykernel", "matplotlib", "seaborn", "pandas", "deeptime")
STOP_TOKENS = {"None", "True", "False", "self", "np", "x", "t", "u", "y", "k", "i", "j", "n", "p",
               "w", "d", "a", "b", "c", "lhs", "rhs", "kwargs", "kws", "args", "main", "v1", "v2"}
FIX_RE = re.compile(r"\b(fix\w*|bug\w*|regression\w*|wrong\w*|incorrect\w*|broken|breaks?|"
                    r"erroneous\w*|mistake\w*|hotfix\w*|nan|overflow\w*|typo\w*)\b", re.I)
SILENT_RE = re.compile(r"\b(wrong|incorrect\w*|silent\w*|sign|transpos\w*|norm\w*|scal\w*|order\w*|"
                       r"misalign\w*|swap\w*|shape|nan)\b", re.I)


# --------------------------------------------------------------------------- helpers
def dumps(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def write_jsonl(path: Path, records):
    with open(path, "w") as fh:
        for r in records:
            fh.write(dumps(r) + "\n")


class Git:
    def __init__(self, repo: str):
        self.repo = repo
        self._cache = {}

    def run(self, *args, check=True) -> str:
        p = subprocess.run(["git", "-C", self.repo, *args], capture_output=True, text=True,
                           errors="replace")
        if check and p.returncode != 0:
            raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
        return p.stdout

    def show(self, ref: str, path: str) -> str:
        key = (ref, path)
        if key not in self._cache:
            self._cache[key] = self.run("show", f"{ref}:{path}")
        return self._cache[key]

    def ls_tree(self, ref: str):
        out = []
        for line in self.run("ls-tree", "-r", "-l", "--full-tree", ref).splitlines():
            meta, path = line.split("\t", 1)
            mode, typ, sha, size = meta.split()
            out.append({"mode": mode, "type": typ, "blob": sha,
                        "size": None if size == "-" else int(size), "path": path})
        return out


def loc(ref_label: str, path: str, a=None, b=None) -> str:
    if a is None:
        return f"{ref_label}:{path}"
    if b is None or b == a:
        return f"{ref_label}:{path}:L{a}"
    return f"{ref_label}:{path}:L{a}-L{b}"


def strip_md(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("**", "")).strip()


# --------------------------------------------------------------------------- capability rows -> FEATURE_MATRIX
# The curated, machine-readable source of every capability row is research/upstream/capability_rows.jsonl
# (one record per row, file order = matrix order, cells verbatim). FEATURE_MATRIX.md row tables and the
# section 16 count tables are rendered from it between explicit markers; all other matrix prose is curated
# by hand. MASTER_PLAN 4.1 B: "Generate FEATURE_MATRIX.md at the project root from these records".
UP_COLS = (("id", "ID"), ("capability", "Upstream capability"), ("location", "Upstream location"),
           ("evidence", "Upstream evidence of use"), ("issues", "Known upstream issues"),
           ("plan_class", "Plan class"), ("disposition", "Proposed disposition"), ("priority", "Priority"),
           ("rationale", "Rationale"))
PR_COLS = (("id", "ID"), ("requirement", "Requirement"), ("plan_reference", "Plan reference"),
           ("closest_upstream", "Closest upstream (row)"), ("plan_class", "Plan class"), ("target", "Target"),
           ("priority", "Priority"))
HEADER_OVERRIDES = {"1": {"capability": "Upstream capability (symbol + key args)"}}
ROW_ID_RE = re.compile(r"^(?:[A-Z]{2,3})-M?\d+$")
MARK_RE = re.compile(r"^<!-- BEGIN GENERATED: (rows|counts) section=(\d+) .*-->$")
MARK_NOTE = "(inventory.py from research/upstream/capability_rows.jsonl; do not edit by hand)"
PLAN_CLASS_NAMES = (("Core", "Required core"), ("SciPath", "Required scientific path"),
                    ("Evaluate", "Evaluate for native inclusion"), ("Compat", "Compatibility"),
                    ("Deferred", "Deferred"))
MATRIX_DISPOSITIONS = ("native-M3", "native-M4", "native-M5", "native-M6", "compat-shim",
                       "benchmark-adapter-only", "deferred", "omit-with-reason")
PRIORITY_NAMES = (("P1", "P1 (M3 minimal ODE path)"), ("P2", "P2 (M4–M6 required)"),
                  ("P3", "P3 (evaluate or later)"), ("P4", "P4 (omit or deferred)"))


def plan_class_of(cell: str) -> str:
    return cell.split("(")[0].strip()


def load_capability_rows(path: Path):
    """Read capability_rows.jsonl -> (upstream rows, PR rows) as {id, cells, section, record, source_line}."""
    rows, prs = [], []
    for n, line in enumerate(open(path), 1):
        rec = json.loads(line)
        cols = PR_COLS if rec["table"] == "plan-requirement" else UP_COLS
        r = {"id": rec["id"], "cells": [rec[k] for k, _ in cols], "section": rec["section"], "record": rec,
             "source_line": n, "line": None}
        (prs if rec["table"] == "plan-requirement" else rows).append(r)
    return rows, prs


def section_key(section: str) -> str:
    return section.split(".")[0].strip()


def render_row(cells):
    return "| " + " | ".join(cells) + " |"


def render_rows_block(key, rows, prs):
    recs = [r for r in rows + prs if section_key(r["section"]) == key]
    cols = PR_COLS if any(r["id"].startswith("PR-") for r in recs) else UP_COLS
    head = [HEADER_OVERRIDES.get(key, {}).get(k, h) for k, h in cols]
    return [render_row(head), "|" + "---|" * len(cols)] + [render_row(r["cells"]) for r in recs]


def render_counts_block(rows, prs):
    def is_main(r):
        return "-M" in r["id"]

    def table(title, first, pairs, getter):
        L = [f"**{title}**", "", f"| {first} | v2.1.0 | main-only | Total |", "|---|---:|---:|---:|"]
        for key, label in pairs:
            v = sum(1 for r in rows if getter(r) == key and not is_main(r))
            m = sum(1 for r in rows if getter(r) == key and is_main(r))
            L.append(f"| {label} | {v} | {m} | {v + m} |")
        return L

    nv, nm = sum(1 for r in rows if not is_main(r)), sum(1 for r in rows if is_main(r))
    total = [f"| **Total** | **{nv}** | **{nm}** | **{nv + nm}** |"]
    L = table("By plan class", "Plan class", PLAN_CLASS_NAMES, lambda r: plan_class_of(r["cells"][5])) + total
    L += [""] + table("By proposed disposition", "Disposition", [(d, d) for d in MATRIX_DISPOSITIONS],
                      lambda r: r["cells"][6]) + total
    nat = sum(1 for r in rows if r["cells"][6].startswith("native"))
    L += ["", f"Native total: {nat} rows ({100.0 * nat / len(rows):.1f}%).", ""]
    L += table("By priority", "Priority", PRIORITY_NAMES, lambda r: r["cells"][7])
    pc = collections.Counter(r["cells"][6] for r in prs)
    L += ["", f"**Plan-requirement rows**: {prs[0]['id']}..{prs[-1]['id']} ({len(prs)} rows, not in the upstream "
              "denominator) are " + ", ".join(f"{p} {pc.get(p, 0)}" for p, _ in PRIORITY_NAMES) + ".", ""]
    areas = collections.Counter(r["id"].split("-")[0] for r in rows)
    order = list(dict.fromkeys(r["id"].split("-")[0] for r in rows))
    L.append("**By area (upstream rows)**: " + " · ".join(f"{a} {areas[a]}" for a in order) + ".")
    return L


def render_matrix(text: str, rows, prs):
    """Replace every generated block of FEATURE_MATRIX.md. Returns (new text, {row id: line}, problems)."""
    lines = text.split("\n")
    out, problems, seen, i = [], [], [], 0
    while i < len(lines):
        m = MARK_RE.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        kind, key = m.groups()
        end = f"<!-- END GENERATED: {kind} section={key} -->"
        try:
            j = lines.index(end, i + 1)
        except ValueError:
            problems.append(f"unterminated generated block {kind} section={key}")
            out.append(lines[i])
            i += 1
            continue
        seen.append((kind, key))
        out.append(f"<!-- BEGIN GENERATED: {kind} section={key} {MARK_NOTE} -->")
        out += render_rows_block(key, rows, prs) if kind == "rows" else render_counts_block(rows, prs)
        out.append(end)
        i = j + 1
    keys = {section_key(r["section"]) for r in rows + prs}
    row_blocks = [k for kind, k in seen if kind == "rows"]
    for k in sorted(keys - set(row_blocks), key=int):
        problems.append(f"rows of section {k} have no generated block in FEATURE_MATRIX.md")
    for k in sorted({k for k in row_blocks if row_blocks.count(k) > 1}):
        problems.append(f"section {k} has more than one generated rows block")
    if ("counts", "16") not in seen:
        problems.append("no generated counts block for section 16")
    new = "\n".join(out)
    where = {}
    for n, l in enumerate(new.split("\n"), 1):
        if l.startswith("| "):
            c = l[2:].split(" | ", 1)[0]
            if ROW_ID_RE.match(c):
                where.setdefault(c, n)
    return new, where, problems


def _ids_in(text):
    return set(re.findall(r"\b(?:[A-Z]{2,3})-M?\d+\b", text))


def matrix_checks(rows, prs, text):
    """Section 16 consistency checks (formerly the session-only count_v11.py). Returns a list of problems."""
    P = []
    ids = [r["id"] for r in rows + prs]
    dup = sorted(i for i, c in collections.Counter(ids).items() if c > 1)
    if dup:
        P.append(f"duplicate row IDs: {dup}")
    for r in rows + prs:
        n = len(PR_COLS if r["id"].startswith("PR-") else UP_COLS)
        if len(r["cells"]) != n or any(not c for c in r["cells"]) or any("|" in c for c in r["cells"]):
            P.append(f"{r['id']}: malformed cells (need {n} non-empty cells without '|')")
        if not ROW_ID_RE.match(r["id"]):
            P.append(f"{r['id']}: bad ID")
        if r["id"].startswith("PR-") != (r["record"]["table"] == "plan-requirement"):
            P.append(f"{r['id']}: table kind does not match ID prefix")
    classes = {k for k, _ in PLAN_CLASS_NAMES}
    for r in rows:
        c = r["cells"]
        cls, disp, prio = plan_class_of(c[5]), c[6], c[7]
        if cls not in classes:
            P.append(f"{r['id']}: unknown plan class {c[5]!r}")
        if disp not in MATRIX_DISPOSITIONS:
            P.append(f"{r['id']}: unknown disposition {disp!r}")
        if prio not in {p for p, _ in PRIORITY_NAMES}:
            P.append(f"{r['id']}: unknown priority {prio!r}")
    for r in rows + prs:
        pr = r["id"].startswith("PR-")
        cls = plan_class_of(r["cells"][4] if pr else r["cells"][5])
        disp = r["cells"][5] if pr else r["cells"][6]
        required = bool({"Core", "SciPath"} & set(cls.split("/")))
        if required and (disp.startswith("omit") or disp.startswith("deferred")):
            P.append(f"{r['id']}: Required-core/scientific-path row is {disp}")
        if disp.startswith("deferred") and cls != "Deferred":
            P.append(f"{r['id']}: 'deferred' used on a {cls}-class row")
        if not pr and disp in ("omit-with-reason", "deferred") and not r["cells"][8]:
            P.append(f"{r['id']}: {disp} without a rationale")
    # The curated section 16 prose names row sets; they must match the data.
    expect = {
        "deferred": ({r["id"] for r in rows if r["cells"][6] == "deferred"} |
                     {r["id"] for r in prs if r["cells"][5].startswith("deferred")},
                     r"^- \*\*`deferred` is used only on Deferred-class rows\*\*: (.*)$"),
        "non-native required": ({r["id"] for r in rows if plan_class_of(r["cells"][5]) in ("Core", "SciPath")
                                 and not r["cells"][6].startswith("native")},
                                r"^- \w+ Required-class rows are not native, each deliberately: (.*?)\. "),
        "compat-shim": ({r["id"] for r in rows if r["cells"][6] == "compat-shim"}, r"^- `compat-shim` rows: (.*)$"),
    }
    for name, (want, pat) in expect.items():
        m = re.search(pat, text, re.M)
        if not m:
            P.append(f"section 16 bullet for {name} rows not found")
        elif _ids_in(m.group(1)) != want:
            P.append(f"section 16 bullet for {name} rows lists {sorted(_ids_in(m.group(1)))}, data has {sorted(want)}")
    m = re.search(r"The denominator is every upstream row \(sections 1–14\): \*\*(\d+)\*\* rows, of which "
                  r"\*\*(\d+)\*\* are in v2\.1\.0 and \*\*(\d+)\*\* are main-only", text)
    nm = sum(1 for r in rows if "-M" in r["id"])
    if not m or tuple(map(int, m.groups())) != (len(rows), len(rows) - nm, nm):
        P.append("section 16 denominator sentence does not match the row counts")
    return P


def backtick_segments(text: str):
    return re.findall(r"`([^`]+)`", text)


def ident_tokens(text: str):
    toks = set()
    for seg in backtick_segments(text):
        for m in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", seg):
            full = m.group(0)
            toks.add(full)
            toks.update(full.split("."))
    return {t for t in toks if t not in STOP_TOKENS and not t.isdigit()}


def headline(text: str):
    segs = backtick_segments(text.replace("**main-only**", ""))
    if not segs:
        return None
    m = re.match(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", segs[0].strip())
    return m.group(0) if m else None


class PathResolver:
    def __init__(self, tree_paths):
        self.paths = set(tree_paths)
        self.by_suffix = collections.defaultdict(list)
        for p in tree_paths:
            parts = p.split("/")
            for i in range(len(parts)):
                self.by_suffix["/".join(parts[i:])].append(p)

    def resolve(self, p: str, hint_dir: str = None):
        if p in self.paths:
            return p
        if "pysindy/" + p in self.paths:
            return "pysindy/" + p
        cands = sorted(c for c in self.by_suffix.get(p, []) if c.startswith("pysindy/"))
        if len(cands) == 1:
            return cands[0]
        if hint_dir:  # ambiguous basename: prefer the directory of the previous file in the cell
            near = [c for c in cands if c.rsplit("/", 1)[0] == hint_dir]
            if len(near) == 1:
                return near[0]
        cands = sorted(self.by_suffix.get(p, []))
        return cands[0] if len(cands) == 1 else None


LOC_RE = re.compile(r"(main:)?([A-Za-z0-9_./]+\.(?:py|toml|ipynb|yml|md|rst|json))(?::([\d,\- ]+))?")


def parse_locations(cell: str, res_ref: PathResolver, res_main: PathResolver, ref: str, main_label: str,
                    line_counts):
    """Parse `file:line,a-b` references in a matrix cell into versioned locations."""
    out, unresolved, last, hint = [], [], None, None
    for seg in backtick_segments(cell):
        seg = seg.strip()
        mnum = re.fullmatch(r":?(\d+(?:-\d+)?(?:,\s*\d+(?:-\d+)?)*)", seg)
        if mnum and last:
            spans = mnum.group(1)
            out.extend(_spans(last, spans, line_counts, unresolved))
            continue
        for m in LOC_RE.finditer(seg):
            is_main, p, spans = bool(m.group(1)), m.group(2), m.group(3)
            r = (res_main if is_main else res_ref).resolve(p, hint)
            label = main_label if is_main else ref
            if r is None:
                unresolved.append(("main:" if is_main else "") + p)
                last = None
                continue
            last = (label, r)
            hint = r.rsplit("/", 1)[0] if "/" in r else None
            if spans:
                out.extend(_spans(last, spans, line_counts, unresolved))
            else:
                out.append({"loc": loc(label, r), "ref": label, "path": r, "start": None, "end": None})
    if "examples/data/" in cell:
        out.append({"loc": loc(ref, "examples/data/"), "ref": ref, "path": "examples/data/",
                    "start": None, "end": None})
    return out, unresolved


def _spans(last, spans, line_counts, unresolved):
    label, path = last
    res = []
    for part in re.split(r",\s*", spans.strip().strip(",")):
        if not part:
            continue
        a, _, b = part.partition("-")
        a = int(a)
        b = int(b) if b else a
        n = line_counts.get((label, path))
        if n is not None and (b > n or a < 1 or b < a):
            unresolved.append(f"{label}:{path}:{part} (beyond {n} lines)")
        res.append({"loc": loc(label, path, a, b), "ref": label, "path": path, "start": a, "end": b})
    return res


# --------------------------------------------------------------------------- static API scan
def module_name(path: str) -> str:
    mod = path[:-3].replace("/", ".")
    return mod[:-9] if mod.endswith(".__init__") else mod


def is_private_path(dotted: str) -> bool:
    return any(p.startswith("_") and not (p.startswith("__") and p.endswith("__"))
               for p in dotted.split("."))


def params_of(args: ast.arguments):
    out = []
    pos = args.posonlyargs + args.args
    defaults = [None] * (len(pos) - len(args.defaults)) + list(args.defaults)
    for a, d in zip(pos, defaults):
        out.append({"name": a.arg, "kind": "POSITIONAL_ONLY" if a in args.posonlyargs else
                    "POSITIONAL_OR_KEYWORD", "default": None if d is None else ast.unparse(d),
                    "annotation": ast.unparse(a.annotation) if a.annotation else None})
    if args.vararg:
        out.append({"name": args.vararg.arg, "kind": "VAR_POSITIONAL", "default": None,
                    "annotation": None})
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        out.append({"name": a.arg, "kind": "KEYWORD_ONLY", "default": None if d is None else ast.unparse(d),
                    "annotation": ast.unparse(a.annotation) if a.annotation else None})
    if args.kwarg:
        out.append({"name": args.kwarg.arg, "kind": "VAR_KEYWORD", "default": None, "annotation": None})
    return out


def deprecations_in(node):
    found = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
            if name not in ("warn", "warn_explicit"):
                continue
            src = ast.unparse(sub)
            if re.search(r"DeprecationWarning|FutureWarning|deprecat", src, re.I):
                cat = re.search(r"(PendingDeprecationWarning|DeprecationWarning|FutureWarning)", src)
                found.append({"line": sub.lineno, "category": cat.group(1) if cat else "UserWarning",
                              "message": re.sub(r"\s+", " ", src)[:200]})
    doc = ast.get_docstring(node) if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) else None
    if doc and re.search(r"\bdeprecated\b", doc, re.I):
        found.append({"line": node.lineno, "category": "docstring", "message":
                      re.sub(r"\s+", " ", next(l for l in doc.splitlines() if re.search("deprecat", l, re.I)))[:200]})
    return found


def _top_level_nodes(body, conditional=False):
    for n in body:
        if isinstance(n, ast.Try):
            yield from _top_level_nodes(n.body, True)
            for h in n.handlers:
                yield from _top_level_nodes(h.body, True)
            yield from _top_level_nodes(n.orelse, True)
            yield from _top_level_nodes(n.finalbody, True)
        elif isinstance(n, ast.If):
            yield from _top_level_nodes(n.body, True)
            yield from _top_level_nodes(n.orelse, True)
        else:
            yield n, conditional


def scan_tree(git: Git, ref: str, ref_label: str):
    """Static scan of every pysindy/**.py at ``ref``. Returns dict module -> info."""
    paths = sorted(e["path"] for e in git.ls_tree(ref)
                   if e["path"].startswith("pysindy/") and e["path"].endswith(".py"))
    mods = {}
    for path in paths:
        src = git.show(ref, path)
        tree = ast.parse(src)
        mod = module_name(path)
        is_pkg = path.endswith("__init__.py")
        pkg = mod if is_pkg else mod.rsplit(".", 1)[0]
        info = {"module": mod, "path": path, "is_package": is_pkg, "defs": {}, "imports": {},
                "all": None, "doc": ast.get_docstring(tree) is not None, "n_lines": src.count("\n") + 1,
                "ref_label": ref_label}
        for node, cond in _top_level_nodes(tree.body):
            if isinstance(node, (ast.ImportFrom,)):
                base = node.module or ""
                if node.level:
                    parts = pkg.split(".")
                    parts = parts[: len(parts) - (node.level - 1)]
                    base = ".".join(parts + ([node.module] if node.module else []))
                for a in node.names:
                    if a.name == "*":
                        info["imports"].setdefault("*", []).append(base)
                        continue
                    info["imports"][a.asname or a.name] = {"from": base, "name": a.name, "conditional": cond,
                                                           "line": node.lineno}
            elif isinstance(node, ast.Import):
                for a in node.names:
                    info["imports"][a.asname or a.name.split(".")[0]] = {
                        "from": None, "name": a.name, "conditional": cond, "line": node.lineno}
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                info["defs"][node.name] = _func_rec(node, cond)
            elif isinstance(node, ast.ClassDef):
                info["defs"][node.name] = _class_rec(node, cond)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if not isinstance(t, ast.Name):
                        continue
                    if t.id == "__all__":
                        try:
                            info["all"] = list(ast.literal_eval(node.value))
                        except Exception:
                            info["all"] = None
                        continue
                    if t.id.startswith("__") and t.id != "__version__":
                        continue
                    val = node.value
                    info["defs"][t.id] = {
                        "kind": "variable", "line": node.lineno, "end": getattr(node, "end_lineno", node.lineno),
                        "conditional": cond, "value": ast.unparse(val)[:120] if val is not None else None,
                        "value_name": ast.unparse(val) if isinstance(val, (ast.Name, ast.Attribute)) else None}
        mods[mod] = info
    return mods


def _func_rec(node, cond):
    decos = [ast.unparse(d) for d in node.decorator_list]
    return {"kind": "function", "line": node.lineno, "end": node.end_lineno,
            "deco_line": min([d.lineno for d in node.decorator_list] or [node.lineno]),
            "decorators": decos, "params": params_of(node.args), "signature": f"({ast.unparse(node.args)})",
            "returns": ast.unparse(node.returns) if node.returns else None, "conditional": cond,
            "doc": ast.get_docstring(node) is not None, "deprecations": deprecations_in(node)}


def _class_rec(node, cond):
    members = {}
    for m in node.body:
        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
            r = _func_rec(m, False)
            decos = r["decorators"]
            if "property" in decos or any(d.endswith(".setter") for d in decos):
                r["kind"] = "property"
            elif "classmethod" in decos:
                r["kind"] = "classmethod"
            elif "staticmethod" in decos:
                r["kind"] = "staticmethod"
            else:
                r["kind"] = "method"
            if m.name in members and r["kind"] == "property":  # setter after getter
                members[m.name]["has_setter"] = True
                continue
            members[m.name] = r
        elif isinstance(m, (ast.Assign, ast.AnnAssign)):
            for t in (m.targets if isinstance(m, ast.Assign) else [m.target]):
                if isinstance(t, ast.Name):
                    members[t.id] = {"kind": "class-attribute" if m.value is not None else "annotated-attribute", "line": m.lineno, "end": m.end_lineno,
                                     "value": ast.unparse(m.value)[:120] if m.value is not None else None,
                                     "deprecations": [], "doc": False}
    return {"kind": "class", "line": node.lineno, "end": node.end_lineno,
            "deco_line": min([d.lineno for d in node.decorator_list] or [node.lineno]),
            "bases": [ast.unparse(b) for b in node.bases], "members": members, "conditional": cond,
            "doc": ast.get_docstring(node) is not None, "deprecations": deprecations_in(node)}


class Surface:
    """Resolves bindings, exports and inheritance over a static scan."""

    def __init__(self, mods):
        self.mods = mods

    def resolve(self, mod, name, depth=0):
        """Return ('def', module, name) | ('module', dotted) | ('external', dotted) | None."""
        if depth > 20:
            return None
        info = self.mods.get(mod)
        if info is None:
            return ("external", f"{mod}.{name}")
        d = info["defs"].get(name)
        if d is not None:
            if d["kind"] == "variable" and d.get("value_name") and depth < 20:
                tgt = self.resolve_expr(mod, d["value_name"], depth + 1)
                if tgt and tgt[0] == "def":
                    return ("alias", mod, name, tgt)
            return ("def", mod, name)
        imp = info["imports"].get(name)
        if imp is not None:
            if imp["from"] is None:
                return ("module", imp["name"]) if imp["name"] in self.mods else ("external", imp["name"])
            sub = f"{imp['from']}.{imp['name']}"
            if sub in self.mods:
                return ("module", sub)
            if imp["from"] in self.mods:
                return self.resolve(imp["from"], imp["name"], depth + 1)
            return ("external", sub)
        for star in info["imports"].get("*", []):
            if star in self.mods:
                r = self.resolve(star, name, depth + 1)
                if r and r[0] != "external":
                    return r
        return None

    def resolve_expr(self, mod, expr, depth=0):
        parts = expr.split(".")
        r = self.resolve(mod, parts[0], depth)
        for p in parts[1:]:
            if r is None:
                return None
            if r[0] == "module":
                r = self.resolve(r[1], p, depth + 1)
            else:
                return None
        return r

    def bound_names(self, mod):
        info = self.mods[mod]
        names = set(info["defs"]) | {k for k in info["imports"] if k != "*"}
        for star in info["imports"].get("*", []):
            if star in self.mods:
                names |= self.public_names(star)
        return names

    def public_names(self, mod):
        info = self.mods[mod]
        if info["all"] is not None:
            return set(info["all"])
        return {n for n in self.bound_names(mod) if not n.startswith("_")}

    def class_mro(self, mod, name, seen=None):
        """Static C3-free approximation: DFS left-to-right over pysindy bases."""
        seen = seen or []
        if (mod, name) in seen:
            return seen
        seen.append((mod, name))
        cls = self.mods[mod]["defs"][name]
        for b in cls["bases"]:
            r = self.resolve_expr(mod, b.split("[")[0])
            if r and r[0] == "def" and self.mods[r[1]]["defs"][r[2]]["kind"] == "class":
                self.class_mro(r[1], r[2], seen)
            elif r and r[0] == "external":
                seen.append(("external", r[1]))
            elif r is None:
                seen.append(("external", b))
        return seen


def static_public_surface(surf: Surface):
    """Public symbols (path -> descriptor) used for release deltas.

    Top-level entries are recorded under every public path (package re-exports, ``__all__``
    entries and public module-level definitions). Class members are recorded once, under the
    class's canonical path (fewest dots, then lexicographic), so a module move does not show up
    as a removal plus an addition of every method.
    """
    out, paths_of = {}, collections.defaultdict(list)
    for m in sorted(x for x in surf.mods if not is_private_path(x)):
        info = surf.mods[m]
        names = set(info["all"] or [])
        if info["is_package"]:
            names |= {n for n in surf.bound_names(m) if not n.startswith("_")}
        else:
            names |= {n for n in info["defs"] if not n.startswith("_")}
        for n in sorted(names):
            r = surf.resolve(m, n)
            if r is None or r[0] in ("external", "module"):
                continue
            if r[0] == "alias":
                r = r[3]
            d = surf.mods[r[1]]["defs"][r[2]]
            key = f"{r[1]}.{r[2]}"
            paths_of[key].append(f"{m}.{n}")
            params = d.get("params")
            if d["kind"] == "class":
                params = (d["members"].get("__init__", {}).get("params") or [])[1:]  # drop self
            out[f"{m}.{n}"] = {"kind": d["kind"], "def": key,
                               "params": [(p["name"], p["kind"], p["default"]) for p in params or []]}
    for key, paths in sorted(paths_of.items()):
        mod, name = key.rsplit(".", 1)
        if surf.mods[mod]["defs"][name]["kind"] != "class":
            continue
        canon = min(paths, key=lambda p: (p.count("."), p))
        for (cm, cn) in [x for x in surf.class_mro(mod, name) if x[0] != "external"][::-1]:
            for mn, md in surf.mods[cm]["defs"][cn]["members"].items():
                if (mn.startswith("_") and mn not in PUBLIC_DUNDERS) or mn == "__init__" or \
                        md["kind"] == "annotated-attribute":
                    continue  # constructor is on the class entry; bare annotations are not runtime API
                out[f"{canon}.{mn}"] = {"kind": md["kind"], "def": f"{cm}.{cn}.{mn}",
                                        "params": [(p["name"], p["kind"], p["default"])
                                                   for p in md.get("params", [])]}
    return out


# --------------------------------------------------------------------------- runtime probe
RUNTIME_PROBE = r'''
import importlib, inspect, json, sys, warnings
warnings.simplefilter("ignore")
mods = json.loads(sys.argv[1])
out = {"modules": {}, "errors": {}}
def sig(obj):
    try:
        s = inspect.signature(obj)
    except Exception as e:
        return None
    return [[p.name, str(p.kind), None if p.default is inspect._empty else repr(p.default)[:120]]
            for p in s.parameters.values()]
def kind_of(raw):
    if isinstance(raw, property): return "property"
    if isinstance(raw, classmethod): return "classmethod"
    if isinstance(raw, staticmethod): return "staticmethod"
    if inspect.isfunction(raw): return "method"
    t = type(raw).__name__
    if t == "RequestMethod": return "sklearn-generated"
    return "attribute:" + t
for m in mods:
    try:
        mod = importlib.import_module(m)
    except Exception as e:
        out["errors"][m] = repr(e); continue
    names = {}
    for n in sorted(vars(mod)):
        if n.startswith("__") and n != "__version__": continue
        o = getattr(mod, n)
        rec = {"type": "module" if inspect.ismodule(o) else "class" if inspect.isclass(o) else
               "function" if callable(o) else "other",
               "module": getattr(o, "__name__", None) if inspect.ismodule(o) else getattr(o, "__module__", None),
               "qualname": getattr(o, "__qualname__", None)}
        if rec["type"] in ("class", "function"):
            try:
                rec["line"] = inspect.getsourcelines(o)[1]
            except Exception:
                rec["line"] = None
        if rec["type"] == "function":
            rec["sig"] = sig(o)
        if rec["type"] == "class" and (rec["module"] or "").startswith("pysindy") and rec["qualname"] == n \
                and rec["module"] == m:
            rec["mro"] = [k.__module__ + "." + k.__qualname__ for k in o.__mro__]
            rec["sig"] = sig(o)
            mem = {}
            for a in sorted(dir(o)):
                if a.startswith("_") and a not in ("__init__", "__call__", "__add__", "__mul__", "__rmul__"):
                    continue
                owner = next((k for k in o.__mro__ if a in k.__dict__), None)
                if owner is None: continue
                raw = owner.__dict__[a]
                ent = {"owner": owner.__module__ + "." + owner.__qualname__, "kind": kind_of(raw)}
                if ent["kind"] in ("method", "classmethod", "staticmethod"):
                    ent["sig"] = sig(getattr(o, a))
                mem[a] = ent
            rec["members"] = mem
        names[n] = rec
    out["modules"][m] = {"names": names, "file": getattr(mod, "__file__", None)}
import pysindy
out["pysindy_version"] = getattr(pysindy, "__version__", None)
out["pysindy_file"] = pysindy.__file__
print(json.dumps(out, sort_keys=True))
'''


def run_runtime_probe(ref_python, modules, workdir):
    p = subprocess.run([ref_python, "-I", "-c", RUNTIME_PROBE, json.dumps(modules)], capture_output=True,
                       text=True, cwd=workdir, env={**os.environ, "OMP_NUM_THREADS": "1",
                                                    "JAX_PLATFORMS": "cpu"})
    if p.returncode != 0:
        raise RuntimeError("runtime probe failed: " + p.stderr[-2000:])
    return json.loads(p.stdout.strip().splitlines()[-1])


def ref_env_versions(ref_python, workdir):
    code = ("import json,sys,importlib\nout={'python':sys.version.split()[0],'executable':sys.executable}\n"
            "for m in ['pysindy','numpy','scipy','sklearn','cvxpy','derivative','jax','numpyro','gurobipy',"
            "'pytest']:\n  try:\n    mod=importlib.import_module(m); out[m]=getattr(mod,'__version__',None)\n"
            "  except Exception as e: out[m]='unavailable: '+type(e).__name__\n"
            "import pysindy; out['pysindy_file']=pysindy.__file__\nprint(json.dumps(out,sort_keys=True))")
    p = subprocess.run([ref_python, "-I", "-c", code], capture_output=True, text=True, cwd=workdir,
                       env={**os.environ, "JAX_PLATFORMS": "cpu"})
    return json.loads(p.stdout.strip().splitlines()[-1])


# --------------------------------------------------------------------------- inventories
def classify_file(path: str):
    name = path.rsplit("/", 1)[-1]
    if path.startswith("pysindy/"):
        return "source", "package-module" if path.endswith(".py") else "package-data"
    if path.startswith("test/"):
        if name == "conftest.py":
            return "test", "fixtures-conftest"
        if name.endswith(".py"):
            return "test", "test-module"
        return "fixture/data", "test-data"
    if path.startswith("examples/data/"):
        return "fixture/data", "example-dataset"
    if path.startswith("examples/"):
        if name.endswith(".ipynb"):
            return "notebook", "example-notebook"
        if name in ("mock_data.py",):
            return "fixture/data", "example-mock-data"
        if name == "example_data.py":
            return "fixture/data", "example-data-generator"
        if name == "utils.py":
            return "example", "example-helper-module"
        if name == "publish_notebook.py":
            return "other", "example-publishing-tool"
        if name.endswith(".py"):
            return "example", "example-script"
        if name == "external.yml":
            return "example", "external-example-index"
        return "doc", "example-readme"
    if path.startswith("docs/"):
        if name.endswith(".ipynb"):
            return "notebook", "docs-notebook"
        if name == "conf.py":
            return "config/ci", "sphinx-config"
        if name.endswith((".png", ".jpg", ".npy")):
            return "fixture/data", "docs-asset"
        if name.endswith((".py", ".rb")):
            return "other", "docs-script"
        return "doc", "docs-page"
    if path.startswith(".github/"):
        return "config/ci", "github"
    if path.startswith("asv_bench/"):
        return "other", "asv-benchmark"
    if name in ("README.rst", "LICENSE", "citation.cff"):
        return "doc", "project-metadata"
    if name in ("pyproject.toml", ".flake8", ".pre-commit-config.yaml", ".readthedocs.yml", "MANIFEST.in",
                ".gitignore", ".gitattributes", ".git_archival.txt"):
        return "config/ci", "build-or-repo-config"
    return "other", "unclassified-remainder"


def build_files(git, ref):
    recs = []
    for e in git.ls_tree(ref):
        role, sub = classify_file(e["path"])
        recs.append({"id": f"FILE:{e['path']}", "path": e["path"], "location": loc(ref, e["path"]),
                     "role": role, "subrole": sub, "blob": e["blob"], "mode": e["mode"], "size": e["size"]})
    return sorted(recs, key=lambda r: r["id"])


def build_api(surf: Surface, runtime, ref):
    recs = {}
    mods = surf.mods

    def add(r):
        assert r["id"] not in recs, r["id"]
        recs[r["id"]] = r

    # exports: every name bound by a public package namespace, plus every __all__ entry
    export_targets = collections.defaultdict(list)
    exports = []
    for m in sorted(mods):
        info = mods[m]
        if is_private_path(m):
            continue
        names = set(info["all"] or [])
        if info["is_package"]:
            names |= {n for n in surf.bound_names(m) if not n.startswith("_")}
            names |= {"__version__"} & set(info["defs"])
        for n in sorted(names):
            r = surf.resolve(m, n)
            tgt, tkind = None, None
            if r is None:
                tkind = "unresolved"
            elif r[0] == "module":
                tgt, tkind = f"API:{r[1]}", "module"
            elif r[0] in ("def", "alias"):
                rr = r[3] if r[0] == "alias" else r
                tgt, tkind = f"API:{rr[1]}.{rr[2]}", mods[rr[1]]["defs"][rr[2]]["kind"]
            else:
                tgt, tkind = f"ext:{r[1]}", "external"
            imp = info["imports"].get(n, {})
            exports.append((m, n, tgt, tkind, n in (info["all"] or []), bool(imp.get("conditional")),
                            imp.get("line") or info["defs"].get(n, {}).get("line")))
            if tgt and tgt.startswith("API:") and info["is_package"] or (tgt and n in (info["all"] or [])):
                export_targets[tgt].append(f"{m}.{n}")

    # modules
    for m in sorted(mods):
        info = mods[m]
        add({"id": f"API:{m}", "kind": "module", "name": m, "module": m,
             "location": loc(ref, info["path"]), "visibility": "private" if is_private_path(m) else "public",
             "private_reason": "underscore-module" if is_private_path(m) else None,
             "public_level": None if is_private_path(m) else ("package" if info["is_package"] else "module"),
             "all": info["all"], "has_docstring": info["doc"], "exported_as": [], "deprecations": []})
    # module-level definitions
    for m in sorted(mods):
        info = mods[m]
        for n, d in sorted(info["defs"].items()):
            did = f"API:{m}.{n}"
            exported_as = sorted(set(export_targets.get(did, [])))
            if n.startswith("_") and n != "__version__":
                vis, reason, level = "private", "underscore-name", None
            elif exported_as:
                vis, reason, level = "public", None, "exported"
            elif not is_private_path(m):
                vis, reason, level = "public", None, "module"
            else:
                vis, reason, level = "private", "private-module-not-exported", None
            kind = d["kind"]
            alias_of = None
            if kind == "variable":
                r = surf.resolve(m, n)
                if r and r[0] == "alias":
                    kind, alias_of = "alias", f"API:{r[3][1]}.{r[3][2]}"
                else:
                    kind = "constant"
            rec = {"id": did, "kind": kind, "name": n, "module": m, "qualname": n,
                   "location": loc(ref, info["path"], d["line"], d.get("end")),
                   "visibility": vis, "private_reason": reason, "public_level": level,
                   "exported_as": exported_as, "in_all": any(n in (mods[e.rsplit('.', 1)[0]]["all"] or [])
                                                            for e in exported_as) or n in (info["all"] or []),
                   "conditional_import": d.get("conditional", False), "deprecations": d.get("deprecations", []),
                   "has_docstring": d.get("doc", False)}
            if alias_of:
                rec["alias_of"] = alias_of
            if kind == "variable" or kind in ("constant", "alias"):
                rec["value"] = d.get("value")
            if d["kind"] == "function":
                rec.update(signature=d["signature"], params=d["params"], decorators=d["decorators"])
            if d["kind"] == "class":
                rec.update(bases=d["bases"], decorators=[])
                init = d["members"].get("__init__")
                if init:
                    rec.update(signature=init["signature"], params=init["params"])
            add(rec)
            if d["kind"] != "class":
                continue
            cls_public = vis == "public"
            for mn, md in sorted(d["members"].items()):
                mid = f"{did}.{mn}"
                if not cls_public:
                    mvis, mreason = "private", "member-of-private-class"
                elif mn.startswith("_") and mn not in PUBLIC_DUNDERS:
                    mvis, mreason = "private", ("dunder-internal" if mn.startswith("__") else "underscore-name")
                else:
                    mvis, mreason = "public", None
                mrec = {"id": mid, "kind": md["kind"], "name": mn, "module": m, "qualname": f"{n}.{mn}",
                        "owner_class": did, "location": loc(ref, info["path"], md["line"], md.get("end")),
                        "visibility": mvis, "private_reason": mreason, "public_level": level if mvis == "public" else None,
                        "inherited_from": None, "deprecations": md.get("deprecations", []),
                        "has_docstring": md.get("doc", False), "exported_as": []}
                if "params" in md:
                    mrec.update(signature=md["signature"], params=md["params"], decorators=md["decorators"])
                if md["kind"] == "class-attribute":
                    mrec["value"] = md.get("value")
                if md.get("has_setter"):
                    mrec["has_setter"] = True
                add(mrec)
    # inherited public members (pysindy ancestors statically; third-party ancestors from runtime)
    for rid, rec in sorted(list(recs.items())):
        if rec["kind"] != "class" or rec["visibility"] != "public":
            continue
        m, n = rec["module"], rec["name"]
        own = set(mods[m]["defs"][n]["members"])
        mro = surf.class_mro(m, n)
        static_inh = {}
        for cm, cn in mro[1:]:
            if cm == "external":
                continue
            for mn, md in mods[cm]["defs"][cn]["members"].items():
                if mn in own or mn in static_inh:
                    continue
                if mn.startswith("_") and mn not in PUBLIC_DUNDERS:
                    continue
                static_inh[mn] = (f"API:{cm}.{cn}.{mn}", md)
        rt_cls = runtime["modules"].get(m, {}).get("names", {}).get(n, {})
        rt_mem = rt_cls.get("members", {})
        rec["static_mro"] = [f"{a}.{b}" if a != "external" else f"ext:{b}" for a, b in mro]
        rec["runtime_mro"] = rt_cls.get("mro")
        for mn, (src, md) in sorted(static_inh.items()):
            add({"id": f"{rid}.{mn}", "kind": "inherited-" + md["kind"], "name": mn, "module": m,
                 "qualname": f"{n}.{mn}", "owner_class": rid, "inherited_from": src,
                 "location": recs[src]["location"] if src in recs else None, "visibility": "public",
                 "private_reason": None, "public_level": rec["public_level"], "deprecations": [],
                 "has_docstring": md.get("doc", False), "exported_as": [],
                 **({"signature": md["signature"], "params": md["params"]} if "params" in md else {})})
        ndarray_count = 0
        for mn, ent in sorted(rt_mem.items()):
            if mn in own or mn in static_inh:
                continue
            owner = ent["owner"]
            if owner.startswith("numpy."):
                ndarray_count += 1
                continue
            if owner.startswith("builtins."):
                continue  # object.__init__ etc.
            if owner.startswith("pysindy") and ent["kind"] != "sklearn-generated":
                continue  # pysindy-defined member missing statically: reported by cross-check
            src = ("ext:sklearn-metadata-routing." + mn) if ent["kind"] == "sklearn-generated" else f"ext:{owner}.{mn}"
            add({"id": f"{rid}.{mn}", "kind": "inherited-external", "name": mn, "module": m,
                 "qualname": f"{n}.{mn}", "owner_class": rid, "inherited_from": src, "location": None,
                 "visibility": "public", "private_reason": None, "public_level": rec["public_level"],
                 "deprecations": [], "has_docstring": None, "exported_as": [], "runtime_kind": ent["kind"],
                 "runtime_params": ent.get("sig")})
        if ndarray_count:
            rec["external_inherited_omitted"] = f"{ndarray_count} public members inherited from numpy.ndarray " \
                                                "(not enumerated individually)"
    # export records
    for m, n, tgt, tkind, in_all, cond, line in exports:
        eid = f"EXP:{m}.{n}"
        add({"id": eid, "kind": "export", "name": n, "module": m, "target": tgt, "target_kind": tkind,
             "in_all": in_all, "conditional_import": cond,
             "location": loc(ref, mods[m]["path"], line) if line else loc(ref, mods[m]["path"]),
             "visibility": "public", "private_reason": None, "public_level": "exported",
             "alias": bool(tgt and tgt.startswith("API:") and tgt.rsplit(".", 1)[-1] != n and tkind != "module"),
             "deprecations": []})
    # documented-API expectation (docs/api.rst: autosummary recursive, autosummary_ignore_module_all=False)
    for r in recs.values():
        if r["visibility"] != "public" or r["kind"] in ("export",):
            r["documented"] = None
            continue
        m = r["module"]
        info = mods[m]
        top = r.get("owner_class")
        name = recs[top]["name"] if top else r["name"]
        if r["kind"] == "module":
            r["documented"] = "expected-autosummary-module"
        elif info["all"] is not None:
            r["documented"] = "expected-via-__all__" if name in info["all"] else "not-in-__all__-of-defining-module"
        else:
            r["documented"] = "expected-module-member" if not is_private_path(m) else \
                ("expected-via-reexport" if recs.get(f"API:{m}.{name}", {}).get("in_all") else "not-documented")
    cross_check(recs, surf, runtime)
    return [recs[k] for k in sorted(recs)]


def _cmp_params(static_params, rt_sig):
    if rt_sig is None:
        return "runtime-signature-unavailable"
    s = [(p["name"], p["kind"], p["default"] is not None) for p in static_params]
    r = [(a, k, d is not None) for a, k, d in rt_sig]
    if s and s[0][0] in ("self", "cls") and (not r or r[0][0] != s[0][0]):
        s = s[1:]
    return "match" if s == r else f"mismatch static={s} runtime={r}"


def cross_check(recs, surf, runtime):
    rtm = runtime["modules"]
    for r in recs.values():
        r["runtime"] = None
    for m, info in surf.mods.items():
        rt = rtm.get(m)
        if rt is None:
            recs[f"API:{m}"]["runtime"] = "import-failed: " + runtime["errors"].get(m, "not probed")
            continue
        recs[f"API:{m}"]["runtime"] = "imported"
        names = rt["names"]
        for n, d in info["defs"].items():
            rid = f"API:{m}.{n}"
            if rid not in recs:
                continue
            rn = names.get(n)
            if rn is None:
                recs[rid]["runtime"] = "static-only (name absent at runtime)"
                continue
            if d["kind"] in ("function", "class"):
                if rn.get("module") != m or rn.get("qualname") != n:
                    recs[rid]["runtime"] = f"rebound at runtime to {rn.get('module')}.{rn.get('qualname')}"
                    continue
                line_ok = rn.get("line") in (d["line"], d.get("deco_line"))
                res = "match" if line_ok else f"line-mismatch static={d['line']} runtime={rn.get('line')}"
                params = d.get("params") if d["kind"] == "function" else \
                    d["members"].get("__init__", {}).get("params")
                if params is not None:
                    pc = _cmp_params(params, rn.get("sig"))
                    if pc != "match":
                        res = pc if res == "match" else res + "; " + pc
                recs[rid]["runtime"] = res
            else:
                recs[rid]["runtime"] = "match" if rn else "static-only"
            if d["kind"] == "class":
                rmem = rn.get("members", {})
                for mn, md in d["members"].items():
                    mid = f"{rid}.{mn}"
                    if mid not in recs:
                        continue
                    if mn.startswith("_") and mn not in PUBLIC_DUNDERS:
                        recs[mid]["runtime"] = "not-probed (private member)"
                        continue
                    e = rmem.get(mn)
                    if e is None and md["kind"] == "annotated-attribute":
                        recs[mid]["runtime"] = "annotation-only (instance attribute declared in class body)"
                    elif e is None:
                        recs[mid]["runtime"] = "static-only (member absent at runtime)"
                    elif e["owner"] != f"{m}.{n}":
                        recs[mid]["runtime"] = f"owner-mismatch runtime={e['owner']}"
                    elif "params" in md and e.get("sig") is not None:
                        recs[mid]["runtime"] = _cmp_params(md["params"], e["sig"])
                    else:
                        recs[mid]["runtime"] = "match"
                # inherited
                for mn, e in rmem.items():
                    iid = f"{rid}.{mn}"
                    if iid in recs and recs[iid]["kind"].startswith("inherited-") and recs[iid]["runtime"] is None:
                        src = recs[iid]["inherited_from"]
                        if src.startswith("API:"):
                            exp = src[4:].rsplit(".", 1)[0]
                            recs[iid]["runtime"] = "match" if e["owner"] == exp else f"owner-mismatch runtime={e['owner']}"
                        else:
                            recs[iid]["runtime"] = "runtime-only (third-party base)"
                for mn, e in rmem.items():
                    iid = f"{rid}.{mn}"
                    if iid not in recs and e["owner"].startswith("pysindy"):
                        # runtime member with no static record (e.g. dynamic attribute)
                        recs[rid].setdefault("runtime_only_members", []).append(mn)
        # export-level comparison for package namespaces
        if info["is_package"] and not is_private_path(m):
            rt_pub = {n for n, v in names.items() if not n.startswith("_") and
                      ((v.get("module") or "").startswith("pysindy"))}
            st_pub = {n for n in surf.bound_names(m) if not n.startswith("_")}
            st_pub = {n for n in st_pub if (surf.resolve(m, n) or ("external",))[0] != "external"}
            recs[f"API:{m}"]["runtime_namespace"] = {
                "runtime_only": sorted(rt_pub - st_pub), "static_only": sorted(st_pub - rt_pub)}
    for r in recs.values():
        if r["kind"] == "export":
            m = r["module"]
            present = r["name"] in rtm.get(m, {}).get("names", {})
            r["runtime"] = "present" if present else "absent-at-runtime"
        elif r["runtime"] is None:
            r["runtime"] = "not-probed"


# ----- capability mapping
def build_row_index(rows, ref_paths_res, main_res, ref, main_label, line_counts):
    idx = {}
    for row in rows:
        c = row["cells"]
        locs, unres = parse_locations(c[2], ref_paths_res, main_res, ref, main_label, line_counts)
        iloc, iunres = parse_locations(c[4], ref_paths_res, main_res, ref, main_label, line_counts)
        idx[row["id"]] = {
            "tokens": ident_tokens(c[1]), "loc_tokens": ident_tokens(c[2]), "headline": headline(c[1]),
            "locations": locs, "unresolved": unres, "issue_locations": iloc, "issue_unresolved": iunres,
            "main_only": "-M" in row["id"], "area": row["id"].split("-")[0],
            "not_in_ref": "not in v2.1.0" in c[2], "text": c[1]}
    return idx


def map_api_to_capabilities(api, row_index):
    """Map every non-export API record to FEATURE_MATRIX rows (v2.1.0 rows only).

    Link methods, strongest first: ``location-range`` (the definition's line span intersects a
    line range cited in the row's location cell), ``location-file`` (modules: file cited),
    ``name`` / ``name+class`` / ``name+headline-class`` (backticked identifiers in the capability
    cell), ``name (third-party inherited)``, then ``inherited-from-mapped-definition`` and
    ``override-of-mapped-member`` (propagated through the class hierarchy).
    """
    by_id = {r["id"]: r for r in api}
    for r in api:
        r["capability_ids"], r["capability_link_method"] = [], None
    v_rows = {rid: ri for rid, ri in row_index.items() if not ri["main_only"]}
    links_of = {}
    for r in api:
        if r["kind"] == "export":
            continue
        links = {}
        name = r["name"]
        cls = by_id.get(r.get("owner_class") or "")
        path, a, b = None, None, None
        mloc = re.match(r"v[^:]+:([^:]+)(?::L(\d+)(?:-L(\d+))?)?$", r.get("location") or "")
        if mloc and not r["kind"].startswith("inherited-"):
            path = mloc.group(1)
            a = int(mloc.group(2)) if mloc.group(2) else None
            b = int(mloc.group(3)) if mloc.group(3) else a
        ancestors = set()
        if cls:
            for x in (cls.get("static_mro") or []) + (cls.get("runtime_mro") or []):
                ancestors.add(x.rsplit(".", 1)[-1])
        for rid, ri in v_rows.items():
            toks = ri["tokens"]
            how = None
            if r["kind"] == "module":
                if path and any(l["path"] == path for l in ri["locations"]):
                    how = "location-file"
            else:
                if path and a:
                    for l in ri["locations"]:
                        if l["path"] == path and l["start"] and l["start"] <= b and l["end"] >= a:
                            how = "location-range"
                            break
                if how is None and name in toks and not ri["not_in_ref"]:
                    if r["kind"] == "inherited-external":
                        if re.search(r"sklearn|BaseEstimator|TransformerMixin|LinearRegression", ri["text"]):
                            how = "name+sklearn (third-party inherited)"
                    elif cls is None:
                        how = "name"
                    elif f"{cls['name']}.{name}" in toks or cls["name"] in toks or ancestors & toks:
                        how = "name+class"
                    elif ri["headline"] and ri["headline"].split(".")[0] in ancestors | {cls["name"]}:
                        how = "name+headline-class"
            if how:
                links[rid] = how
        if not links and path and r["kind"] in ("function", "class") and r.get("owner_class") is None:
            citing = sorted(rid for rid, ri in v_rows.items() if any(l["path"] == path for l in ri["locations"]))
            if 0 < len(citing) <= 4:
                links = {rid: "location-file (file cited by <=4 rows)" for rid in citing}
        links_of[r["id"]] = links
    # propagate through inheritance: inherited members take their definition's rows; unmapped
    # overrides take the rows of the same-named member of the nearest mapped ancestor.
    for r in api * 2:
        if r["kind"] == "export" or links_of.get(r["id"]):
            continue
        src = r.get("inherited_from") or ""
        if r["kind"].startswith("inherited-") and src.startswith("API:") and links_of.get(src):
            links_of[r["id"]] = {k: "inherited-from-mapped-definition" for k in links_of[src]}
            continue
        cls = by_id.get(r.get("owner_class") or "")
        if cls and r["kind"] in ("method", "property", "classmethod", "staticmethod"):
            for anc in (cls.get("static_mro") or [])[1:]:
                aid = f"API:{anc}.{r['name']}"
                if links_of.get(aid):
                    links_of[r["id"]] = {k: "override-of-mapped-member" for k in links_of[aid]}
                    break
    for r in api:
        if r["kind"] == "export":
            continue
        links = links_of.get(r["id"], {})
        r["capability_ids"] = sorted(links)
        r["capability_link_method"] = {k: links[k] for k in sorted(links)} or None
    for r in api:
        if r["kind"] == "export" and r.get("target") in by_id:
            r["capability_ids"] = list(by_id[r["target"]]["capability_ids"])
            r["capability_link_method"] = {k: "via-export-target" for k in r["capability_ids"]} or None


# ----- tests
def collect_tests(git, ref, ref_python, scratch):
    work = Path(scratch) / "collect"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    data = subprocess.run(["git", "-C", git.repo, "archive", ref, "test", "examples", "pyproject.toml"],
                          capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        tf.extractall(work, filter="data") if sys.version_info >= (3, 12) else tf.extractall(work)
    for dp, dn, fn in os.walk(work):
        for f in fn + dn:
            os.chmod(os.path.join(dp, f), 0o755 if f in dn else 0o644)
    p = subprocess.run([ref_python, "-m", "pytest", "test", "--collect-only", "-q", "-m", "",
                        "-p", "no:cacheprovider", "-W", "ignore"], capture_output=True, text=True, cwd=work,
                       env={**os.environ, "OMP_NUM_THREADS": "1", "JAX_PLATFORMS": "cpu"})
    ids = sorted({l.strip() for l in p.stdout.splitlines() if "::" in l and not l.startswith(" ")})
    errors = [l for l in p.stdout.splitlines() if l.startswith("ERROR") or "error" in l.lower() and "collected" in l]
    summary = next((l for l in p.stdout.splitlines()[::-1] if "collected" in l or "tests collected" in l), "")
    shutil.rmtree(work, ignore_errors=True)
    summary = re.sub(r"\s+in [\d.]+s\b.*$", "", summary.strip())  # drop wall time (determinism)
    return ids, {"returncode": p.returncode, "summary": summary, "errors": errors,
                 "command": f"{ref_python} -m pytest test --collect-only -q -m '' -p no:cacheprovider -W ignore "
                            f"(in a disposable `git archive {ref} test examples pyproject.toml` copy)"}


def parse_junit(path: Path):
    out = {}
    root = ET.parse(path).getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    for tc in root.iter("testcase"):
        cls, name = tc.get("classname"), tc.get("name")
        outcome, reason = "passed", None
        for c in tc:
            if c.tag in ("failure", "error", "skipped"):
                outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[c.tag]
                msg = c.get("message") or ""
                if c.tag != "skipped":
                    txt = re.sub(r"#x1B\[[0-9;]*m", "", c.text or "")
                    hits = [l.strip().lstrip("E").strip() for l in txt.splitlines()
                            if re.search(r"\w(Error|Exception)\b.*:", l) and "CellExecutionError" not in l
                            and "Traceback" not in l and "raise" not in l]
                    msg = hits[-1] if hits else msg.splitlines()[0] if msg else ""
                reason = msg[:300]
        out[(cls, name)] = {"outcome": outcome, "reason": reason, "time": tc.get("time")}
    return out, dict(suite.attrib)


def nodeid_to_junit(nodeid):
    path, _, rest = nodeid.partition("::")
    parts = rest.split("::")
    mod = path[:-3].replace("/", ".")
    return ".".join([mod] + parts[:-1]), parts[-1]


def _idents(node):
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            out.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            out.add(sub.attr)
        elif isinstance(sub, ast.keyword) and sub.arg:
            out.add(sub.arg)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out |= set(re.findall(r"[A-Za-z_]\w{1,30}", sub.value))
    return out


def _param_id_part(argname, value, idx):
    if isinstance(value, ast.Constant) and isinstance(value.value, (str, int, float, bool)) or \
            isinstance(value, ast.Constant) and value.value is None:
        return str(value.value)
    if isinstance(value, ast.Call) and ast.unparse(value.func).endswith("lazy_fixture") and value.args and \
            isinstance(value.args[0], ast.Constant):
        return str(value.args[0].value)  # pytest-lazy-fixture IDs are the fixture name
    return f"{argname}{idx}"


def _parametrize_spec(deco):
    """(argnames, [(id components, identifiers)]) for @pytest.mark.parametrize without ids=."""
    if not (isinstance(deco, ast.Call) and ast.unparse(deco.func).endswith("parametrize") and len(deco.args) >= 2):
        return None
    if any(k.arg == "ids" for k in deco.keywords):
        return None
    a0, vals = deco.args[0], deco.args[1]
    if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
        names = [x.strip() for x in a0.value.split(",") if x.strip()]
    elif isinstance(a0, (ast.List, ast.Tuple)):
        names = [getattr(e, "value", "") for e in a0.elts]
    else:
        return None
    if not isinstance(vals, (ast.List, ast.Tuple)):
        return None
    elems = []
    for idx, v in enumerate(vals.elts):
        if isinstance(v, ast.Call) and ast.unparse(v.func).endswith("param"):
            return None
        parts = v.elts if len(names) > 1 and isinstance(v, (ast.Tuple, ast.List)) else [v]
        comps = [_param_id_part(nm, pv, idx) for nm, pv in zip(names, parts)]
        elems.append((comps, _idents(v)))
    return names, elems


def case_idents(f, param):
    """Identifiers for one collected case: body + the parametrize elements matching its ID."""
    if not f["param_specs"] or param is None:
        return f["idents"] | f["deco_idents"]
    comps = set(param.split("-"))
    out, matched_all = set(f["idents"]), True
    for names, elems in f["param_specs"]:
        hit = [ids for c, ids in elems if set(c) <= comps]
        if len(hit) == 1:
            out |= hit[0]
        else:
            matched_all = False
    if not matched_all:
        out |= f["deco_idents"]
    return out


def scan_test_sources(git, ref):
    funcs, mods = {}, {}
    for e in git.ls_tree(ref):
        p = e["path"]
        if not (p.startswith("test/") and p.endswith(".py")):
            continue
        src = git.show(ref, p)
        tree = ast.parse(src)
        imports = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imports |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
                imports.add(n.module.split(".")[0])
        priv_imports = sorted({f"{n.module}.{a.name}" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
                               and (n.module or "").startswith("pysindy") for a in n.names if a.name.startswith("_")})
        mods[p] = {"optional_imports": sorted(imports & set(OPTIONAL_DEPS)), "private_imports": priv_imports,
                   "local_defs": sorted(n.name for n in tree.body if isinstance(
                       n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))),
                   "module_skip": any(isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "pytestmark"
                                                                         for t in n.targets) for n in tree.body)}
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"):
                decos = [ast.unparse(d) for d in n.decorator_list]
                seg = ast.get_source_segment(src, n) or ""
                deco_src = " ".join(decos)
                idents = set()
                for stmt in n.body:
                    idents |= _idents(stmt)
                deco_idents, specs = set(), []
                for d in n.decorator_list:
                    deco_idents |= _idents(d)
                    spec = _parametrize_spec(d)
                    if spec:
                        specs.append(spec)
                idents |= {a.arg for a in n.args.args}
                markers = sorted({m.group(1) for m in re.finditer(r"pytest\.mark\.(\w+)", deco_src)})
                funcs[(p, n.name)] = {"line": min([d.lineno for d in n.decorator_list] or [n.lineno]),
                                      "def_line": n.lineno, "end": n.end_lineno, "markers": markers,
                                      "idents": idents, "deco_idents": deco_idents, "param_specs": specs,
                                      "source": seg, "decorators": decos, "args": [a.arg for a in n.args.args],
                                      "name_words": set(n.name.split("_")[1:])}
    return funcs, mods


# Third-party packages that upstream tests import but that the candidate environment (NumPy/SciPy, plus
# generic test tooling: pytest, hypothesis, scikit-learn, nbformat/nbconvert/ipykernel) does not provide.
HEAVY_EXTRAS = {"jax": "JAX (SBR/numpyro backend)", "numpyro": "numpyro (SBR)", "cvxpy": "cvxpy (constrained solvers)",
                "gurobipy": "Gurobi (MIOSR, restricted licence)", "derivative": "derivative (SINDyDerivative backend)",
                "deeptime": "deeptime"}
CAP_OK = ("native", "compatibility adapter")


def resolve_pysindy_symbol(dotted, api_by_id):
    """Map an imported pysindy dotted name to (api id or None, capability ids)."""
    for key in (f"EXP:{dotted}", f"API:{dotted}"):
        a = api_by_id.get(key)
        if a:
            return a["id"], list(a.get("capability_ids") or [])
    return None, []


def module_feasibility(git, ref, api_by_id, caps_by_id):
    """Module-level feasibility of replaying each upstream test module against a candidate (review M-1).

    For every ``test/**.py`` (including ``conftest.py``) list each module-level import (also inside
    module-level ``try``/``if``) with its disposition. An import *blocks* unchanged replay when it is a
    private upstream symbol, a pysindy symbol none of whose capability rows is native or
    compatibility-adapter (omitted, deferred, benchmark-only), an unresolved pysindy symbol, or a heavy
    third-party extra outside the candidate environment. Also records pytest fixtures defined in each
    module, the names they use, and which fixtures are blocked (transitively through fixture arguments).
    """
    out = {}
    for e in git.ls_tree(ref):
        p = e["path"]
        if not (p.startswith("test/") and p.endswith(".py")):
            continue
        tree = ast.parse(git.show(ref, p))
        imports = []
        for node, cond in _top_level_nodes(tree.body):
            if isinstance(node, ast.ImportFrom) and not node.level:
                base = node.module or ""
                for a in node.names:
                    imports.append((base, a.name, a.asname or a.name, node.lineno, cond))
            elif isinstance(node, ast.Import):
                for a in node.names:
                    imports.append((a.name, None, a.asname or a.name.split(".")[0], node.lineno, cond))
        recs = []
        for base, name, bound, line, cond in imports:
            root = base.split(".")[0]
            dotted = f"{base}.{name}" if name else base
            r = {"import": dotted, "bound_name": bound, "line": line, "conditional": cond, "blocking": False,
                 "reason": None, "api_id": None, "capability_ids": []}
            if root == "pysindy":
                if dotted in ("pysindy",):
                    r["reason"] = "package namespace (import bridge)"
                elif is_private_path(dotted):
                    r.update(blocking=True, reason="private upstream symbol")
                else:
                    aid, cids = resolve_pysindy_symbol(dotted, api_by_id)
                    disp = sorted({caps_by_id[c]["disposition"] for c in cids if c in caps_by_id})
                    r.update(api_id=aid, capability_ids=sorted(cids))
                    if aid is None:
                        r.update(blocking=True, reason="unresolved pysindy symbol")
                    elif not set(disp) & set(CAP_OK):
                        r.update(blocking=True, reason="capability " + ",".join(sorted(cids)) + " is " +
                                 "/".join(disp or ["unmapped"]))
                    else:
                        r["reason"] = "available through the import bridge (" + "/".join(disp) + ")"
            elif root in HEAVY_EXTRAS:
                r.update(blocking=True, reason=f"heavy extra outside the candidate environment: {HEAVY_EXTRAS[root]}")
            else:
                r["reason"] = "standard library or test tooling"
            recs.append(r)
        blocked_names = {r["bound_name"] for r in recs if r["blocking"]}
        # module-level statements (other than defs/imports) that use a blocked name run at import time
        import_time = sorted({n for node in tree.body if not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
            for n in _idents(node) if n in blocked_names})
        fixtures = {}
        for n in tree.body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                    re.fullmatch(r"(pytest\.)?fixture", ast.unparse(d.func if isinstance(d, ast.Call) else d))
                    for d in n.decorator_list):
                body = set()
                for stmt in n.body:
                    body |= _idents(stmt)
                deco = set()
                for d in n.decorator_list:
                    deco |= _idents(d)  # params=["fixture_name", ...] + request.getfixturevalue
                fixtures[n.name] = {"args": [a.arg for a in n.args.args] + sorted(deco),
                                    "uses": sorted(body & blocked_names),
                                    "line": n.lineno}
        out[p] = {"imports": recs, "blocking": [f"{r['import']} ({r['reason']})" for r in recs if r["blocking"]],
                  "blocked_names": sorted(blocked_names), "import_time_uses": import_time, "fixtures": fixtures}
    # fixture blocking closure: module fixtures may request conftest fixtures and vice versa
    conf = out.get("test/conftest.py", {"fixtures": {}})
    for p, m in out.items():
        visible = {**conf["fixtures"], **m["fixtures"]}
        why = {k: [f"uses {u}" for u in v["uses"]] for k, v in visible.items() if v["uses"]}
        changed = True
        while changed:
            changed = False
            for k, v in visible.items():
                if k not in why and any(a in why for a in v["args"]):
                    why[k] = [f"requests blocked fixture {a}" for a in v["args"] if a in why]
                    changed = True
        m["visible_fixtures"] = sorted(visible)
        m["blocked_fixtures"] = {k: why[k] for k in sorted(why)}
    return out


# Rows that tests use incidentally (data generators, the array container). They are primary only
# inside their own test module.
INCIDENTAL = {**{f"UTL-{i}": ("test/utils/test_odes.py",) for i in range(13, 20)},
              "UTL-01": ("test/utils/test_axes.py",)}
FN_ROWS = {}  # module-level function name -> rows its definition maps to by location (set in main)


TOKEN_DF = collections.Counter()  # token -> number of v2.1.0 rows using it (set in main)


def _idf(tok):
    import math
    n = TOKEN_DF.get("__rows__", 1)
    return math.log((n + 1) / (TOKEN_DF.get(tok, 0) + 1)) + 0.1


def score_rows(idents, row_index, api_names, area_pref=(), exclude_main=True, prefer=()):
    """IDF-weighted overlap between a test/example's identifiers and a row's backticked tokens.

    Requires at least one public API class/function hit (or a module-level function whose
    definition lies in a line range the row cites). ``prefer`` are class names taken from the
    parametrize ID; rows whose headline class is one of them get a bonus.
    """
    scores = {}
    fn_hits = collections.Counter()
    for n in idents:
        for rid in FN_ROWS.get(n, ()):
            fn_hits[rid] += 1
    for rid, ri in row_index.items():
        if exclude_main and ri["main_only"]:
            continue
        if ri["not_in_ref"]:
            continue  # rows describing API removed before the reference (e.g. INT-12)
        if fn_hits.get(rid):
            scores[rid] = 3 * fn_hits[rid] + (2 if ri["area"] in area_pref else 0)
        toks = ri["tokens"]
        common = toks & idents
        api_hit = common & api_names
        if not api_hit and rid not in scores:
            continue
        s = sum(_idf(t) * (2 if t in api_names else 1) for t in common) + scores.get(rid, 0)
        head = ri["headline"].split(".")[0] if ri["headline"] else None
        if head and head in api_hit:
            s += 2
        if head and head in prefer:
            s += 8
        if ri["area"] in area_pref:
            s += 1.5
        scores[rid] = round(s, 6)
    return scores


def load_link_overrides(path: Path):
    """Committed manual corrections of heuristic test -> capability links (review m-1)."""
    if not path.exists():
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def _override_for(nid, overrides):
    hits = [o for o in overrides if nid == o["match"] or ("[" not in o["match"] and nid.split("[")[0] == o["match"])
            or (o.get("match_regex") and re.fullmatch(o["match_regex"], nid))]
    exact = [o for o in hits if o["match"] == nid]          # an exact (parametrized) match wins
    return (exact or hits)[0] if hits else None


def build_tests(git, ref, ref_python, scratch, results_dir, rows, row_index, caps_by_id, api_names, examples_by_test,
                feas, overrides):
    ids, collect_meta = collect_tests(git, ref, ref_python, scratch)
    funcs, tmods = scan_test_sources(git, ref)
    default_xml = results_dir / "upstream-tests-20261226-162126.xml"
    nb_xml = results_dir / "upstream-tests-20261226-163340.xml"
    jd, jd_suite = parse_junit(default_xml)
    jn, jn_suite = parse_junit(nb_xml)
    recs = []
    collected_keys = set()
    funcs_with_cases = collections.Counter()
    used_overrides = set()
    # rows citing a test location
    row_test_locs = collections.defaultdict(list)
    for rid, ri in row_index.items():
        for l in ri["locations"] + ri["issue_locations"]:
            if l["path"].startswith("test/") and l["start"]:
                row_test_locs[l["path"]].append((l["start"], l["end"], rid))
    for nid in ids:
        path, _, rest = nid.partition("::")
        fname = rest.split("[")[0]
        param = rest[len(fname) + 1:-1] if "[" in rest else None
        key = nodeid_to_junit(nid)
        collected_keys.add(key)
        f = funcs.get((path, fname))
        funcs_with_cases[(path, fname)] += 1
        tier = "slow-or-notebooks" if f and set(f["markers"]) & {"slow", "notebooks"} else "default"
        if key in jd:
            run, res = "20261226-162126", jd[key]
        elif key in jn:
            run, res = "20261226-163340", jn[key]
        else:
            run, res = None, {"outcome": "not-run", "reason": "not present in either saved junit"}
        # capability links
        links, method = {}, None
        for a, b, rid in row_test_locs.get(path, []):
            if f and a <= f["end"] and b >= f["line"]:
                links[rid] = "matrix-cites-test-location"
        idents, prefer = set(), set()
        if f:
            ptoks = [t for t in re.split(r"[-_\[\], ]+", param or "") if t]
            prefer = {t for t in ptoks if t in api_names} | \
                     {re.sub(r"\d+$", "", t) for t in ptoks if re.sub(r"\d+$", "", t) in api_names}
            idents = case_idents(f, param) | f["name_words"] | prefer
            # Case isolation: when the parametrize ID names this case's class (ids=type or class tuples), drop
            # the other classes of the same decorator, so that e.g. test_fit[FROLS] does not link to SSR.
            case_cls = {x for x in {t for t in ptoks} | {re.sub(r"\d+$", "", t) for t in ptoks}
                        if x[:1].isupper() and x in f["deco_idents"]}
            if case_cls:
                others = {x for x in f["deco_idents"] if x[:1].isupper()} - case_cls - f["idents"]
                idents -= others
        if path == "test/test_notebooks.py":
            ex = examples_by_test.get(nid)
            if ex:
                for c in ex["capability_ids"]:
                    links.setdefault(c, "via-example")
        elif f:
            sc = score_rows(idents, row_index, api_names, MODULE_AREA.get(path, ()), prefer=prefer)
            if sc:
                top = max(sc.values())
                for rid in sorted(sc, key=lambda k: (-sc[k], k)):
                    if sc[rid] >= 0.6 * top and len([k for k, v in links.items() if v == "symbol-overlap"]) < 4:
                        links.setdefault(rid, "symbol-overlap")
        if path in MODULE_DEFAULT and (not links or all(k in INCIDENTAL and path not in INCIDENTAL[k]
                                                        for k in links)):
            links[MODULE_DEFAULT[path]] = "module-default"
        order = {"manual-override": -1, "matrix-cites-test-location": 0, "symbol-overlap": 1, "via-example": 1,
                 "module-default": 2}
        ov = _override_for(nid, overrides)
        if ov:
            used_overrides.add(ov["match"])
            for k in ov.get("remove", []):
                links.pop(k, None)
            for k in ([ov["primary"]] if ov["primary"] else []) + ov.get("add", []):
                links[k] = "manual-override"
            if links and all(v == "module-default" for k, v in links.items() if k != ov["primary"]):
                links = {k: v for k, v in links.items() if v != "module-default" or k == ov["primary"]}
        if links and path != "test/test_notebooks.py":
            sc = score_rows(idents, row_index, api_names, MODULE_AREA.get(path, ()), prefer=prefer) if f else {}
            primary = ov["primary"] if ov and ov["primary"] else sorted(
                links, key=lambda k: (k in INCIDENTAL and path not in INCIDENTAL[k], order[links[k]],
                                      -sc.get(k, 0), k))[0]
        else:
            primary = None  # notebook tests: capabilities come from the example (see examples.jsonl)
        fm = feas.get(path, {})
        visible = set(fm.get("visible_fixtures", []))
        # fixtures: function arguments, lazy fixtures named in this case's parametrize ID, and fixture names
        # among the case identifiers
        requested = (set(f["args"]) | set((param or "").split("-")) | case_idents(f, param)) & visible if f else set()
        blocked_fx = {k: fm["blocked_fixtures"][k] for k in sorted(requested) if k in fm.get("blocked_fixtures", {})}
        strategy, rationale, excl = replay_strategy(nid, path, f, tmods.get(path, {}), links, primary,
                                                    caps_by_id, res, examples_by_test.get(nid),
                                                    fm.get("blocking", []), blocked_fx)
        gates = sorted(set(tmods.get(path, {}).get("optional_imports", [])) |
                       (set(tmods.get("test/conftest.py", {}).get("optional_imports", []))))
        recs.append({
            "id": f"TEST:{nid}", "nodeid": nid, "file": path, "function": fname, "param_id": param,
            "source_location": loc(ref, path, f["line"], f["end"]) if f else None,
            "markers": f["markers"] if f else [], "tier": tier,
            "optional_dependency_gates": gates,
            "private_imports_in_module": tmods.get(path, {}).get("private_imports", []),
            "module_blocking_imports": fm.get("blocking", []),
            "fixtures_requested": sorted(requested), "blocked_fixtures": blocked_fx,
            "junit_run": run, "outcome": res["outcome"], "outcome_reason": res.get("reason"),
            "capability_ids": sorted(links), "link_method": {k: links[k] for k in sorted(links)} or None,
            "link_override_reason": ov["reason"] if ov else None,
            "primary_capability": primary, "replay_strategy": strategy, "replay_rationale": rationale,
            "exclusion_capability": excl})
    junit_only = sorted(f"{c}::{n}" for (c, n) in (set(jd) | set(jn)) - collected_keys)
    src_no_cases = sorted(f"{p}::{n}" for (p, n) in funcs if funcs_with_cases[(p, n)] == 0)
    recon = {
        "collected": len(ids), "collect": collect_meta,
        "junit_default": {"file": str(default_xml.relative_to(ROOT)), **{k: jd_suite.get(k) for k in
                                                                       ("tests", "failures", "errors", "skipped")}},
        "junit_notebooks": {"file": str(nb_xml.relative_to(ROOT)), **{k: jn_suite.get(k) for k in
                                                                     ("tests", "failures", "errors", "skipped")}},
        "junit_overlap": sorted(f"{c}::{n}" for c, n in set(jd) & set(jn)),
        "junit_only_not_collected": junit_only,
        "collected_not_in_junit": sorted(r["nodeid"] for r in recs if r["outcome"] == "not-run"),
        "source_test_functions": len(funcs), "source_functions_without_collected_case": src_no_cases,
        "source_functions_by_file": dict(sorted(collections.Counter(p for p, _ in funcs).items())),
        "module_level_skips": sorted(p for p, m in tmods.items() if m["module_skip"]),
        "optional_imports_by_module": {p: m["optional_imports"] for p, m in sorted(tmods.items())},
        "unused_link_overrides": sorted({o["match"] for o in overrides} - used_overrides),
    }
    return sorted(recs, key=lambda r: r["id"]), recon


ADAPT_PATTERNS = [
    (r"\bAxesArray\b|\.ax_\w+|\baxes=|comprehend_axes|\.axes\b", "asserts on upstream AxesArray axis metadata"),
    (r"\b_\w+\(", "calls private upstream helpers"),
    (r"\.\b_(?!_)\w+", "reads private attributes"),
]


def replay_strategy(nid, path, f, tmod, links, primary, caps, res, example, module_blocking, blocked_fx):
    disp = {k: caps[k]["disposition"] for k in links if k in caps}
    if res["outcome"] == "skipped" and not (f and "skipif" in f["markers"]):
        return REPLAY_SKIP, ("unconditional upstream skip (" + (res.get("reason") or "").strip()[:120] +
                             "); the replay keeps the skip and never counts it as a pass"), None
    if path == "test/test_notebooks.py":
        if example and example.get("all_native_or_compat") and res["outcome"] == "passed":
            return REPLAY[0], "example script uses only native/compatibility capabilities", None
        why = "upstream failure (stale notebook)" if res["outcome"] == "failed" else \
            "end-to-end example spanning non-native capabilities"
        return REPLAY_REF, f"example smoke test; {why}; legacy-example replay is an M3 adapted workflow", None
    if primary is None:
        return REPLAY_REF, "no capability link", None
    pd = disp.get(primary)
    if pd in ("intentionally omitted", "deferred"):
        return REPLAY_EXCL, f"primary capability {primary} is {pd}", primary
    if pd == "benchmark-only":
        return REPLAY_REF, f"primary capability {primary} is benchmark-only (runs through the SINDy-Bench adapter)", None
    omitted = [k for k, v in disp.items() if v in ("intentionally omitted",) and links[k] != "module-default"]
    src = f["source"] if f else ""
    reasons = []
    local = set(tmod.get("local_defs", []))
    for pat, why in ADAPT_PATTERNS:
        hits = re.findall(pat, src)
        if why == "calls private upstream helpers":  # test-module helpers such as _align_... are not upstream API
            hits = [h for h in re.findall(r"\b(_\w+)\(", src) if h not in local and not h.startswith("__")]
        if hits:
            reasons.append(why)
    if tmod.get("private_imports") and any(pi.rsplit(".", 1)[-1] in src for pi in tmod["private_imports"]):
        reasons.append("imports private upstream helpers")
    if omitted and not reasons:
        reasons.append("also exercises omitted capability " + ",".join(sorted(omitted)))
    shim = []
    if module_blocking:
        shim.append("module imports at module level: " + "; ".join(module_blocking))
    if blocked_fx:
        shim.append("requests fixtures needing a shim: " + "; ".join(f"{k} ({', '.join(v)})"
                                                                     for k, v in blocked_fx.items()))
    if reasons:
        return REPLAY_ADAPT, "; ".join(sorted(set(reasons))) + f" (primary {primary}: {pd})" + \
            ("; also needs a module shim" if shim else ""), None
    if shim:
        return REPLAY_SHIM, " | ".join(shim) + f" (primary {primary}: {pd}; assertions unchanged)", None
    return REPLAY[0], (f"primary capability {primary} is {pd}; the test, its module imports and the fixtures it "
                       "requests use only native/compatibility public API"), None


# ----- examples
def notebook_code(text):
    try:
        nb = json.loads(text)
    except Exception:
        return "", 0, None
    cells = nb.get("cells", [])
    code = "\n".join("".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code")
    title = None
    for c in cells:
        if c.get("cell_type") == "markdown":
            for l in "".join(c.get("source", [])).splitlines():
                if l.startswith("#"):
                    title = l.lstrip("#").strip()
                    break
        if title:
            break
    return code, sum(1 for c in cells if c.get("cell_type") == "code"), title


def build_examples(git, ref, rows, row_index, caps_by_id, api_names, junit_nb):
    files = [e["path"] for e in git.ls_tree(ref)]
    # every script and notebook outside the package and the test suite (review m-6)
    exfiles = sorted(p for p in files if p.endswith((".py", ".ipynb")) and not p.startswith(("pysindy/", "test/")))
    code_to_rows = collections.defaultdict(set)
    for row in rows:
        ev = row["cells"][3]
        for code in re.findall(r"\b(E(?:t)?\d+)\b", ev):
            code_to_rows[code].add(row["id"])
        for key in re.findall(r"ext:([\w-]+)", ev):
            code_to_rows["ext:" + key].add(row["id"])
        for p in re.findall(r"examples/[\w./-]+", row["cells"][2] + " " + row["cells"][3]):
            code_to_rows["path:" + p.rstrip(".,;)")].add(row["id"])
    path_codes = collections.defaultdict(set)
    for code, paths in EXAMPLE_CODES.items():
        for p in paths:
            path_codes[p].add(code)
    nb_tests = {}
    for (cls, name), res in junit_nb.items():
        m = re.match(r"test_notebook_script\[(.+)\]", name)
        if m:
            nb_tests[f"examples/{m.group(1)}/example.py"] = (f"test/test_notebooks.py::{name}", res)
        m = re.match(r"test_notebook\[(.+)\]", name)
        if m:
            nb_tests[f"examples/{m.group(1)}"] = (f"test/test_notebooks.py::{name}", res)
    recs, by_test = [], {}
    for p in exfiles:
        text = git.show(ref, p)
        if p.endswith(".ipynb"):
            code, ncells, title = notebook_code(text)
            kind = "notebook"
        else:
            code, ncells, title = text, None, None
            m = re.search(r'^#\s*%%\s*\[markdown\]\s*\n#\s*#\s*(.+)$', text, re.M)
            title = m.group(1).strip() if m else None
            kind = {"mock_data.py": "mock-data", "example_data.py": "data-generator", "utils.py": "helper-module",
                    "publish_notebook.py": "publishing-tool", "generate_data.py": "data-generator",
                    "neksuite.py": "data-reader", "conf.py": "build-config"}.get(p.rsplit("/", 1)[-1], "script")
            if p.startswith("asv_bench/"):
                kind = "package-marker" if p.endswith("__init__.py") else "asv-benchmark"
        idents = set(re.findall(r"\b[A-Za-z_]\w*\b", code))
        links = {}
        for c in sorted(path_codes.get(p, ())):
            for rid in code_to_rows.get(c, ()):
                links[rid] = "matrix-evidence-code"
        for key, rids in code_to_rows.items():
            if key.startswith("path:") and (p.startswith(key[5:]) or key[5:].startswith(p)):
                for rid in rids:
                    links.setdefault(rid, "matrix-cites-example-path")
        if kind in ("script", "notebook", "asv-benchmark"):
            for rid, ri in row_index.items():
                if ri["main_only"] or ri["not_in_ref"] or rid in links or not ri["headline"]:
                    continue
                h = ri["headline"].split(".")
                if h[0] in api_names and h[0] in idents and (len(h) == 1 or h[-1] in idents):
                    links[rid] = "headline-symbol-used"
        test_nid, res = nb_tests.get(p, (None, None))
        if res:
            outcome, reason = res["outcome"], res["reason"]
            classification = "ran-upstream-notebook-tier"
        else:
            outcome, reason = "not-run", None
            if kind == "notebook" and p.startswith("examples/") and p.count("/") == 2:
                classification = "not-run: per-directory notebook twin of example.py (upstream runs the script)"
            elif kind == "build-config":
                classification = "not-run: Sphinx documentation build configuration, not a workflow"
            elif kind == "notebook" and p.startswith("docs/"):
                classification = "not-run: docs notebook (not collected by upstream tests)"
            elif p.startswith("docs/"):
                classification = "not-run: docs data generator for docs/Youtube/PySINDy.ipynb"
            elif kind in ("mock-data", "data-generator", "helper-module"):
                classification = f"not-run: {kind} imported by an example script (exercised when it runs)"
            elif kind == "publishing-tool":
                classification = "not-run: repository tooling, not a workflow"
            elif kind == "data-reader":
                users = [q for q in files if q.endswith((".py", ".ipynb")) and q != p and
                         "neksuite" in git.show(ref, q)]
                classification = ("not-run: Nek5000 file reader shipped with examples/data/vonKarman_pod; "
                                  + ("imported by " + ", ".join(users) if users else "imported by no example, test or "
                                     "package module at the reference tag") + "; not a SINDy workflow")
            elif kind == "asv-benchmark":
                classification = ("not-run here: ASV performance benchmark (upstream CI 'ASV guard', #664); timing "
                                  "evidence only, not a correctness workflow; candidate timing comparisons belong to "
                                  "SINDy-Bench")
            elif kind == "package-marker":
                classification = "not-run: empty package marker of asv_bench/benchmarks"
            else:
                classification = "not-run: not collected by upstream tests"
        if p == "examples/5_differentiation/example.py" and res and res["outcome"] == "skipped":
            classification = "skipped-upstream: 'Notebook runs too slowly. Test manually' (test_notebooks.py:72)"
        disps = {caps_by_id[c]["disposition"] for c in links if c in caps_by_id}
        rec = {"id": f"EX:{p}", "path": p, "location": loc(ref, p), "kind": kind, "title": title,
               "code_cells": ncells, "upstream_test": test_nid, "outcome": outcome, "outcome_reason": reason,
               "classification": classification, "capability_ids": sorted(links),
               "link_method": {k: links[k] for k in sorted(links)} or None,
               "api_symbols_used": sorted(idents & api_names),
               "all_native_or_compat": bool(disps) and disps <= {"native", "compatibility adapter"}}
        recs.append(rec)
        if test_nid:
            by_test[test_nid] = rec
    # external examples (examples/external.yml)
    ext = git.show(ref, "examples/external.yml")
    for block in re.split(r"\n(?=- name:)", ext):
        m = re.search(r'name:\s*"([^"]+)"', block)
        if not m:
            continue
        key = m.group(1)
        fields = dict(re.findall(r'(\w+):\s*"([^"]*)"', block))
        rids = sorted(code_to_rows.get("ext:" + key, ()))
        recs.append({"id": f"EX:external:{key}", "path": "examples/external.yml",
                     "location": loc(ref, "examples/external.yml"), "kind": "external",
                     "title": f"{fields.get('user')}/{fields.get('repo')}@{fields.get('ref')}/{fields.get('dir')}",
                     "code_cells": None, "upstream_test": "test/test_notebooks.py::test_external[external_notebook0]",
                     "outcome": "not-run", "outcome_reason": None,
                     "classification": "not-run: external repository, fetched only at docs-build time; not fetched "
                                       "(no network used); test_external has an empty parameter set by default",
                     "capability_ids": rids, "link_method": {k: "matrix-evidence-code (by title, HYP)" for k in rids} or None,
                     "api_symbols_used": [], "all_native_or_compat": False})
    ext_test = next((r for r in recs if r["kind"] == "external"), None)
    if ext_test:
        by_test["test/test_notebooks.py::test_external[external_notebook0]"] = {
            "capability_ids": [], "all_native_or_compat": False}
    return sorted(recs, key=lambda r: r["id"]), by_test


# ----- regressions
def parse_audit_fixes(path: Path):
    text = path.read_text()
    sec = text.split("### 5.2", 1)[1].split("### 5.3", 1)[0]
    out = {}
    for line in sec.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        for sha in re.findall(r"`([0-9a-f]{7,12})`", cells[0]):
            out[sha] = {"area": cells[2] if len(cells) > 2 else None,
                        "what_was_wrong": strip_md(cells[3])[:400] if len(cells) > 3 else None,
                        "post_release": False}
    post = sec.split("*Post-2.1.0", 1)
    if len(post) == 2:
        for sha in re.findall(r"\| `([0-9a-f]{7,12})`", post[1]):
            if sha in out:
                out[sha]["post_release"] = True
    return out


def build_regressions(git, ref, row_index, rows, audit_md, note_links=None, gh_status=None):
    note_links = note_links or {}
    raw = git.run("log", "--all", "--no-merges", "--date-order", "--format=%x1e%H%x1f%aI%x1f%s%x1f%b%x1f",
                  "--name-only")
    commits = []
    for chunk in raw.split("\x1e")[1:]:
        parts = chunk.split("\x1f")
        sha, date, subj, body = parts[0], parts[1], parts[2], parts[3]
        files = sorted(l.strip() for l in parts[4].splitlines() if l.strip())
        commits.append((sha, date, subj, body, files))
    audit = parse_audit_fixes(audit_md)
    audit_full = {}
    for s in audit:
        full = git.run("rev-parse", "--verify", "--quiet", f"{s}^{{commit}}", check=False).strip()
        audit_full[s] = full or None
    in_ref = set(git.run("rev-list", ref).split())
    in_main = set(git.run("rev-list", "HEAD").split())
    th_rows = collections.defaultdict(set)
    for row in rows:
        for s in re.findall(r"TH:([0-9a-f]{7,12})", " ".join(row["cells"])):
            th_rows[s].add(row["id"])
    file_rows = collections.defaultdict(set)
    for rid, ri in row_index.items():
        for l in ri["locations"]:
            if l["ref"] != "main" and not l["ref"].startswith("main@"):
                file_rows[l["path"]].add(rid)
    audit_by_full = {v: k for k, v in audit_full.items() if v}
    recs = []
    for sha, date, subj, body, files in commits:
        text = subj + "\n" + body
        terms = sorted({m.group(1).lower() for m in FIX_RE.finditer(text)})
        short = audit_by_full.get(sha)
        if not terms and not short and sha not in note_links:
            continue
        src = [f for f in files if f.startswith("pysindy/") and f.endswith(".py")]
        numerics = [f for f in src if not re.search(r"(__init__|version|_typing)\.py$", f)]
        caps, how = {}, {}
        for s, rids in th_rows.items():
            if sha.startswith(s):
                for r in rids:
                    caps[r] = "matrix-TH-citation"
        for f in numerics:
            rids = file_rows.get(f, set())
            if 0 < len(rids) <= 8:
                for r in rids:
                    caps.setdefault(r, "file-cited-in-row-location")
        broad = sorted(f for f in numerics if len(file_rows.get(f, ())) > 8)
        a = audit.get(short) if short else None
        recs.append({
            "id": f"REG:{sha[:12]}", "sha": sha, "date": date, "subject": subj[:200], "matched_terms": terms,
            "files": files, "touches_source": bool(src), "touches_numerics": bool(numerics),
            "touches_tests": any(f.startswith("test/") for f in files),
            "silent_numerical_candidate": bool(numerics) and bool(SILENT_RE.search(text)),
            "era": "sparsereg-ancestry" if date < "2019-05-13" else "pysindy",
            "reachable_from_ref": sha in in_ref, "reachable_from_main": sha in in_main,
            "in_audit": bool(short), "audit_short_sha": short,
            "audit_area": a["area"] if a else None, "audit_what_was_wrong": a["what_was_wrong"] if a else None,
            "audit_post_release": a["post_release"] if a else None,
            "capability_ids": sorted(caps), "link_method": {k: caps[k] for k in sorted(caps)} or None,
            "broad_files_not_linked": broad, "release_note_refs": note_links.get(sha, [])})
    unresolved = sorted(s for s, f in audit_full.items() if f is None)
    meta = {"scope": "git log --all --no-merges (all local refs: main, 33 other remote-tracking branches, tags) "
                     f"= {len(commits)} non-merge commits; subject+body matched by {FIX_RE.pattern!r}; plus every "
                     "commit cited in docs/reference/audit/tests_examples_history.md section 5.2, plus every "
                     "commit that an annotated-tag release note's fix line links to (release_notes/)",
            "commits_scanned": len(commits), "matched": len(recs), "audit_shas": len(audit),
            "audit_shas_unresolved": unresolved,
            "release_note_commits_added": sorted(s for s in note_links if s not in {c[0] for c in commits if
                                                 FIX_RE.search(c[2] + "\n" + c[3]) or c[0] in audit_by_full}),
            "github": gh_status,
            "unavailable_sources": [
                "GitHub issue and pull-request comment threads, review comments and timelines (only issue/PR "
                "metadata and opening bodies were fetched; see github/manifest.json)",
                "GitHub Releases pages beyond the annotated tag messages (the tag messages are saved in "
                "release_notes/; no in-tree CHANGELOG exists at the reference tag)",
                "external example repositories in examples/external.yml (not fetched)"]}
    return sorted(recs, key=lambda r: r["id"]), meta


# ----- release notes (annotated tags, review m-10)
def build_release_notes(git, out_dir: Path):
    """Write every annotated tag message to release_notes/<tag>.txt; return per-tag metadata + fix lines."""
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = []
    for line in git.run("for-each-ref", "refs/tags", "--sort=creatordate",
                        "--format=%(refname:short)%09%(objecttype)%09%(objectname)%09%(creatordate:iso-strict)").splitlines():
        name, typ, obj, date = line.split("\t")
        refs.append((name, typ, obj, date))
    releases = [r for r in refs if "rc" not in r[0]]
    notes = []
    for name, typ, obj, date in refs:
        if typ != "tag":
            continue
        raw = git.run("cat-file", "-p", obj)
        head, _, msg = raw.partition("\n\n")
        hdr = dict(l.split(" ", 1) for l in head.splitlines() if " " in l)
        msg = msg.split("-----BEGIN PGP SIGNATURE-----")[0].rstrip() + "\n"
        commit = git.run("rev-parse", f"{name}^{{commit}}").strip()
        prev = [r for r in releases if r[3] < date and r[0] != name]
        prev_tag = prev[-1][0] if prev else None
        fname = f"{name}.txt"
        (out_dir / fname).write_text(
            f"# Annotated tag message of {name} (git cat-file -p {obj}; tagger identity and PGP signature omitted)\n"
            f"# tag object {obj}\n# commit {commit}\n# tag date {date}\n# previous release tag {prev_tag}\n\n" + msg)
        section, fixes = None, []
        lines = msg.splitlines()
        for i, l in enumerate(lines):
            s = l.strip()
            if not s or set(s) <= set("-="):
                continue
            if i + 1 < len(lines) and lines[i + 1].strip() and set(lines[i + 1].strip()) <= set("-="):
                section = s
                continue
            if (section or "").lower().startswith("bug") or re.match(r"(fix|bug)\b", s, re.I) or \
                    re.search(r"\bbug fix\b", s, re.I):
                fixes.append(s)
        notes.append({"tag": name, "tag_object": obj, "commit": commit, "date": date, "previous_release": prev_tag,
                      "file": f"release_notes/{fname}", "lines": len(msg.splitlines()), "fix_lines": fixes})
    return notes


def pr_commit_map(git):
    """PR number -> non-merge commits it merged (from 'Merge pull request #N' merge commits on all refs)."""
    out = collections.defaultdict(set)
    for line in git.run("log", "--all", "--merges", "--format=%H%x1f%P%x1f%s").splitlines():
        sha, parents, subj = line.split("\x1f")
        m = re.match(r"Merge pull request #(\d+)", subj)
        ps = parents.split()
        if m and len(ps) == 2:
            for c in git.run("rev-list", "--no-merges", f"{ps[0]}..{ps[1]}").split():
                out[int(m.group(1))].add(c)
    return out


# Fix lines that neither a #number nor subject similarity resolves; curated by reading `git log prev..tag`.
RELEASE_NOTE_MANUAL = {
    ("1.7.1", "Bug fix - compatability with scikit-learn version ~= 1.0"):
        (["04a8374"], "manual: the only sklearn-compatibility commit in v1.7..1.7.1 "
                      "('Fix _preprocess_data import from sklearn')"),
}


def link_release_notes(git, notes, pr_commits):
    """(sha -> [{tag, line, method}]) for the fix lines of the tag messages."""
    import difflib
    links = collections.defaultdict(list)
    for n in notes:
        rng = f"{n['previous_release']}..{n['commit']}" if n["previous_release"] else n["commit"]
        cand = []
        for l in git.run("log", "--no-merges", "--format=%H%x1f%s%x1f%b%x1e", rng).split("\x1e"):
            if "\x1f" in l:
                sha, subj, body = l.strip("\n").split("\x1f", 2)
                cand.append((sha, subj, body))
        in_range = {c[0] for c in cand}
        n["fix_links"] = []
        for line in n["fix_lines"]:
            hits, method = set(), None
            for num in map(int, re.findall(r"#(\d+)", line)):
                hits |= {c[0] for c in cand if re.search(rf"#{num}\b", c[1] + "\n" + c[2])}
                hits |= pr_commits.get(num, set()) & in_range
                method = f"PR/issue number #{num}"
            if not hits:
                core = re.sub(r"^(fix|bug fix)\s*[:\-]?\s*", "", line, flags=re.I).lower()
                scored = sorted(((difflib.SequenceMatcher(None, core, c[1].lower()).ratio(), c[0]) for c in cand),
                                reverse=True)
                if scored and scored[0][0] >= 0.6:
                    hits, method = {scored[0][1]}, f"subject similarity {scored[0][0]:.2f}"
                elif (n["tag"], line) in RELEASE_NOTE_MANUAL:
                    shorts, method = RELEASE_NOTE_MANUAL[(n["tag"], line)]
                    hits = {git.run("rev-parse", f"{x}^{{commit}}").strip() for x in shorts} & in_range
            for h in sorted(hits):
                links[h].append({"tag": n["tag"], "line": line, "method": method})
            n["fix_links"].append({"line": line, "commits": sorted(hits), "method": method if hits else "unmatched"})
    return links


# ----- GitHub issues and pull requests (read-only snapshot, review M-5)
GH_BUG_RE = re.compile(r"\b(bug\w*|fix\w*|wrong|incorrect\w*|broken|error\w*|fail\w*|crash\w*|exception|nan|"
                       r"regression\w*|inconsisten\w*|mismatch\w*|unexpected\w*)\b", re.I)
GH_BOUNDARY_RE = re.compile(r"\b(edge|boundar\w*|endpoint\w*|empty|single|1d|one[- ]dimension\w*|shape\w*|"
                            r"dimension\w*|axis|axes|zero|degenerate|singular|ill[- ]conditioned|overflow\w*|"
                            r"int64|float32|dtype|irregular|non[- ]uniform)\b", re.I)


def load_github(gh_dir: Path):
    man = gh_dir / "manifest.json"
    if not man.exists():
        return None, {"status": "no snapshot (research/upstream/github/ absent)"}
    manifest = json.loads(man.read_text())
    items = {}
    for r in manifest["requests"]:
        if r.get("file"):
            for it in json.loads((gh_dir / r["file"]).read_text()):
                items[it["number"]] = it
    return items, manifest


def gh_summary(it):
    pr = it.get("pull_request")
    text = (it.get("title") or "") + "\n" + (it.get("body") or "")[:4000]
    labels = sorted(l["name"] for l in it.get("labels", []))
    return {"number": it["number"], "kind": "pull_request" if pr else "issue", "title": it.get("title"),
            "state": it.get("state"), "state_reason": it.get("state_reason"),
            "merged": bool(pr and pr.get("merged_at")), "created_at": it.get("created_at"),
            "closed_at": it.get("closed_at"), "labels": labels, "url": it.get("html_url"),
            "bug_label": "bug" in labels, "bug_title": bool(GH_BUG_RE.search(it.get("title") or "")),
            "silent_numerical_signal": bool(SILENT_RE.search(text)),
            "boundary_signal": bool(GH_BOUNDARY_RE.search(text)),
            "closes": sorted({int(n) for n in re.findall(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#(\d+)",
                                                         it.get("body") or "", re.I)})}


def build_github(items, regs, pr_commits, git):
    """Link the snapshot into regressions.jsonl and return github_issues.jsonl records."""
    if items is None:
        for r in regs:
            r["github_refs"] = []
        return []
    sha_prs = collections.defaultdict(set)
    for num, shas in pr_commits.items():
        for s in shas:
            sha_prs[s].add(num)
    msgs = {}
    for chunk in git.run("log", "--all", "--no-merges", "--format=%x1e%H%x1f%s%x1f%b").split("\x1e")[1:]:
        sha, subj, body = chunk.split("\x1f", 2)
        msgs[sha] = subj + "\n" + body
    linked = collections.defaultdict(set)
    for r in regs:
        refs = {}
        if r["era"] != "pysindy":
            # sparsereg-era '#N' numbers belong to a different repository, and early pysindy merges (e.g. #5)
            # swept the imported history into their merge range
            r["github_refs"] = []
            continue
        for num in map(int, re.findall(r"(?<![\w/])#(\d+)\b", msgs.get(r["sha"], r["subject"]))):
            refs[num] = "commit-message"
        for num in sorted(sha_prs.get(r["sha"], ())):
            n = len(pr_commits[num])
            refs.setdefault(num, "merged-by-pull-request" if n <= 20 else
                            f"merged-by-pull-request (bulk merge of {n} commits; weak link)")
        for num, how in list(refs.items()):
            it = items.get(num)
            if it:
                for c in gh_summary(it)["closes"]:
                    refs.setdefault(c, f"closed-by #{num}")
        out = []
        for num in sorted(refs):
            it = items.get(num)
            s = gh_summary(it) if it else None
            out.append({"number": num, "via": refs[num], "in_snapshot": bool(it),
                        **({k: s[k] for k in ("kind", "title", "state", "merged", "labels", "bug_label",
                                              "silent_numerical_signal", "boundary_signal")} if s else {})})
            linked[num].add(r["id"])
        r["github_refs"] = out
    recs = []
    for num, it in sorted(items.items()):
        s = gh_summary(it)
        bug = s["bug_label"] or s["bug_title"]
        closed_ok = (s["kind"] == "issue" and s["state"] == "closed") or (s["kind"] == "pull_request" and s["merged"])
        referenced = num in linked
        if not ((bug and closed_ok) or referenced):
            continue
        prio = ("silent-numerical" if s["silent_numerical_signal"] and bug else
                "boundary" if s["boundary_signal"] and bug else "other")
        recs.append({"id": f"GH:{num:04d}", **s,
                     "selection": "+".join(x for x, ok in (("bug-label", s["bug_label"]), ("bug-title", s["bug_title"]),
                                                           ("referenced-by-regression-commit", referenced)) if ok),
                     "priority_class": prio, "linked_regression_ids": sorted(linked.get(num, ()))})
    return recs


# ----- release deltas
def build_deltas(git, refs, ref):
    surfaces = {}
    for r in refs:
        surfaces[r] = static_public_surface(Surface(scan_tree(git, r, r)))
    recs, summary = [], []
    pairs = [(r, ref) for r in refs if r != ref and r not in ("HEAD", "main")] + \
            [(ref, r) for r in refs if r in ("HEAD", "main")]
    for a, b in pairs:
        A, B = surfaces[a], surfaces[b]
        removed = sorted(set(A) - set(B))
        added = sorted(set(B) - set(A))
        changed = []
        for k in sorted(set(A) & set(B)):
            pa, pb = A[k]["params"], B[k]["params"]
            if pa != pb or A[k]["kind"] != B[k]["kind"]:
                na, nb = [p[0] for p in pa], [p[0] for p in pb]
                changed.append((k, {"params_removed": [x for x in na if x not in nb],
                                    "params_added": [x for x in nb if x not in na],
                                    "defaults_changed": sorted(p[0] for p in pb for q in pa
                                                               if p[0] == q[0] and p[2] != q[2]),
                                    "kind": [A[k]["kind"], B[k]["kind"]] if A[k]["kind"] != B[k]["kind"] else None,
                                    "before": pa, "after": pb}))
        tag = f"{a}..{b}"
        for k in removed:
            recs.append({"id": f"DELTA:{tag}:{k}", "from": a, "to": b, "symbol": k, "change": "removed",
                         "kind": A[k]["kind"], "before_def": A[k]["def"]})
        for k in added:
            recs.append({"id": f"DELTA:{tag}:{k}", "from": a, "to": b, "symbol": k, "change": "added",
                         "kind": B[k]["kind"], "after_def": B[k]["def"]})
        for k, d in changed:
            recs.append({"id": f"DELTA:{tag}:{k}", "from": a, "to": b, "symbol": k, "change": "signature-changed",
                         "kind": B[k]["kind"], **d})
        summary.append((a, b, len(A), len(B), removed, added, changed))
    return sorted(recs, key=lambda r: r["id"]), summary, {r: len(s) for r, s in surfaces.items()}


def write_deltas_md(path, summary, sizes, shas, ref):
    L = ["# Release deltas of the public PySINDy API", "",
         f"Generated by `{REGEN_CMD}`. Machine-readable records: `release_deltas.jsonl`.", "",
         "**Coverage scope: API level only.** Each surface is a static AST scan of `pysindy/**.py` at the tag "
         "(public modules, names re-exported by package `__init__` or listed in `__all__`, public module-level "
         "definitions, and public methods of public classes including methods inherited from pysindy base "
         "classes), with parameter names, kinds and default expressions. A class entry carries its "
         "constructor signature; class members are listed once, under the class's shortest public path; "
         "bare class-body annotations are excluded. Behavioural, numerical and test-suite "
         "differences between releases are **not** covered here, and the secondary releases were not installed "
         "or executed.", "",
         "| Ref | Commit | Public symbols (static) |", "|---|---|---:|"]
    for r, n in sizes.items():
        L.append(f"| {r} | `{shas[r]}` | {n} |")
    L.append("")
    for a, b, na, nb, removed, added, changed in summary:
        L += [f"## {a} → {b}", "",
              f"{na} → {nb} public symbols: **{len(removed)} removed**, **{len(added)} added**, "
              f"**{len(changed)} signature changes**.", ""]
        top = lambda xs: sorted({x.rsplit('.', 1)[0] if x.count('.') > 2 and x.split('.')[-1][0].islower() else x
                                 for x in xs})
        cls_removed = [x for x in removed if not any(x.startswith(y + ".") for y in removed)]
        cls_added = [x for x in added if not any(x.startswith(y + ".") for y in added)]
        L.append(f"- Removed (top-level entries, members of removed entries folded): " +
                 (", ".join(f"`{x}`" for x in cls_removed) or "none"))
        L.append(f"- Added (top-level entries, members folded): " + (", ".join(f"`{x}`" for x in cls_added) or "none"))
        L.append("- Signature changes:")
        for k, d in changed:
            bits = []
            if d["params_removed"]:
                bits.append("−" + ",".join(d["params_removed"]))
            if d["params_added"]:
                bits.append("+" + ",".join(d["params_added"]))
            if d["defaults_changed"]:
                bits.append("defaults:" + ",".join(d["defaults_changed"]))
            if d["kind"]:
                bits.append("kind " + "→".join(d["kind"]))
            L.append(f"  - `{k}` " + (" ".join(bits) or "(parameter kind/order change)"))
        if not changed:
            L.append("  - none")
        L.append("")
    Path(path).write_text("\n".join(L) + "\n")


# ----- lock
LOCK_PINS = ("pysindy", "numpy", "scipy", "scikit-learn", "cvxpy", "gurobipy", "derivative")
RUNTIME_NAME = {"scikit-learn": "sklearn"}


def env_lock_info(path: Path, runtime: dict):
    """Pins of the reference env lock file (review M-2): sha256, exact pins, and agreement with the runtime env."""
    data = path.read_bytes()
    pins = {}
    for l in data.decode().splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)\s*==\s*([^\s;#]+)", l)
        if m:
            pins[m.group(1).lower().replace("_", "-")] = m.group(2)
    sel = {k: pins.get(k) for k in LOCK_PINS}
    mismatch = {k: {"lock": v, "runtime": runtime.get(RUNTIME_NAME.get(k, k))} for k, v in sel.items()
                if v is None or str(runtime.get(RUNTIME_NAME.get(k, k))) != v}
    return {"lock_file": str(path.relative_to(ROOT)), "lock_sha256": hashlib.sha256(data).hexdigest(),
            "lock_pins": sel, "lock_pin_count": len(pins), "lock_vs_runtime_mismatches": mismatch}


def build_lock(git, upstream, ref, ref_python, env, secondaries, scratch, envlock):
    status = git.run("status", "--porcelain", check=False)
    reflog = Path(upstream, ".git", "logs", "HEAD")
    first = reflog.read_text().splitlines()[0] if reflog.exists() else ""
    m = re.search(r">\s+(\d+)\s+([+-]\d{4})\s+clone: from (\S+)", first)
    import datetime as _dt
    retrieval = None
    if m:
        tz = int(m.group(2)[:3]) * 3600 + (1 if m.group(2)[0] == "+" else -1) * int(m.group(2)[3:]) * 60
        retrieval = _dt.datetime.fromtimestamp(int(m.group(1)), _dt.timezone(_dt.timedelta(seconds=tz))).isoformat()
    lic = git.show(ref, "LICENSE").splitlines()[0].strip()
    head = git.run("rev-parse", "HEAD").strip()
    tree_paths = [e["path"] for e in git.ls_tree(ref)]
    return {
        "schema": SCHEMA, "regenerate": REGEN_CMD,
        "upstream": {"url": git.run("remote", "get-url", "origin").strip(), "clone_path": upstream,
                     "is_shallow": git.run("rev-parse", "--is-shallow-repository").strip(),
                     "partial_clone_config": git.run("config", "--get-regexp", r"remote\..*\.promisor|extensions\.partialclone",
                                                     check=False).strip() or None,
                     "submodules_in_ref": ".gitmodules" in tree_paths,
                     "lfs_pointers_in_ref": "filter=lfs" in git.show(ref, ".gitattributes"),
                     "commits_reachable_from_head": int(git.run("rev-list", "--count", "HEAD").strip()),
                     "commits_reachable_from_all_refs": int(git.run("rev-list", "--count", "--all").strip()),
                     "status_porcelain": status, "status_clean": status.strip() == "",
                     "retrieval_time": retrieval,
                     "retrieval_time_source": ".git/logs/HEAD first reflog entry ('clone: from ...'); no FETCH_HEAD "
                                              "exists in the clone"},
        "primary": {"tag": ref, "tag_object": git.run("rev-parse", ref).strip(),
                    "commit": git.run("rev-parse", f"{ref}^{{commit}}").strip(),
                    "tree": git.run("rev-parse", f"{ref}^{{tree}}").strip(),
                    "commit_date": git.run("log", "-1", "--format=%cI", ref).strip(),
                    "tracked_files": len(tree_paths), "license": lic,
                    "read_only_export": "/home/mars/sindy_upstream/pysindy-v2.1.0"},
        "drift": {"branch": "main", "head_commit": head,
                  "head_date": git.run("log", "-1", "--format=%cI", "HEAD").strip(),
                  "commits_since_primary": int(git.run("rev-list", "--count", f"{ref}..HEAD").strip())},
        "secondary": [{"tag": t, "commit": git.run("rev-parse", f"{t}^{{commit}}").strip(),
                       "tree": git.run("rev-parse", f"{t}^{{tree}}").strip(),
                       "commit_date": git.run("log", "-1", "--format=%cI", t).strip(), "why": why}
                      for t, why in secondaries],
        "reference_env": {"python_executable": ref_python, **env, **envlock,
                          "install_command": f"conda create -n sindy-ref python={env.get('python')} && pip install "
                                             f"-r {str(envlock['lock_file']).replace('.txt', '.install.txt')}  (installable name==version pins, review R-1; identity lock {envlock['lock_file']} sha256 {envlock['lock_sha256'][:16]}; "
                                             + ", ".join(f"{k}=={v}" for k, v in envlock["lock_pins"].items()) +
                                             "; see docs/reference/PINNED_REFERENCE.md and D-0006)",
                          "install_source": "PyPI wheel pysindy==" + str(envlock["lock_pins"].get("pysindy")),
                          "stated_deviations": [
                              "MASTER_PLAN 4.1 A.6 asks to install from the pinned checkout; the reference env "
                              "installs the PyPI wheel instead. The wheel is byte-identical to `git archive "
                              f"{ref}` except the generated pysindy/version.py (diff -rq; confirmed by the M1 "
                              "review, finding m-7)."],
                          "installed_vs_tag": "PyPI wheel byte-identical to the tag export except generated "
                                              "version.py (docs/reference/PINNED_REFERENCE.md)"},
        "checkout_instructions": [
            "git clone https://github.com/dynamicslab/pysindy.git pysindy",
            "git -C pysindy fetch --tags origin",
            f"git -C pysindy checkout --detach {git.run('rev-parse', f'{ref}^{{commit}}').strip()}  # {ref}",
            f"test \"$(git -C pysindy rev-parse HEAD^{{tree}})\" = {git.run('rev-parse', f'{ref}^{{tree}}').strip()}",
            "secondary trees: git -C pysindy worktree add --detach ../pysindy-<tag> <tag>  (or git archive <tag>)"],
    }


# ----- accounting
MEANING = {  # review m-11: what a 100% classification figure does and does not establish
    "files.jsonl": "tautological: classify_file() always returns a role (fallback `other`); substantive: the ID set "
                   "equals `git ls-tree -r` of the tag",
    "api.jsonl": "tautological: visibility is derived from the name; substantive: static scan cross-checked against "
                 "runtime imports (section below) and every public symbol maps to a capability row",
    "capabilities.jsonl": "substantive for the vocabulary (curated cells checked by matrix_checks), but the "
                          "denominator is the curated row list (capability_rows.jsonl), not an independent enumeration",
    "tests.jsonl": "tautological: replay_strategy() always returns a value; substantive: the ID set equals "
                   "`pytest --collect-only` and the saved junit files",
    "examples.jsonl": "tautological: a classification string is always written; substantive: the index equals every "
                      "`.py`/`.ipynb` outside pysindy/ and test/ at the tag",
    "regressions.jsonl": "tautological: touches_numerics is a boolean by construction; the record set is a regex "
                         "scan plus curated SHAs, not a complete bug census",
    "release_deltas.jsonl": "tautological: change is one of three values by construction",
    "github_issues.jsonl": "tautological: priority_class is always assigned; the record set is a filtered snapshot",
}


def accounting(out, files, api, caps, tests, examples, regs, deltas, matrix_rows, recon, reg_meta, row_index,
               prs=(), feas=None, gh=(), lock=None):
    L = ["# Upstream inventory accounting (MASTER_PLAN 4.1 C)", "",
         f"Regenerate: `{REGEN_CMD}`", "",
         "Accounting = classified unique in-scope IDs / enumerated unique IDs. A record is *classified* when its "
         "category-specific classification field holds an allowed value. This establishes completeness relative "
         "to the declared inventory, not proof that every upstream behaviour is known.", "",
         "| Inventory | Classification field | Numerator | Denominator | Accounting | Duplicates | Unclassified IDs | "
         "What 100% means |",
         "|---|---|---:|---:|---:|---:|---|---|"]
    def acc(name, recs, field, allowed):
        ids = [r["id"] for r in recs]
        dup = [i for i, c in collections.Counter(ids).items() if c > 1]
        bad = sorted(r["id"] for r in recs if not allowed(r.get(field)))
        uniq = len(set(ids))
        num = uniq - len(set(bad))
        pct = 100.0 * num / uniq if uniq else 0.0
        L.append(f"| {name} | `{field}` | {num} | {uniq} | {pct:.1f}% | {len(dup)} | "
                 f"{', '.join(bad[:20]) or 'none'} | {MEANING.get(name, '')} |")
        return pct, dup, bad
    res = {}
    res["files"] = acc("files.jsonl", files, "role", lambda v: v in FILE_ROLES)
    res["api"] = acc("api.jsonl", api, "visibility", lambda v: v in ("public", "private"))
    res["capabilities"] = acc("capabilities.jsonl", caps, "disposition", lambda v: v in PLAN_DISPOSITIONS)
    res["tests"] = acc("tests.jsonl", tests, "replay_strategy", lambda v: v in REPLAY)
    res["examples"] = acc("examples.jsonl", examples, "classification", lambda v: bool(v))
    res["regressions"] = acc("regressions.jsonl", regs, "touches_numerics", lambda v: isinstance(v, bool))
    res["deltas"] = acc("release_deltas.jsonl", deltas, "change",
                        lambda v: v in ("added", "removed", "signature-changed"))
    res["github"] = acc("github_issues.jsonl", list(gh), "priority_class",
                        lambda v: v in ("silent-numerical", "boundary", "other")) if gh else (100.0, [], [])
    rem = sorted(f["path"] for f in files if f["subrole"] == "unclassified-remainder")
    L += ["", "**Read the 100% figures with the last column.** Most classification fields are populated by "
          "construction, so their 100% only shows that no record was dropped or duplicated. The substantive "
          "evidence is the reconciliation of each ID set with an independent enumeration (below). Files that fell "
          f"through to the `other`/`unclassified-remainder` bucket: {len(rem)} ({', '.join(rem) or 'none'}).", "",
          "**Placeholder fields.** Every capability record has `owner: \"candidate\"` and "
          "`candidate_entry_point: null`; both are placeholders pending M3 (they are filled once the M2 contracts "
          "are frozen) and are marked in each record's `placeholders` field. `implementation_status` is `pending` "
          "for all rows by design.", ""]
    mids = sorted(r["id"] for r in matrix_rows)
    cids = sorted(c["id"] for c in caps)
    L += ["## Cross-inventory reconciliation", "",
          f"- Capability rows are curated in `research/upstream/capability_rows.jsonl` ({len(mids)} upstream + "
          f"{len(prs)} plan-requirement rows). `FEATURE_MATRIX.md` row tables and section 16 counts are rendered from it "
          "between GENERATED markers, and the section 16 consistency checks run in `matrix_checks()` (regeneration "
          "fails on any violation; tests in `tests/upstream/test_matrix.py`).",
          f"- Capability source rows (upstream): {len(mids)}; capabilities.jsonl records: {len(cids)}; "
          f"missing from jsonl: {sorted(set(mids) - set(cids)) or 'none'}; orphans in jsonl: "
          f"{sorted(set(cids) - set(mids)) or 'none'}. Plan-only PR-xx rows are outside the upstream denominator "
          "and are not in capabilities.jsonl.",
          f"- Collected test IDs: {recon['collected']} ({recon['collect']['summary']}); collection errors: "
          f"{len(recon['collect']['errors'])}; collect command: {recon['collect']['command']}.",
          f"- Saved junit, default tier `{recon['junit_default']['file']}`: tests={recon['junit_default']['tests']} "
          f"failures={recon['junit_default']['failures']} errors={recon['junit_default']['errors']} "
          f"skipped={recon['junit_default']['skipped']}; slow+notebooks tier `{recon['junit_notebooks']['file']}`: "
          f"tests={recon['junit_notebooks']['tests']} failures={recon['junit_notebooks']['failures']} "
          f"skipped={recon['junit_notebooks']['skipped']}.",
          f"- Collected but in neither junit: {recon['collected_not_in_junit'] or 'none'}. In junit but not "
          f"collected: {recon['junit_only_not_collected'] or 'none'}. In both junit files: "
          f"{recon['junit_overlap'] or 'none'}.",
          f"- Source test functions (AST, `def test*` at module level): {recon['source_test_functions']} "
          f"({', '.join(f'{k}: {v}' for k, v in recon['source_functions_by_file'].items())}). Functions with no "
          f"collected case: {recon['source_functions_without_collected_case'] or 'none'}.",
          f"- Module-level skips (`pytestmark`): {recon['module_level_skips'] or 'none'}. Unconditional "
          "function-level skips are `@pytest.mark.skip` decorators (see tests.jsonl `markers`, outcome reasons).",
          "- Optional-dependency gates: upstream tests import optional extras unconditionally (no "
          "`importorskip`), so a missing extra is a collection error, not a skip. Hard imports per module: " +
          "; ".join(f"`{k}`: {', '.join(v) or '-'}" for k, v in recon["optional_imports_by_module"].items()) + ".",
          ""]
    oc = collections.Counter((t["tier"], t["outcome"]) for t in tests)
    L += ["### Test outcomes and replay strategies", "",
          "| Tier | Outcome | Count |", "|---|---|---:|"] + \
         [f"| {a} | {b} | {c} |" for (a, b), c in sorted(oc.items())] + [""]
    rc = collections.Counter(t["replay_strategy"] for t in tests)
    L += ["| Replay strategy | Tests |", "|---|---:|"] + [f"| {k} | {rc.get(k, 0)} |" for k in REPLAY] + [""]
    L += ["Strategy rules (first match): an upstream skip without `skipif` is `skip-preserved`; a primary capability "
          "that is omitted or deferred is `intentional exclusion`; a benchmark-only primary is `reference-only`; a "
          "test body that uses private helpers, private attributes or AxesArray metadata is `adapted assertion`; a "
          "test whose module imports a blocking symbol at module level, or that requests a fixture needing one, is "
          "`adapted (module shim)` (assertions and inputs unchanged, but a documented shim must supply or stub the "
          "symbol; never upstream); everything else is `unchanged replay via import bridge`. Manual link "
          "corrections: `research/upstream/test_link_overrides.jsonl` "
          f"({sum(1 for t in tests if t['link_override_reason'])} tests).", ""]
    if feas:
        conf = feas.get("test/conftest.py", {})
        L += ["### Module-level replay feasibility (review M-1)", "",
              "An import *blocks* unchanged replay when it is a private upstream symbol, a pysindy symbol whose "
              "capability rows are all omitted, deferred or benchmark-only, or a heavy extra outside the candidate "
              "environment (" + ", ".join(sorted(HEAVY_EXTRAS)) + ").", "",
              "| Test module | Blocking module-level imports | Fixtures needing a shim |", "|---|---|---|"]
        for pth, m in sorted(feas.items()):
            own = {k: v for k, v in m["fixtures"].items()}
            bf = [k for k in m["blocked_fixtures"] if k in own]
            L.append(f"| `{pth}` | {'; '.join(m['blocking']) or 'none'} | {', '.join(bf) or 'none'} |")
        strict = sum(1 for t in tests if t["replay_strategy"] == REPLAY[0])
        sh = [t for t in tests if t["replay_strategy"] == REPLAY_SHIM]
        own = sum(1 for t in sh if t["module_blocking_imports"])
        fx = collections.Counter(v for t in sh if not t["module_blocking_imports"]
                                 for vs in t["blocked_fixtures"].values() for v in vs)
        L += ["", f"Of the {len(sh)} `adapted (module shim)` tests, {own} are blocked by their own module's imports "
              f"and {len(sh) - own} only by conftest fixtures (" + ", ".join(f"{k}: {v}" for k, v in sorted(fx.items()))
              + "). Each module's blocking imports are recorded per test in `module_blocking_imports`, and the "
              "fixtures in `blocked_fixtures`."]
        L += ["", "**Suite-level conftest shim.** `test/conftest.py` is imported for every test module. Its "
              "module-level imports block: " + ("; ".join(conf.get("blocking", [])) or "none") +
              (f"; and it calls {', '.join(conf.get('import_time_uses', []))} at import time" if
               conf.get("import_time_uses") else "") +
              ". A single documented suite shim (stub `jax.config`, resolve the example ODEs from the SINDy-Bench "
              "registry rather than upstream) is therefore needed before *any* upstream test can be collected "
              "against the candidate. Tests that request a fixture which uses one of these symbols are counted as "
              "`adapted (module shim)`. The remaining "
              f"{strict} `unchanged replay via import bridge` tests consume nothing from that shim; under the "
              "strictest reading (any collection shim at all disqualifies a test) the unchanged count is 0.", ""]
    lm = collections.Counter(next(iter(sorted(set((t["link_method"] or {}).values()))), "none") if t["link_method"]
                             else "none" for t in tests)
    L += ["Test → capability link methods (heuristic; per test the set of methods used): " +
          ", ".join(f"{k}={v}" for k, v in sorted(collections.Counter(
              "+".join(sorted(set((t['link_method'] or {}).values()))) or 'none' for t in tests).items())), ""]
    dc = collections.Counter(c["disposition"] for c in caps)
    L += ["### Capability dispositions (plan vocabulary)", "", "| Disposition | Rows |", "|---|---:|"] + \
         [f"| {k} | {dc.get(k, 0)} |" for k in PLAN_DISPOSITIONS] + \
         ["", f"Implementation status: {dict(collections.Counter(c['implementation_status'] for c in caps))}. "
              "Native coverage at M1 is 0 by design.", ""]
    nb = [e for e in examples if e["upstream_test"] and e["outcome"] in ("passed", "failed")]
    nbp = sorted(e["path"] for e in nb if e["outcome"] == "passed")
    nbf = sorted(e["path"] for e in nb if e["outcome"] == "failed")
    nbs = sorted(e["path"] for e in examples if e["outcome"] == "skipped")
    kinds = collections.Counter(e["kind"] for e in examples)
    L += ["### Example workflows actually executed", "",
          f"**Only {len(nbp)} of {len(nb)} executed upstream example workflows pass** at the reference tag "
          f"(notebook tier, run 20261226-163340): passed {', '.join(nbp) or 'none'}; failed {', '.join(nbf) or 'none'}"
          f"; skipped upstream and never executed {', '.join(nbs) or 'none'}. No PDE-FIND or weak-form workflow "
          "passes, so representative-case coverage of PDE and weak-form examples is weak (review m-6). "
          f"examples.jsonl indexes {len(examples)} records by kind: "
          + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())) + ".", ""]
    no_test = sorted(c["id"] for c in caps if not c["test_ids"])
    no_test_v = [c for c in no_test if "-M" not in c]
    L += ["## Capability rows with no linked upstream test", "",
          f"{len(no_test)} rows ({len(no_test) - len(no_test_v)} of them main-only, which v2.1.0 tests cannot "
          f"cover). Allowed, but listed: {', '.join(no_test) or 'none'}.", ""]
    no_ex = sorted(c["id"] for c in caps if not c["example_ids"])
    L += [f"Rows with no linked example: {len(no_ex)}: {', '.join(no_ex)}.", ""]
    t_nocap = sorted(t["id"] for t in tests if not t["capability_ids"])
    t_default = sorted(t["id"] for t in tests if t["link_method"] and set(t["link_method"].values()) == {"module-default"})
    L += ["## Tests with no capability link", "",
          f"{len(t_nocap)} tests: {', '.join(t_nocap) or 'none'}.", "",
          f"Tests linked only by the module-default fallback ({len(t_default)}), i.e. no symbol overlap with any "
          f"row: {', '.join(t_default) or 'none'}.", ""]
    pub = [a for a in api if a["visibility"] == "public" and a["kind"] != "export"]
    unm = sorted(a["id"] for a in pub if not a["capability_ids"])
    unm_own = [a for a in pub if not a["capability_ids"] and not a["kind"].startswith("inherited-")]
    unm_inh = [a for a in pub if not a["capability_ids"] and a["kind"].startswith("inherited-")]
    L += ["## AUDIT FINDING: public API symbols not mapped to any capability row", "",
          f"Public non-export API records: {len(pub)}; mapped to ≥1 FEATURE_MATRIX row: {len(pub) - len(unm)}; "
          f"**unmapped: {len(unm)}** ({len(unm_own)} defined in pysindy, {len(unm_inh)} inherited). Mapping is "
          "by cited line range, by name plus class, or by inheritance (see `capability_link_method`). "
          "Rows were not added; these are candidates for FEATURE_MATRIX corrections.", "",
          "### Unmapped symbols defined in pysindy", ""]
    for a in sorted(unm_own, key=lambda a: a["id"]):
        L.append(f"- `{a['id']}` ({a['kind']}, {a['public_level']}, {a.get('location')})")
    L += ["", "### Unmapped inherited symbols, grouped by member name", ""]
    grp = collections.defaultdict(list)
    for a in unm_inh:
        grp[(a["name"], a["inherited_from"].split(".")[0] if a["inherited_from"].startswith("ext:") else
             a["inherited_from"].rsplit(".", 1)[0])].append(a["owner_class"].rsplit(".", 1)[-1])
    for (n, src), owners in sorted(grp.items()):
        L.append(f"- `{n}` from `{src}`: {len(owners)} classes ({', '.join(sorted(owners))})")
    L.append("")
    benign = [a for a in api if (a.get("runtime") or "").startswith("annotation-only")]
    mism = [a for a in api if a.get("runtime") not in ("match", "present", "imported", "not-probed",
                                                      "not-probed (private member)", "runtime-only (third-party base)")
            and a not in benign]
    L += ["## Static vs runtime API cross-check (reference env)", "",
          f"{len(benign)} class-body annotations without a value are instance attributes and are absent from "
          f"the class at runtime by construction (`annotation-only`). {len(mism)} other records whose runtime "
          "check is not a plain match:", ""]
    for a in sorted(mism, key=lambda a: a["id"]):
        L.append(f"- `{a['id']}`: {a['runtime']}")
    ns = [(a["id"], a["runtime_namespace"]) for a in api if a.get("runtime_namespace") and
          (a["runtime_namespace"]["runtime_only"] or a["runtime_namespace"]["static_only"])]
    L += ["", "Package namespaces (public pysindy objects bound at runtime vs statically):", ""]
    for i, d in sorted(ns):
        L.append(f"- `{i}`: runtime-only {d['runtime_only']} (implicit submodule attributes set by import), "
                 f"static-only {d['static_only']}")
    rom = [(a["id"], a["runtime_only_members"]) for a in api if a.get("runtime_only_members")]
    if rom:
        L += ["", "Classes with pysindy-owned members present at runtime but absent statically:", ""]
        L += [f"- `{i}`: {m}" for i, m in sorted(rom)]
    unres = sorted({u for c in caps for u in c["unresolved_locations"]})
    L += ["", "## Matrix location references that did not resolve", "",
          f"{len(unres)}: {', '.join(unres) or 'none'}.", "",
          "## Historical evidence scope", "", f"- {reg_meta['scope']}.",
          f"- Commits scanned: {reg_meta['commits_scanned']}; records: {reg_meta['matched']}; audit SHAs: "
          f"{reg_meta['audit_shas']} (unresolved: {reg_meta['audit_shas_unresolved'] or 'none'}).",
          f"- Records touching numerics: {sum(r['touches_numerics'] for r in regs)}; silent-numerical candidates: "
          f"{sum(r['silent_numerical_candidate'] for r in regs)}; linked to a capability: "
          f"{sum(bool(r['capability_ids']) for r in regs)}.",
          f"- Release notes: {len(reg_meta.get('release_notes', []))} annotated tag messages saved in "
          "`research/upstream/release_notes/` ("
          + ", ".join(f"{n['tag']}: {len(n['fix_lines'])} fix lines" for n in reg_meta.get("release_notes", []))
          + "). Fix-line links: "
          + ("; ".join(f"{n['tag']} '{fl['line']}' -> {', '.join(c[:7] for c in fl['commits']) or 'unmatched'} "
                       f"({fl['method']})" for n in reg_meta.get("release_notes", []) for fl in n.get("fix_links", []))
             or "none")
          + f". Regression records carrying a release-note reference: {sum(bool(r['release_note_refs']) for r in regs)}.",
          ] + _gh_lines(reg_meta, regs, gh) + [
          "- Unavailable sources: " + "; ".join(reg_meta["unavailable_sources"]) + ".", ""]
    (out / "ACCOUNTING.md").write_text("\n".join(L) + "\n")
    return res, unm


def _gh_lines(reg_meta, regs, gh):
    g = reg_meta.get("github") or {}
    if "items" not in g:
        return [f"- GitHub issues/PRs: not available ({g.get('status', 'unknown')})."]
    with_ref = [r for r in regs if r["github_refs"]]
    with_bug = [r for r in regs if any(x.get("bug_label") for x in r["github_refs"])]
    pc = collections.Counter(x["priority_class"] for x in gh)
    unl = [x for x in gh if not x["linked_regression_ids"]]
    sil = [r for r in regs if r["silent_numerical_candidate"] and r["github_refs"]]
    return [
        f"- GitHub (read-only, unauthenticated REST snapshot, User-Agent `sindy-audit`, retrieved {g['retrieved']}; "
        f"HTTP {', '.join(g['http_status'])}; {g['stopped']}): {g['items']} issues and pull requests saved under "
        f"`research/upstream/github/` with the exact queries in `manifest.json`. Issue numbers absent from the "
        f"snapshot (deleted, transferred or converted to discussions): {len(g.get('numbers_missing_from_snapshot', []))}"
        f"; referenced by a regression commit but absent: {g.get('referenced_but_missing') or 'none'}.",
        f"- Regression records linked to a GitHub issue or PR: {len(with_ref)} of {len(regs)}, of which "
        f"{sum(1 for r in with_ref if any('weak link' not in x['via'] for x in r['github_refs']))} by a non-bulk link "
        "(via `#N` in the "
        f"commit message, the merging pull request, or that PR's 'fixes #N'); linked to a `bug`-labelled item: "
        f"{len(with_bug)}; silent-numerical candidates with a GitHub link: {len(sil)} of "
        f"{sum(r['silent_numerical_candidate'] for r in regs)} ("
        f"{sum(1 for r in sil if any('weak link' not in x['via'] for x in r['github_refs']))} non-bulk). Commits of the sparsereg ancestry are not linked "
        "(their `#N` refer to another repository).",
        f"- github_issues.jsonl: {len(gh)} closed bug-indicating issues, merged bug-indicating PRs (label `bug` or a "
        "bug word in the title) and items referenced by regression commits; priority classes: "
        + ", ".join(f"{k} {pc.get(k, 0)}" for k in ("silent-numerical", "boundary", "other")) + ".",
        f"- Links through bulk merges (> 20 commits) are labelled weak: "
        f"{sum(1 for r in regs if r['github_refs'] and all('weak link' in x['via'] for x in r['github_refs']))} "
        "regression records have only weak GitHub links.",
        f"- **AUDIT FINDING: bug reports with no traceable fix commit.** {len(unl)} selected GitHub items "
        f"({sum(1 for g in unl if g['kind'] == 'issue')} issues) link to no regression record, so no fix commit "
        "names them; " + str(sum(1 for g in unl if g["priority_class"] == "silent-numerical")) + " carry a "
        "silent-numerical signal and " + str(sum(1 for g in unl if g["priority_class"] == "boundary")) +
        " a boundary signal (heuristic keyword classes). `bug`-labelled ones: "
        + (", ".join(f"#{g['number']}" for g in unl if g["bug_label"]) or "none")
        + ". They are the backlog for regression-fixture review before the matching capabilities are verified."]


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--ref", default="v2.1.0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-python", default=os.path.expanduser("~/anaconda3/envs/sindy-ref/bin/python"))
    ap.add_argument("--matrix", default=str(ROOT / "FEATURE_MATRIX.md"),
                    help="rendered in place: row tables and section 16 counts between GENERATED markers")
    ap.add_argument("--rows", default=str(ROOT / "research/upstream/capability_rows.jsonl"),
                    help="curated source of every capability row")
    ap.add_argument("--link-overrides", default=str(ROOT / "research/upstream/test_link_overrides.jsonl"))
    ap.add_argument("--github", default=str(ROOT / "research/upstream/github"),
                    help="saved read-only GitHub snapshot (github_fetch.py); read offline")
    ap.add_argument("--env-lock", default=str(ROOT / "envs/sindy-ref.txt"))
    ap.add_argument("--results", default=str(ROOT / "results" / "reference"))
    ap.add_argument("--audit-history", default=str(ROOT / "docs/reference/audit/tests_examples_history.md"))
    ap.add_argument("--secondary", nargs="*", default=["v1.7.5", "v2.0.0"])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    git = Git(a.upstream)
    ref = a.ref
    head = git.run("rev-parse", "HEAD").strip()
    main_label = f"main@{head[:7]}"
    scratch = tempfile.mkdtemp(prefix="inventory-")
    try:
        tree = git.ls_tree(ref)
        tree_main = git.ls_tree("HEAD")
        res_ref = PathResolver([e["path"] for e in tree])
        res_main = PathResolver([e["path"] for e in tree_main])
        line_counts = {}
        for e in tree:
            if e["path"].endswith((".py", ".toml", ".yml", ".md", ".rst")):
                line_counts[(ref, e["path"])] = git.show(ref, e["path"]).count("\n") + 1
        for e in tree_main:
            if e["path"].startswith("pysindy/") and e["path"].endswith(".py") or e["path"].startswith("asv_bench/"):
                line_counts[(main_label, e["path"])] = git.show("HEAD", e["path"]).count("\n") + 1

        files = build_files(git, ref)
        mods = scan_tree(git, ref, ref)
        surf = Surface(mods)
        runtime = run_runtime_probe(a.ref_python, sorted(mods), scratch)
        api = build_api(surf, runtime, ref)
        rows, prs = load_capability_rows(Path(a.rows))
        mtext = Path(a.matrix).read_text()
        rendered, where, mprob = render_matrix(mtext, rows, prs)
        mprob += matrix_checks(rows, prs, rendered)
        if mprob:
            for m_ in mprob:
                print("MATRIX CHECK FAILED:", m_, file=sys.stderr)
            return 2
        if rendered != mtext:
            Path(a.matrix).write_text(rendered)
        for r_ in rows + prs:
            r_["line"] = where[r_["id"]]
        row_index = build_row_index(rows, res_ref, res_main, ref, main_label, line_counts)
        map_api_to_capabilities(api, row_index)
        api_names = {r["name"] for r in api if r["visibility"] == "public" and r["kind"] in
                     ("class", "function", "alias")}
        for r in api:
            if r["kind"] == "function" and r["capability_link_method"]:
                rows_ = {k for k, v in r["capability_link_method"].items() if v.startswith("location-")}
                if rows_:
                    FN_ROWS.setdefault(r["name"], set()).update(rows_)
        for rid, ri in row_index.items():
            if not ri["main_only"]:
                TOKEN_DF.update(ri["tokens"])
                TOKEN_DF["__rows__"] += 1

        caps = []
        for row in rows:
            c = row["cells"]
            disp_raw = c[6]
            base = "native" if disp_raw.startswith("native") else disp_raw
            disp = DISPOSITION_MAP[base]
            mil = re.match(r"native-(M\d+)", disp_raw)
            if mil:
                target = mil.group(1)
            elif disp == "compatibility adapter":
                mm = re.findall(r"\bM([3-6])\b", c[8])
                target = f"M{min(mm)}" if mm else "M5"
            elif disp == "benchmark-only":
                target = "bench-adapter (no candidate milestone)"
            elif disp == "deferred":
                target = "deferred (revisit after M7 if a registered workload needs it)"
            else:
                target = "none (omitted)"
            ri = row_index[row["id"]]
            ev_links = sorted(set(re.findall(r"\b(?:CA-[\d.]+|LD-[CH]\d+|OP-B-\d+[a-z]?|OP-E\d+|TH:[0-9a-f]{7,12}|"
                                             r"CA §[\d.]+|LD §[\d.]+|TH §[\d.]+)", " ".join(c[1:]))))
            caps.append({
                "id": row["id"], "area": row["section"], "matrix_line": row["line"],
                "version_scope": "main-only" if "-M" in row["id"] else ref,
                "description": strip_md(c[1]), "documented_behavior": strip_md(c[1]),
                "upstream_location_raw": c[2], "source_locations": [l["loc"] for l in ri["locations"]],
                "unresolved_locations": ri["unresolved"],
                "upstream_evidence_raw": c[3],
                "evidence_test_files": sorted({TEST_CODES[t] for t in re.findall(r"\b(T-[a-z]+)\b", c[3])
                                               if t in TEST_CODES}),
                "known_upstream_issues": strip_md(c[4]),
                "issue_locations": [l["loc"] for l in ri["issue_locations"]],
                "plan_class": c[5].split("(")[0].strip(), "matrix_disposition": disp_raw,
                "disposition": disp, "priority": c[7], "target_milestone": target,
                "implementation_status": "pending", "owner": "candidate",
                "candidate_entry_point": None, "parity_evidence": [],
                "limitations_rationale": strip_md(c[8]),
                "replacement_guidance": strip_md(c[8]) if disp in ("intentionally omitted", "deferred") else None,
                "evidence_links": ev_links + [f"FEATURE_MATRIX.md:L{row['line']}"],
                "source_record": f"research/upstream/capability_rows.jsonl:L{row['source_line']}",
                "placeholders": {"owner": "placeholder pending M3 (assigned when the M2 contracts are frozen)",
                                 "candidate_entry_point": "placeholder pending M3"},
                "related_api_ids": [], "test_ids": [], "example_ids": []})
        caps_by_id = {c["id"]: c for c in caps}
        for r in api:
            for cid in r["capability_ids"]:
                if r["kind"] != "export":
                    caps_by_id[cid]["related_api_ids"].append(r["id"])

        api_by_id = {r["id"]: r for r in api}
        feas = module_feasibility(git, ref, api_by_id, caps_by_id)
        overrides = load_link_overrides(Path(a.link_overrides))
        jn, _ = parse_junit(Path(a.results) / "upstream-tests-20261226-163340.xml")
        examples, ex_by_test = build_examples(git, ref, rows, row_index, caps_by_id, api_names, jn)
        tests, recon = build_tests(git, ref, a.ref_python, scratch, Path(a.results), rows, row_index, caps_by_id,
                                   api_names, ex_by_test, feas, overrides)
        for t in tests:
            for cid in t["capability_ids"]:
                caps_by_id[cid]["test_ids"].append(t["id"])
        for e in examples:
            for cid in e["capability_ids"]:
                caps_by_id[cid]["example_ids"].append(e["id"])
        notes = build_release_notes(git, out / "release_notes")
        pr_commits = pr_commit_map(git)
        note_links = link_release_notes(git, notes, pr_commits)
        gh_items, gh_manifest = load_github(Path(a.github))
        gh_status = ({"snapshot": "research/upstream/github/manifest.json", "items": len(gh_items),
                      "retrieved": gh_manifest.get("started"), "authenticated": gh_manifest.get("authenticated"),
                      "stopped": gh_manifest.get("stopped"),
                      "http_status": sorted({str(r.get("http_status")) for r in gh_manifest["requests"]}),
                      "queries": [r["query"] for r in gh_manifest["requests"]]}
                     if gh_items is not None else gh_manifest)
        regs, reg_meta = build_regressions(git, ref, row_index, rows, Path(a.audit_history), note_links, gh_status)
        gh_recs = build_github(gh_items, regs, pr_commits, git)
        if gh_items is not None:
            nums = set(gh_items)
            reg_meta["github"]["numbers_missing_from_snapshot"] = sorted(
                set(range(1, max(nums) + 1)) - nums) if nums else []
            reg_meta["github"]["referenced_but_missing"] = sorted(
                {g["number"] for r in regs for g in r["github_refs"] if not g["in_snapshot"]})
        reg_meta["release_notes"] = notes
        for r in regs:
            for cid in r["capability_ids"]:
                caps_by_id[cid].setdefault("regression_ids", []).append(r["id"])
        for c in caps:
            for k in ("related_api_ids", "test_ids", "example_ids"):
                c[k] = sorted(set(c[k]))
            c["regression_ids"] = sorted(set(c.get("regression_ids", [])))
        caps.sort(key=lambda c: c["id"])

        refs = list(a.secondary) + [ref, "HEAD"]
        deltas, dsummary, dsizes = build_deltas(git, refs, ref)
        shas = {r: git.run("rev-parse", f"{r}^{{commit}}").strip() for r in refs}
        dsizes = {("main (HEAD)" if k == "HEAD" else k): v for k, v in dsizes.items()}
        shas = {("main (HEAD)" if k == "HEAD" else k): v for k, v in shas.items()}
        dsummary = [(x, "main (HEAD)" if y == "HEAD" else y, *rest) for x, y, *rest in dsummary]
        for d in deltas:
            if d["to"] == "HEAD":
                d["to"] = f"main@{head[:7]}"
                d["id"] = d["id"].replace("..HEAD:", f"..main@{head[:7]}:")
        deltas.sort(key=lambda r: r["id"])

        env = ref_env_versions(a.ref_python, scratch)
        why = {"v1.7.5": "last 1.x release (2023-04-07): v1 API (SINDy(feature_names=, t_default=, discrete_time=), "
                         "SR3(threshold=, nu=), fit(ensemble=, quiet=)) used by the stale in-repo notebooks",
               "v2.0.0": "first stable 2.x release (2025-08-21): v2 API redesign (DiscreteSINDy split, "
                         "reg_weight_lam, t required)"}
        envlock = env_lock_info(Path(a.env_lock), env)
        lock = build_lock(git, a.upstream, ref, a.ref_python, env, [(s, why.get(s, "secondary")) for s in a.secondary],
                          scratch, envlock)
        lock["drift"]["api_delta"] = f"release_deltas.jsonl ({ref}..main@{head[:7]})"

        write_jsonl(out / "files.jsonl", files)
        write_jsonl(out / "api.jsonl", api)
        write_jsonl(out / "capabilities.jsonl", caps)
        write_jsonl(out / "tests.jsonl", tests)
        write_jsonl(out / "examples.jsonl", examples)
        write_jsonl(out / "regressions.jsonl", regs)
        write_jsonl(out / "release_deltas.jsonl", deltas)
        write_jsonl(out / "github_issues.jsonl", gh_recs)
        write_deltas_md(out / "release_deltas.md", dsummary, dsizes, shas, ref)
        lock["outputs"] = {}
        for name in ("files.jsonl", "api.jsonl", "capabilities.jsonl", "tests.jsonl", "examples.jsonl",
                     "regressions.jsonl", "release_deltas.jsonl", "github_issues.jsonl", "capability_rows.jsonl",
                     "test_link_overrides.jsonl"):
            data = (out / name).read_bytes() if (out / name).exists() else (ROOT / "research/upstream" / name).read_bytes()
            lock["outputs"][name] = {"records": data.count(b"\n"), "sha256": hashlib.sha256(data).hexdigest()}
        lock["test_collection"] = {k: recon[k] for k in ("collected",)} | {"summary": recon["collect"]["summary"]}
        lock["regression_scope"] = reg_meta
        (out / "reference.lock.json").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
        res, unm = accounting(out, files, api, caps, tests, examples, regs, deltas, rows, recon, reg_meta, row_index,
                              prs, feas, gh_recs, lock)
        for k, (pct, dup, bad) in res.items():
            print(f"{k:13s} accounting {pct:6.1f}%  duplicates={len(dup)} unclassified={len(bad)}")
        print(f"files={len(files)} api={len(api)} capabilities={len(caps)} tests={len(tests)} "
              f"examples={len(examples)} regressions={len(regs)} deltas={len(deltas)} github={len(gh_recs)} "
              f"unmapped_public_api={len(unm)}")
        print("replay strategies:", dict(collections.Counter(t["replay_strategy"] for t in tests)))
        if recon["unused_link_overrides"]:
            print("UNUSED LINK OVERRIDES:", recon["unused_link_overrides"], file=sys.stderr)
            return 1
        bad = [k for k, (pct, dup, b) in res.items() if pct < 100.0 or dup]
        return 1 if bad else 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
