#!/usr/bin/env python3
"""Deterministic upstream PySINDy inventory (MASTER_PLAN.md section 4.1 B and C).

Regenerate every machine-readable inventory in ``research/upstream/`` with one command:

    python research/upstream/inventory.py --upstream /home/mars/sindy_upstream/pysindy \
        --ref v2.1.0 --out research/upstream/

Inputs (all read-only):
  * the upstream full clone (``git`` read-only commands only; nothing is written inside it),
  * the reference interpreter (``--ref-python``, default the ``sindy-ref`` conda env) for the
    runtime API cross-check and for ``pytest --collect-only`` on a disposable copy of the tests,
  * ``FEATURE_MATRIX.md`` (capability rows and their stable IDs),
  * ``results/reference/*.xml`` (saved junit outcomes of the upstream suite runs),
  * ``docs/reference/audit/tests_examples_history.md`` (curated historical fixes).

Outputs: files.jsonl, api.jsonl, capabilities.jsonl, tests.jsonl, examples.jsonl,
regressions.jsonl, release_deltas.jsonl, release_deltas.md, reference.lock.json, ACCOUNTING.md.
Every output is sorted and contains no wall-clock timestamps, so two runs on the same inputs
produce byte-identical files. Uses only the standard library (plus the reference interpreter in
a subprocess). No network access is used.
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
REPLAY = ("unchanged replay via import bridge", "adapted assertion", "intentional exclusion",
          "reference-only")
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


# --------------------------------------------------------------------------- FEATURE_MATRIX
def parse_matrix(path: Path):
    rows, prs, section = [], [], None
    for lineno, line in enumerate(open(path), 1):
        if line.startswith("## "):
            section = line[3:].strip()
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if not re.match(r"^[A-Z]{2,3}-M?\d+$", cells[0]):
            continue
        rec = {"id": cells[0], "cells": cells, "section": section, "line": lineno}
        (prs if cells[0].startswith("PR-") else rows).append(rec)
    return rows, prs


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
                                      "source": seg, "decorators": decos,
                                      "name_words": set(n.name.split("_")[1:])}
    return funcs, mods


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


def build_tests(git, ref, ref_python, scratch, results_dir, rows, row_index, caps_by_id, api_names, examples_by_test):
    ids, collect_meta = collect_tests(git, ref, ref_python, scratch)
    funcs, tmods = scan_test_sources(git, ref)
    default_xml = results_dir / "upstream-tests-20261226-162126.xml"
    nb_xml = results_dir / "upstream-tests-20261226-163340.xml"
    jd, jd_suite = parse_junit(default_xml)
    jn, jn_suite = parse_junit(nb_xml)
    recs = []
    collected_keys = set()
    funcs_with_cases = collections.Counter()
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
        if path == "test/test_notebooks.py":
            ex = examples_by_test.get(nid)
            if ex:
                for c in ex["capability_ids"]:
                    links.setdefault(c, "via-example")
        elif f:
            prefer = {t for t in re.split(r"[-_\[\], ]+", param or "") if t in api_names}
            sc = score_rows(case_idents(f, param) | f["name_words"] | prefer, row_index, api_names,
                            MODULE_AREA.get(path, ()), prefer=prefer)
            if sc:
                top = max(sc.values())
                for rid in sorted(sc, key=lambda k: (-sc[k], k)):
                    if sc[rid] >= 0.6 * top and len([k for k, v in links.items() if v == "symbol-overlap"]) < 4:
                        links.setdefault(rid, "symbol-overlap")
        if path in MODULE_DEFAULT and (not links or all(k in INCIDENTAL and path not in INCIDENTAL[k]
                                                        for k in links)):
            links[MODULE_DEFAULT[path]] = "module-default"
        order = {"matrix-cites-test-location": 0, "symbol-overlap": 1, "via-example": 1, "module-default": 2}
        if links and path != "test/test_notebooks.py":
            prefer = {t for t in re.split(r"[-_\[\], ]+", param or "") if t in api_names}
            sc = score_rows(case_idents(f, param) | f["name_words"] | prefer, row_index, api_names,
                            MODULE_AREA.get(path, ()), prefer=prefer) if f else {}
            primary = sorted(links, key=lambda k: (k in INCIDENTAL and path not in INCIDENTAL[k],
                                                   order[links[k]], -sc.get(k, 0), k))[0]
        else:
            primary = None  # notebook tests: capabilities come from the example (see examples.jsonl)
        strategy, rationale, excl = replay_strategy(nid, path, f, tmods.get(path, {}), links, primary,
                                                    caps_by_id, res, examples_by_test.get(nid))
        gates = sorted(set(tmods.get(path, {}).get("optional_imports", [])) |
                       (set(tmods.get("test/conftest.py", {}).get("optional_imports", []))))
        recs.append({
            "id": f"TEST:{nid}", "nodeid": nid, "file": path, "function": fname, "param_id": param,
            "source_location": loc(ref, path, f["line"], f["end"]) if f else None,
            "markers": f["markers"] if f else [], "tier": tier,
            "optional_dependency_gates": gates,
            "private_imports_in_module": tmods.get(path, {}).get("private_imports", []),
            "junit_run": run, "outcome": res["outcome"], "outcome_reason": res.get("reason"),
            "capability_ids": sorted(links), "link_method": {k: links[k] for k in sorted(links)} or None,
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
    }
    return sorted(recs, key=lambda r: r["id"]), recon


ADAPT_PATTERNS = [
    (r"\bAxesArray\b|\.ax_\w+|\baxes=|comprehend_axes|\.axes\b", "asserts on upstream AxesArray axis metadata"),
    (r"\b_\w+\(", "calls private upstream helpers"),
    (r"\.\b_(?!_)\w+", "reads private attributes"),
]


def replay_strategy(nid, path, f, tmod, links, primary, caps, res, example):
    disp = {k: caps[k]["disposition"] for k in links if k in caps}
    if path == "test/test_notebooks.py":
        if example and example.get("all_native_or_compat") and res["outcome"] == "passed":
            return REPLAY[0], "example script uses only native/compatibility capabilities", None
        why = "upstream failure (stale notebook)" if res["outcome"] == "failed" else \
            "skipped upstream" if res["outcome"] == "skipped" else "end-to-end example spanning non-native capabilities"
        return REPLAY[3], f"example smoke test; {why}; legacy-example replay is an M3 adapted workflow", None
    if primary is None:
        return REPLAY[3], "no capability link", None
    pd = disp.get(primary)
    if pd in ("intentionally omitted", "deferred"):
        return REPLAY[2], f"primary capability {primary} is {pd}", primary
    if pd == "benchmark-only":
        return REPLAY[3], f"primary capability {primary} is benchmark-only (runs through the SINDy-Bench adapter)", None
    omitted = [k for k, v in disp.items() if v in ("intentionally omitted",) and links[k] != "module-default"]
    src = f["source"] if f else ""
    reasons = []
    for pat, why in ADAPT_PATTERNS:
        if re.search(pat, src):
            reasons.append(why)
    if tmod.get("private_imports") and any(pi.rsplit(".", 1)[-1] in src for pi in tmod["private_imports"]):
        reasons.append("imports private upstream helpers")
    if omitted and not reasons:
        reasons.append("also exercises omitted capability " + ",".join(sorted(omitted)))
    if reasons:
        return REPLAY[1], "; ".join(sorted(set(reasons))) + f" (primary {primary}: {pd})", None
    return REPLAY[0], f"primary capability {primary} is {pd}; public API only", None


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
    exfiles = sorted(p for p in files if (p.startswith("examples/") and not p.startswith("examples/data/")
                                          and p.endswith((".py", ".ipynb"))) or
                     (p.startswith("docs/") and p.endswith((".ipynb",))) or p == "docs/Youtube/generate_data.py")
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
                    "publish_notebook.py": "publishing-tool", "generate_data.py": "data-generator"}.get(
                p.rsplit("/", 1)[-1], "script")
        idents = set(re.findall(r"\b[A-Za-z_]\w*\b", code))
        links = {}
        for c in sorted(path_codes.get(p, ())):
            for rid in code_to_rows.get(c, ()):
                links[rid] = "matrix-evidence-code"
        for key, rids in code_to_rows.items():
            if key.startswith("path:") and (p.startswith(key[5:]) or key[5:].startswith(p)):
                for rid in rids:
                    links.setdefault(rid, "matrix-cites-example-path")
        if kind in ("script", "notebook"):
            for rid, ri in row_index.items():
                if ri["main_only"] or rid in links or not ri["headline"]:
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
            elif kind == "notebook" and p.startswith("docs/"):
                classification = "not-run: docs notebook (not collected by upstream tests)"
            elif p.startswith("docs/"):
                classification = "not-run: docs data generator for docs/Youtube/PySINDy.ipynb"
            elif kind in ("mock-data", "data-generator", "helper-module"):
                classification = f"not-run: {kind} imported by an example script (exercised when it runs)"
            elif kind == "publishing-tool":
                classification = "not-run: repository tooling, not a workflow"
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


def build_regressions(git, ref, row_index, rows, audit_md):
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
        if not terms and not short:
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
            "broad_files_not_linked": broad})
    unresolved = sorted(s for s, f in audit_full.items() if f is None)
    meta = {"scope": "git log --all --no-merges (all local refs: main, 33 other remote-tracking branches, tags) "
                     f"= {len(commits)} non-merge commits; subject+body matched by {FIX_RE.pattern!r}; plus every "
                     "commit cited in docs/reference/audit/tests_examples_history.md section 5.2",
            "commits_scanned": len(commits), "matched": len(recs), "audit_shas": len(audit),
            "audit_shas_unresolved": unresolved,
            "unavailable_sources": ["GitHub issues and pull-request discussions (not fetched; no network used)",
                                    "GitHub release notes (not fetched; no in-tree CHANGELOG at the reference tag)",
                                    "external example repositories in examples/external.yml"]}
    return sorted(recs, key=lambda r: r["id"]), meta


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
def build_lock(git, upstream, ref, ref_python, env, secondaries, scratch):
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
        "reference_env": {"python_executable": ref_python, **env,
                          "install_command": "conda create -n sindy-ref python=3.11 && "
                                             "pip install -r envs/sindy-ref.txt  (pins pysindy==2.1.0, cvxpy==1.7.5; "
                                             "see docs/reference/PINNED_REFERENCE.md and D-0006)",
                          "lock_file": "envs/sindy-ref.txt",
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
def accounting(out, files, api, caps, tests, examples, regs, deltas, matrix_rows, recon, reg_meta, row_index):
    L = ["# Upstream inventory accounting (MASTER_PLAN 4.1 C)", "",
         f"Regenerate: `{REGEN_CMD}`", "",
         "Accounting = classified unique in-scope IDs / enumerated unique IDs. A record is *classified* when its "
         "category-specific classification field holds an allowed value. This establishes completeness relative "
         "to the declared inventory, not proof that every upstream behaviour is known.", "",
         "| Inventory | Classification field | Numerator | Denominator | Accounting | Duplicates | Unclassified IDs |",
         "|---|---|---:|---:|---:|---:|---|"]
    def acc(name, recs, field, allowed):
        ids = [r["id"] for r in recs]
        dup = [i for i, c in collections.Counter(ids).items() if c > 1]
        bad = sorted(r["id"] for r in recs if not allowed(r.get(field)))
        uniq = len(set(ids))
        num = uniq - len(set(bad))
        pct = 100.0 * num / uniq if uniq else 0.0
        L.append(f"| {name} | `{field}` | {num} | {uniq} | {pct:.1f}% | {len(dup)} | "
                 f"{', '.join(bad[:20]) or 'none'} |")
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
    L.append("")
    mids = sorted(r["id"] for r in matrix_rows)
    cids = sorted(c["id"] for c in caps)
    L += ["## Cross-inventory reconciliation", "",
          f"- FEATURE_MATRIX upstream rows: {len(mids)}; capabilities.jsonl records: {len(cids)}; "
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
          "- Unavailable sources: " + "; ".join(reg_meta["unavailable_sources"]) + ".", ""]
    (out / "ACCOUNTING.md").write_text("\n".join(L) + "\n")
    return res, unm


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--ref", default="v2.1.0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-python", default=os.path.expanduser("~/anaconda3/envs/sindy-ref/bin/python"))
    ap.add_argument("--matrix", default=str(ROOT / "FEATURE_MATRIX.md"))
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
        rows, prs = parse_matrix(Path(a.matrix))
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
                "related_api_ids": [], "test_ids": [], "example_ids": []})
        caps_by_id = {c["id"]: c for c in caps}
        for r in api:
            for cid in r["capability_ids"]:
                if r["kind"] != "export":
                    caps_by_id[cid]["related_api_ids"].append(r["id"])

        jn, _ = parse_junit(Path(a.results) / "upstream-tests-20261226-163340.xml")
        examples, ex_by_test = build_examples(git, ref, rows, row_index, caps_by_id, api_names, jn)
        tests, recon = build_tests(git, ref, a.ref_python, scratch, Path(a.results), rows, row_index, caps_by_id,
                                   api_names, ex_by_test)
        for t in tests:
            for cid in t["capability_ids"]:
                caps_by_id[cid]["test_ids"].append(t["id"])
        for e in examples:
            for cid in e["capability_ids"]:
                caps_by_id[cid]["example_ids"].append(e["id"])
        regs, reg_meta = build_regressions(git, ref, row_index, rows, Path(a.audit_history))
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
        lock = build_lock(git, a.upstream, ref, a.ref_python, env, [(s, why.get(s, "secondary")) for s in a.secondary],
                          scratch)
        lock["drift"]["api_delta"] = f"release_deltas.jsonl ({ref}..main@{head[:7]})"

        write_jsonl(out / "files.jsonl", files)
        write_jsonl(out / "api.jsonl", api)
        write_jsonl(out / "capabilities.jsonl", caps)
        write_jsonl(out / "tests.jsonl", tests)
        write_jsonl(out / "examples.jsonl", examples)
        write_jsonl(out / "regressions.jsonl", regs)
        write_jsonl(out / "release_deltas.jsonl", deltas)
        write_deltas_md(out / "release_deltas.md", dsummary, dsizes, shas, ref)
        lock["outputs"] = {}
        for name in ("files.jsonl", "api.jsonl", "capabilities.jsonl", "tests.jsonl", "examples.jsonl",
                     "regressions.jsonl", "release_deltas.jsonl"):
            data = (out / name).read_bytes()
            lock["outputs"][name] = {"records": data.count(b"\n"), "sha256": hashlib.sha256(data).hexdigest()}
        lock["test_collection"] = {k: recon[k] for k in ("collected",)} | {"summary": recon["collect"]["summary"]}
        lock["regression_scope"] = reg_meta
        (out / "reference.lock.json").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")
        res, unm = accounting(out, files, api, caps, tests, examples, regs, deltas, rows, recon, reg_meta, row_index)
        for k, (pct, dup, bad) in res.items():
            print(f"{k:13s} accounting {pct:6.1f}%  duplicates={len(dup)} unclassified={len(bad)}")
        print(f"files={len(files)} api={len(api)} capabilities={len(caps)} tests={len(tests)} "
              f"examples={len(examples)} regressions={len(regs)} deltas={len(deltas)} unmapped_public_api={len(unm)}")
        bad = [k for k, (pct, dup, b) in res.items() if pct < 100.0 or dup]
        return 1 if bad else 0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
