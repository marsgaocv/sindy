"""M7 per-module complexity report (MASTER_PLAN §8.4 "Simplicity"; docs/plans/M7.md workstream 4).

Counting rules (identical for every codebase measured, including PySINDy):
* physical lines, SLOC, logical lines (AST statements), AST nodes, functions, classes and
  cyclomatic complexity per function -- exactly `code_counts.py` (SLOC excludes blank lines,
  comment-only lines and docstrings; CC = 1 + branch points);
* cyclomatic summary per unit: sum, mean, p90 (nearest-rank on the sorted list, as code_counts),
  max, number of functions with CC > 10;
* duplication -- code_counts has none, so a token-shingle measure is defined here: tokens of the
  code with comments, docstrings and layout removed; "exact" keeps identifier and literal text
  (type-1 clones), "normalized" maps identifiers to N, numbers to 0 and strings to S (type-1+2
  clones, i.e. copies with renamed variables); a token is duplicated when it lies in a window of
  K = 40 consecutive tokens that occurs at least twice within the measured unit set (the same
  file or another file of the same component). Reported as the duplicated share of tokens;
* coupling -- the import graph between the modules of one package (all imports, including the
  lazy ones inside functions; relative imports resolved): fan-out = distinct package modules a
  module imports, fan-in = distinct package modules importing it;
* direct dependencies -- the distinct top-level non-stdlib, non-package import roots, split into
  module-level (import time) and lazy (inside a function).

Usage:
    python sindy-bench/tools/complexity_report.py --json results/reports/m7_complexity.json \
        --md results/reports/m7_complexity.md
"""
from __future__ import annotations

import argparse
import ast
import collections
import datetime as dt
import io
import json
import subprocess
import sys
import tokenize
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_counts  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = Path("/home/mars/sindy_upstream/pysindy-v2.1.0")
K = 40
STDLIB = set(sys.stdlib_module_names)
_SKIP_TOK = (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
             tokenize.ENDMARKER)


# ---------------------------------------------------------------- per-unit measures
def _docstring_lines(tree):
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(
                    getattr(body[0], "value", None), ast.Constant) and isinstance(
                    body[0].value.value, str):
                lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    return lines


def tokens(src, normalized):
    """Code tokens without comments, layout and docstrings (see module docstring)."""
    import keyword
    doc = _docstring_lines(ast.parse(src))
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type in _SKIP_TOK or tok.start[0] in doc:
            continue
        text = tok.string
        if normalized:
            if tok.type == tokenize.NAME and not keyword.iskeyword(text):
                text = "N"
            elif tok.type == tokenize.NUMBER:
                text = "0"
            elif tok.type == tokenize.STRING or tok.type == getattr(tokenize, "FSTRING_START", -1):
                text = "S"
        out.append(text)
    return out


def duplication(sources, k=K):
    """{name: (dup_tokens, tokens)} for exact and normalized shingles over a set of sources."""
    res = {}
    for mode in ("exact", "normalized"):
        toks = {n: tokens(s, mode == "normalized") for n, s in sources.items()}
        counts = collections.Counter()
        for t in toks.values():
            for i in range(len(t) - k + 1):
                counts[hash(tuple(t[i:i + k]))] += 1
        per = {}
        for n, t in toks.items():
            covered = [False] * len(t)
            for i in range(len(t) - k + 1):
                if counts[hash(tuple(t[i:i + k]))] >= 2:
                    for j in range(i, i + k):
                        covered[j] = True
            per[n] = (sum(covered), len(t))
        res[mode] = per
    return res


def measure_source(src):
    tree = ast.parse(src)
    fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    ccs = sorted(code_counts.cc(f) for f in fns)
    return {
        "physical": src.count("\n") + (0 if src.endswith("\n") or not src else 1),
        "sloc": code_counts.sloc(src),
        "logical": sum(isinstance(n, ast.stmt) for n in ast.walk(tree)),
        "ast_nodes": sum(1 for _ in ast.walk(tree)),
        "functions": len(fns),
        "classes": sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)),
        "ccs": ccs,
    }


def summarize(m):
    ccs = sorted(m.pop("ccs"))
    m["cc_sum"] = sum(ccs)
    m["cc_mean"] = round(sum(ccs) / len(ccs), 2) if ccs else 0
    m["cc_p90"] = ccs[int(0.9 * (len(ccs) - 1))] if ccs else 0
    m["cc_max"] = ccs[-1] if ccs else 0
    m["funcs_cc_gt_10"] = sum(c > 10 for c in ccs)
    return m


def add(ms):
    keys = ("physical", "sloc", "logical", "ast_nodes", "functions", "classes")
    tot = {k: sum(m[k] for m in ms) for k in keys}
    tot["ccs"] = [c for m in ms for c in m["ccs"]]
    return tot


# ---------------------------------------------------------------- imports and coupling
def _module_name(path, pkg_root, pkg):
    rel = path.relative_to(pkg_root).with_suffix("")
    parts = [pkg] + list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def imports(path, pkg_root, pkg):
    """[(target, lazy)] for every import; package-relative imports resolved to dotted names."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    me = _module_name(path, pkg_root, pkg)
    is_pkg = path.name == "__init__.py"
    base = me.split(".") if is_pkg else me.split(".")[:-1]
    top = set(map(id, tree.body))
    out = []

    def visit(node, lazy):
        for child in ast.iter_child_nodes(node):
            child_lazy = lazy
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                child_lazy = "lazy"
            elif isinstance(node, ast.Try) and not lazy:
                child_lazy = "guarded"
            if isinstance(child, ast.Import):
                out.extend((a.name, child_lazy) for a in child.names)
            elif isinstance(child, ast.ImportFrom):
                if child.level:
                    anchor = base[:len(base) - (child.level - 1)]
                    mod = ".".join(anchor + ([child.module] if child.module else []))
                else:
                    mod = child.module or ""
                out.append((mod, child_lazy))
                for a in child.names:            # `from . import pde` imports a submodule
                    out.append((f"{mod}.{a.name}", child_lazy))
            visit(child, child_lazy)

    visit(tree, False)
    del top
    return me, out


def coupling(files, pkg_root, pkg):
    mods = {_module_name(f, pkg_root, pkg): f for f in files}
    fan_out = {m: set() for m in mods}
    deps = {m: {"module_level": set(), "guarded": set(), "lazy": set()} for m in mods}
    for m, f in mods.items():
        _, imps = imports(f, pkg_root, pkg)
        for target, lazy in imps:
            root = target.split(".")[0]
            if root == pkg:
                # longest package module that prefixes the target
                cand = [x for x in mods if target == x or target.startswith(x + ".")]
                if cand:
                    t = max(cand, key=len)
                    if t != m and t != pkg:
                        fan_out[m].add(t)
            elif root and root not in STDLIB:
                deps[m][lazy or "module_level"].add(root)
    fan_in = {m: sorted(x for x in mods if m in fan_out[x]) for m in mods}
    return ({m: {"fan_out": len(fan_out[m]), "fan_in": len(fan_in[m]),
                 "imports": sorted(fan_out[m]), "imported_by": fan_in[m],
                 "external_module_level": sorted(deps[m]["module_level"]),
                 "external_guarded": sorted(deps[m]["guarded"] - deps[m]["module_level"]),
                 "external_lazy": sorted(deps[m]["lazy"] - deps[m]["module_level"]
                                         - deps[m]["guarded"])}
             for m in mods})


def cycles(coup):
    """Strongly connected components of size > 1 of the import graph (Tarjan)."""
    index, low, stack, on, out, n = {}, {}, [], set(), [], [0]

    def strong(v):
        index[v] = low[v] = n[0]; n[0] += 1; stack.append(v); on.add(v)
        for w in coup[v]["imports"]:
            if w not in coup:
                continue
            if w not in index:
                strong(w); low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop(); on.discard(w); comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                out.append(sorted(comp))

    for v in sorted(coup):
        if v not in index:
            strong(v)
    return sorted(out)


# ---------------------------------------------------------------- report
def _deps(coup, group):
    acc = collections.defaultdict(lambda: {"module_level": set(), "guarded": set(),
                                           "lazy": set()})
    for m, c in coup.items():
        g = acc[group(m)]
        g["module_level"] |= set(c["external_module_level"])
        g["guarded"] |= set(c["external_guarded"])
        g["lazy"] |= set(c["external_lazy"])
    out = {}
    for k, g in acc.items():
        out[k] = {"module_level": sorted(g["module_level"]),
                  "guarded": sorted(g["guarded"] - g["module_level"]),
                  "lazy": sorted(g["lazy"] - g["module_level"] - g["guarded"])}
    return out


def py_files(path, exclude=()):
    return sorted(p for p in path.rglob("*.py")
                  if "__pycache__" not in p.parts and not any(e in p.parts for e in exclude))


def unit_table(files, base):
    rows, srcs = {}, {}
    for f in files:
        src = f.read_text(encoding="utf-8", errors="replace")
        try:
            rows[str(f.relative_to(base))] = measure_source(src)
            srcs[str(f.relative_to(base))] = src
        except SyntaxError:
            continue
    return rows, srcs


def component(files, base, per_file=True):
    rows, srcs = unit_table(files, base)
    dup = duplication(srcs)
    total = summarize(add(list(rows.values())))
    for mode in ("exact", "normalized"):
        d = sum(v[0] for v in dup[mode].values()); n = sum(v[1] for v in dup[mode].values())
        total[f"dup_{mode}_pct"] = round(100 * d / n, 2) if n else 0.0
    total["tokens"] = sum(v[1] for v in dup["exact"].values())
    total["files"] = len(rows)
    out = {"total": total}
    if per_file:
        files_out = {}
        for name, m in rows.items():
            m = summarize(dict(m))
            for mode in ("exact", "normalized"):
                d, n = dup[mode][name]
                m[f"dup_{mode}_pct"] = round(100 * d / n, 2) if n else 0.0
            files_out[name] = m
        out["files"] = files_out
    return out


def markdown_lines(path):
    phys = nonblank = 0
    nfiles = 0
    for f in sorted(path.rglob("*.md")) + sorted(path.rglob("*.rst")):
        t = f.read_text(encoding="utf-8", errors="replace")
        nfiles += 1
        phys += t.count("\n")
        nonblank += sum(1 for line in t.splitlines() if line.strip())
    return {"files": nfiles, "physical": phys, "nonblank": nonblank}


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def build():
    src = ROOT / "src" / "sindy"
    core = [p for p in py_files(src) if "compat" not in p.parts]
    compat = py_files(src / "compat")
    pkg = {"core": component(core, src), "compat": component(compat, src),
           "optional": {"total": None, "note": "no optional-extension modules exist: pyproject "
                        "declares no extras (C9); scikit-learn is used lazily/optionally by "
                        "compat only"}}
    pkg["shipped_total"] = component(core + compat, src, per_file=False)["total"]
    pkg["coupling"] = coupling(core + compat, src, "sindy")
    pkg["import_cycles"] = cycles(pkg["coupling"])
    pkg["direct_dependencies"] = _deps(pkg["coupling"], lambda m: "compat" if ".compat" in m
                                       else "core")
    pkg["declared_dependencies"] = ["numpy>=2.0", "scipy>=1.11"]
    others = {
        "tests": component(py_files(ROOT / "tests"), ROOT / "tests", per_file=False),
        "bench (sindy-bench/)": component(py_files(ROOT / "sindy-bench"), ROOT / "sindy-bench",
                                          per_file=False),
        "harness (harness/)": component(py_files(ROOT / "harness"), ROOT / "harness",
                                        per_file=False),
        "docs (executable .py under docs/)": component(py_files(ROOT / "docs"), ROOT / "docs",
                                                        per_file=False),
        "examples (examples/)": component(py_files(ROOT / "examples"), ROOT / "examples",
                                          per_file=False),
        "research scripts (research/)": component(py_files(ROOT / "research"), ROOT / "research",
                                                  per_file=False),
        "prototypes (not production)": component(py_files(ROOT / "prototypes"),
                                                 ROOT / "prototypes", per_file=False),
    }
    for v in others.values():
        v["total"].pop("ccs", None)
    prose = {"docs/ (markdown)": markdown_lines(ROOT / "docs"),
             "top-level markdown": {"files": len(list(ROOT.glob("*.md"))),
                                    "physical": sum(f.read_text().count("\n")
                                                    for f in ROOT.glob("*.md"))}}
    up = {}
    if UPSTREAM.exists():
        upkg = UPSTREAM / "pysindy"
        up["package"] = component(py_files(upkg), upkg)
        up["coupling"] = coupling(py_files(upkg), upkg, "pysindy")
        up["import_cycles"] = cycles(up["coupling"])
        up["direct_dependencies"] = _deps(up["coupling"], lambda m: "package")["package"]
        up["tests"] = component(py_files(UPSTREAM / "test"), UPSTREAM / "test", per_file=False)
        up["docs_prose"] = markdown_lines(UPSTREAM / "docs")
        up["examples_py"] = component(py_files(UPSTREAM / "examples"), UPSTREAM / "examples",
                                      per_file=False)
        up["examples_notebooks"] = len(list((UPSTREAM / "examples").rglob("*.ipynb")))
    return {
        "schema": "m7-complexity/v1",
        "generated": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": git("rev-parse", "HEAD"),
        "src_dirty": bool(git("status", "--porcelain", "src")),
        "rules": {"counting": "sindy-bench/tools/code_counts.py (sloc, logical, ast, cc)",
                  "duplication": f"token shingles, K={K}, exact and identifier-normalized, "
                                 "within the measured component",
                  "coupling": "intra-package import graph incl. lazy imports",
                  "python": sys.version.split()[0]},
        "sindy": pkg, "other_components": others, "prose": prose,
        "upstream_v2.1.0": up,
    }


def _row(name, m, cols):
    return "| " + name + " | " + " | ".join(str(m.get(c, "")) for c in cols) + " |"


COLS = ["physical", "sloc", "logical", "ast_nodes", "functions", "classes", "cc_sum", "cc_mean",
        "cc_p90", "cc_max", "funcs_cc_gt_10", "dup_exact_pct", "dup_normalized_pct"]


def render(r):
    w = []
    w.append("# M7 complexity report (per module, §8.4 Simplicity)")
    w.append("")
    w.append(f"Commit `{r['commit'][:10]}` (src dirty: {r['src_dirty']}), generated "
             f"{r['generated']} by `sindy-bench/tools/complexity_report.py`. Counting rules: "
             f"{r['rules']['counting']}; duplication: {r['rules']['duplication']}; coupling: "
             f"{r['rules']['coupling']}. The same rules are applied to PySINDy v2.1.0 below and in "
             "`m7_matched_comparison.md`.")
    w.append("")
    head = "| unit | " + " | ".join(COLS) + " |"
    sep = "|---" * (len(COLS) + 1) + "|"
    for comp in ("core", "compat"):
        w.append(f"## sindy {comp} (`src/sindy`{'/compat' if comp == 'compat' else ''})")
        w.append("")
        w += [head, sep]
        for name, m in r["sindy"][comp]["files"].items():
            w.append(_row(f"`{name}`", m, COLS))
        w.append(_row(f"**{comp} total**", r["sindy"][comp]["total"], COLS))
        w.append("")
    w.append("Optional-extension component: " + r["sindy"]["optional"]["note"] + ".")
    w.append("")
    w.append("**Shipped total (core + compat):** " + ", ".join(
        f"{c} {r['sindy']['shipped_total'][c]}" for c in COLS if c in r["sindy"]["shipped_total"])
        + ".")
    w.append("")
    w.append("## Coupling (import graph inside `sindy`, lazy imports included)")
    w.append("")
    w.append("| module | fan-in | fan-out | imports | external (import time) | external (try-guarded) "
             "| external (lazy) |")
    w.append("|---|---|---|---|---|---|---|")
    for m, c in sorted(r["sindy"]["coupling"].items()):
        w.append(f"| `{m}` | {c['fan_in']} | {c['fan_out']} | "
                 f"{', '.join(x.replace('sindy.', '') for x in c['imports']) or '-'} | "
                 f"{', '.join(c['external_module_level']) or '-'} | "
                 f"{', '.join(c['external_guarded']) or '-'} | "
                 f"{', '.join(c['external_lazy']) or '-'} |")
    w.append("")
    w.append("Import cycles (strongly connected components): " + (
        "; ".join(" <-> ".join(x.replace("sindy.", "") for x in cyc)
                  for cyc in r["sindy"]["import_cycles"]) or "none") + ".")
    w.append("")
    dd = r["sindy"]["direct_dependencies"]
    w.append("**Direct dependencies.** Declared: " + ", ".join(r["sindy"]["declared_dependencies"])
             + ". Imported by core: " + json.dumps(dd.get("core", {})) + "; by compat: "
             + json.dumps(dd.get("compat", {})) + ".")
    w.append("")
    w.append("## Other components (counted separately, never added to shipped source)")
    w.append("")
    cols2 = ["files", "physical", "sloc", "logical", "ast_nodes", "functions", "cc_mean",
             "cc_max", "funcs_cc_gt_10", "dup_exact_pct", "dup_normalized_pct"]
    w.append("| component | " + " | ".join(cols2) + " |")
    w.append("|---" * (len(cols2) + 1) + "|")
    for name, v in r["other_components"].items():
        t = dict(v["total"])
        t.setdefault("files", "")
        w.append(_row(name, t, cols2))
    w.append("")
    w.append("Prose: " + json.dumps(r["prose"]) + ".")
    w.append("")
    up = r.get("upstream_v2.1.0")
    if up:
        w.append("## PySINDy v2.1.0, same rules (whole package; matched subsets in "
                 "`m7_matched_comparison.md`)")
        w.append("")
        w += [head, sep]
        for name, m in up["package"]["files"].items():
            w.append(_row(f"`{name}`", m, COLS))
        w.append(_row("**package total**", up["package"]["total"], COLS))
        w.append("")
        ut = up["tests"]["total"]
        w.append(f"Upstream tests: {ut['sloc']} SLOC ({ut['physical']} physical); examples (.py): "
                 f"{up['examples_py']['total']['sloc']} SLOC + {up['examples_notebooks']} "
                 f"notebooks; docs prose: {json.dumps(up['docs_prose'])}. Direct dependencies "
                 f"imported by the package: {json.dumps(up['direct_dependencies'])}. Import cycles: "
                 f"{len(up['import_cycles'])} ({'; '.join(' <-> '.join(c) for c in up['import_cycles'])}).")
        w.append("")
        hi = sorted(up["coupling"].items(), key=lambda kv: -kv[1]["fan_in"])[:5]
        w.append("Highest upstream fan-in: " + ", ".join(f"`{m}` {c['fan_in']}" for m, c in hi)
                 + ".")
        w.append("")
    w.append("## Reading notes")
    w.append("")
    w.append("- SLOC excludes docstrings and comments; physical lines include them. Neither is a "
             "quality score by itself: our modules carry long docstrings (physical >> SLOC).")
    w.append("- Duplication percentages depend on K and on the unit set (a component is compared "
             "with itself only). Normalized shingles also match structurally similar code such as "
             "parameter-validation blocks; they are an upper bound on copy-paste.")
    w.append("- No figure here counts removed coverage, deleted documentation or moved code as a "
             "gain: the measurement is a baseline at the M7 freeze, not a comparison over time.")
    return "\n".join(w) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--md")
    a = ap.parse_args(argv)
    r = build()
    # summaries: drop remaining raw cc lists
    for comp in ("core", "compat"):
        r["sindy"][comp]["total"].pop("ccs", None)
    r["sindy"]["shipped_total"].pop("ccs", None)
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1, sort_keys=False) + "\n")
    if a.md:
        Path(a.md).write_text(render(r))
    if not (a.json or a.md):
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
