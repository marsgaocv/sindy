"""Code-size and complexity counts with one rule set for every codebase (plan §8.4 Simplicity).

Per file: physical lines, SLOC (non-blank, non-comment-only, docstrings excluded), logical lines
(AST statements), AST nodes, functions/classes, cyclomatic complexity per function (1 + branch
points: if/for/while/except/with/assert/boolop operands-1/comprehension ifs/ternaries/match cases).
Usage: python code_counts.py LABEL=PATH [LABEL=PATH ...]  (PATH = dir or file; *.py only)
"""
import ast
import io
import json
import sys
import tokenize
from pathlib import Path

BRANCH = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.With, ast.AsyncWith,
          ast.Assert, ast.IfExp, ast.comprehension, ast.match_case)


def sloc(src):
    doc_lines = set()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None),
                                                                     ast.Constant) \
                    and isinstance(body[0].value.value, str):
                doc_lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    code_lines = set()
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
                            tokenize.DEDENT, tokenize.ENDMARKER):
            code_lines.update(range(tok.start[0], tok.end[0] + 1))
    return len(code_lines - doc_lines)


def cc(fn):
    n = 1
    for node in ast.walk(fn):
        if isinstance(node, BRANCH):
            n += 1
        elif isinstance(node, ast.BoolOp):
            n += len(node.values) - 1
    return n


def count(path):
    files = [path] if path.is_file() else sorted(path.rglob("*.py"))
    tot = dict(files=0, physical=0, sloc=0, logical=0, ast_nodes=0, functions=0, classes=0)
    ccs = []
    for f in files:
        src = f.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        tot["files"] += 1
        tot["physical"] += src.count("\n") + (0 if src.endswith("\n") else 1)
        tot["sloc"] += sloc(src)
        tot["logical"] += sum(isinstance(n, ast.stmt) for n in ast.walk(tree))
        tot["ast_nodes"] += sum(1 for _ in ast.walk(tree))
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                tot["functions"] += 1
                ccs.append(cc(n))
            elif isinstance(n, ast.ClassDef):
                tot["classes"] += 1
    ccs.sort()
    tot["cc_mean"] = round(sum(ccs) / len(ccs), 2) if ccs else 0
    tot["cc_p90"] = ccs[int(0.9 * (len(ccs) - 1))] if ccs else 0
    tot["cc_max"] = ccs[-1] if ccs else 0
    tot["funcs_cc_gt_10"] = sum(c > 10 for c in ccs)
    return tot


if __name__ == "__main__":
    rows = {}
    for arg in sys.argv[1:]:
        label, _, p = arg.partition("=")
        rows[label] = count(Path(p))
    print(json.dumps(rows, indent=1))
