"""Cell-by-cell replay of an upstream example script: reference PySINDy vs sindy.compat.

    python sindy-bench/tools/legacy_cells.py <example-dir> --cand-python P --ref-python P [--out F]

Splits example.py at `# %%` markers (markdown cells skipped) and runs every cell in one namespace
per interpreter, continuing after a failing cell.  Per cell it records stdout and the exception
type/message.  Verdicts: identical | differs | cand_error (unsupported=<capability id> when the
error is our NotImplementedError naming one) | ref_error | both_error.

The candidate side uses a bridge package `pysindy` = sindy.compat.pysindy, plus `pysindy.utils`
holding only the example ODE right-hand sides (copied verbatim from upstream utils/odes.py; test
scaffolding, not package code).  The upstream checkout is copied, never written.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

UPSTREAM = Path("/home/mars/sindy_upstream/pysindy-v2.1.0/examples")
UTILS = '''import numpy as np
def lorenz(t, x, sigma=10, beta=2.66667, rho=28):
    return [sigma * (x[1] - x[0]), x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2]]
def lorenz_u(t):
    return np.column_stack([np.sin(2 * t) ** 2, t**2])
def lorenz_control(t, x, u_fun, sigma=10, beta=2.66667, rho=28):
    u = u_fun(t)
    return [sigma * (x[1] - x[0]) + u[0, 0], x[0] * (rho - x[2]) - x[1], x[0] * x[1] - beta * x[2] - u[0, 1]]
def enzyme(t, x, jx=0.6, Vmax=1.5, Km=0.3):
    return jx - Vmax * x / (Km + x)
'''
RUNNER = r'''
import contextlib, io, json, sys, traceback, warnings
import matplotlib; matplotlib.use("Agg")
cells = json.load(open(sys.argv[1])); ns = {"__name__": "__main__"}; out = []
warnings.simplefilter("ignore")
for i, src in enumerate(cells):
    buf = io.StringIO(); err = None
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"cell{i}", "exec"), ns)
    except BaseException as e:
        err = {"type": type(e).__name__, "msg": str(e)[:400]}
    import matplotlib.pyplot as plt; plt.close("all")
    out.append({"stdout": buf.getvalue(), "error": err})
json.dump(out, open(sys.argv[2], "w"))
'''


def cells_of(text):
    parts = re.split(r"^# %%.*$", text, flags=re.M)
    heads = re.findall(r"^# %%(.*)$", text, flags=re.M)
    return [p for h, p in zip(heads, parts[1:]) if "[markdown]" not in h and p.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("example")
    ap.add_argument("--cand-python", required=True)
    ap.add_argument("--ref-python", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    cells = cells_of((UPSTREAM / a.example / "example.py").read_text())
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "cells.json").write_text(json.dumps(cells))
        (tmp / "runner.py").write_text(RUNNER)
        br = tmp / "bridge" / "pysindy"
        br.mkdir(parents=True)
        (br / "__init__.py").write_text("from sindy.compat.pysindy import *  # noqa\nfrom sindy.compat.pysindy import __getattr__  # noqa\n")
        (br / "utils.py").write_text(UTILS)
        for who, py, path in (("reference", a.ref_python, None), ("candidate", a.cand_python, tmp / "bridge")):
            root = tmp / who
            shutil.copytree(UPSTREAM / a.example, root / a.example)
            shutil.copytree(UPSTREAM / "data", root / "data")
            env = dict(os.environ, MPLBACKEND="Agg", PYTHONHASHSEED="0")
            env.pop("PYTHONPATH", None)
            if path:
                env["PYTHONPATH"] = str(path)
            p = subprocess.run([py, str(tmp / "runner.py"), str(tmp / "cells.json"), str(tmp / f"{who}.json")],
                               cwd=root / a.example, env=env, capture_output=True, text=True, timeout=3600)
            if p.returncode:
                raise SystemExit(f"{who} runner crashed:\n{p.stderr[-3000:]}")
            res[who] = json.loads((tmp / f"{who}.json").read_text())
    rows = []
    for i, (r, c) in enumerate(zip(res["reference"], res["candidate"])):
        if r["error"] and c["error"]:
            v = "both_error"
        elif r["error"]:
            v = "ref_error"
        elif c["error"]:
            v = "cand_error"
        else:
            v = "identical" if r["stdout"] == c["stdout"] else "differs"
        cap = None
        if c["error"] and c["error"]["type"] == "NotImplementedError":
            m = re.search(r"\b([A-Z]{2,4}-\d{2})\b", c["error"]["msg"])
            cap = m and m.group(1)
        rows.append({"cell": i, "verdict": v, "unsupported": cap, "first_line": cells[i].strip().splitlines()[0][:80],
                     "ref": r, "cand": c})
    summary = {}
    for row in rows:
        summary[row["verdict"]] = summary.get(row["verdict"], 0) + 1
    doc = {"example": a.example, "n_cells": len(rows), "summary": summary, "cells": rows}
    if a.out:
        Path(a.out).write_text(json.dumps(doc, indent=1))
    print(json.dumps(summary))
    for row in rows:
        if row["verdict"] != "identical":
            e = row["cand"]["error"] or row["ref"]["error"] or {}
            print(f'{row["cell"]:3d} {row["verdict"]:10s} {row["unsupported"] or "":7s} {e.get("type","")}: {e.get("msg","")[:110]}')


if __name__ == "__main__":
    main()
