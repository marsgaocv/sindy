"""Render the table of docs/EXCLUSIONS.md from its sources (no hand-maintained row text):

* FEATURE_MATRIX.md rows whose disposition is benchmark-adapter-only, omit-with-reason or
  deferred (capability, disposition and rationale verbatim; the open-question decision that
  governs the row, D-0014 / D-0020; the number of upstream replay tests excluded under it);
* documented unsupported combinations and convention differences that have no row of their own
  (docs/pde.md "Unsupported combinations", the replay's remaining failures), cited below.

    python sindy-bench/tools/exclusions_table.py [--replay results/replay/<stamp>] > table.md
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXCLUDED = ("benchmark-adapter-only", "omit-with-reason", "deferred")
ADAPTER = "PySINDy reference adapter `sindy-bench/adapters/pysindy_ref.py` (sindy-ref env)"
REPLACEMENT = {"benchmark-adapter-only": ADAPTER,
               "deferred": "actionable error; revisit when a registered workload needs it",
               "omit-with-reason": "as stated in the reason"}
OVERRIDE = {   # rows whose replacement changed after the matrix row was written
    "OPT-29": "compat `WrappedOptimizer` fits any `fit`/`coef_` regressor per target, and a raw "
              "regressor passed to `SINDy` jointly (M6d); not native",
}
# (ID or "—", item, kind, reason, replacement, evidence): items without a FEATURE_MATRIX row
EXTRA = [
    ("PDE-01, PDE-08 with LIB-05", "PDE or weak library inside a composite library "
     "(GeneralizedLibrary, +, *, Concat, Tensored) and in DiscreteSINDy", "unsupported combination",
     "the native field path takes a single PDE library; a composite field library is a new "
     "design (strong and weak terms on one grid), not a thin mapping",
     "one `PDELibrary`/`WeakPDELibrary` with `function_library=` for the pointwise terms",
     "docs/pde.md; replay 20261227-222855: 3 failures, category (b)"),
    ("—", "forecasting a PDE model (`forecast`, `rhs`, `rollout_error`; method of lines)",
     "unsupported combination", "not implemented; field-derivative predictions only",
     "`NotImplementedError`", "docs/pde.md"),
    ("PR-17 (fields)", "`sindy.save` of a model fitted on fields", "unsupported combination",
     "not implemented for field models", "`NotImplementedError`", "docs/pde.md"),
    ("LIB-17 (fields)", "controls (`u=`, compat `ParameterizedLibrary`) with fields",
     "unsupported combination", "not implemented for fields", "`NotImplementedError`",
     "docs/pde.md; FEATURE_MATRIX status note (M5)"),
    ("—", "`sample_weight=` with fields", "unsupported combination", "not implemented for fields",
     "`NotImplementedError`", "docs/pde.md"),
    ("—", "curvilinear or non-rectilinear grids; different spatial grids per trajectory; missing "
     "or NaN field values; complex fields", "unsupported combination",
     "rectilinear 1-D coordinates per axis, one shared grid, finite real data",
     "`ValueError` / `TypeError`", "docs/pde.md"),
    ("—", "weak windows wrapping around a periodic boundary", "unsupported combination",
     "windows stay inside the grid", "no error (documented)", "docs/pde.md"),
    ("IMP-04, IMP-05", "implicit PDE terms (temporal derivatives in the library)",
     "unsupported combination", "follows the SINDy-PI decision", ADAPTER, "docs/pde.md; D-0020"),
    ("PR-02 with SR3/Lasso", "`mode=\"shared_support\"` with an optimizer without `fit_group`",
     "unsupported combination", "the optimizer has no group fit (`fit_group`)",
     "`NotImplementedError`", "docs/pde.md"),
    ("DAT-03", "a Python list of sample times for one trajectory", "convention difference",
     "accepted as an array of times (upstream raises, CA-5.8)", "—",
     "compat docstring; replay 20261227-222855: 4 failures, category (c)"),
    ("OPT-02", "`max_iter = 0` assigned after construction", "convention difference",
     "rejected with ValueError (upstream validates only in the constructor, OP-B-7)", "—",
     "compat docstring; replay: 3 failures, category (c)"),
    ("DIF-13", "Savitzky-Golay windows with fewer than order + 1 points", "convention difference",
     "refused (upstream fits an underdetermined local polynomial; M4 CI-6)", "widen left/right",
     "compat docstring; replay: 2 failures, category (c)"),
    ("UTL-05", "upstream private helpers used by tests (`PolynomialLibrary._combinations`, "
     "`optimizers.base._normalize_features`)", "convention difference",
     "private upstream internals are not reproduced", "native behaviour tested in tests/sindy",
     "replay: 3 failures, category (d)"),
    ("—", "batched M5 STLSQ kernel", "not promoted", "no class passes P2 in the replication "
     "(end-to-end 0.69-1.65x at B >= 128)", "the per-trajectory path", "D-0022, D-0024 (3), D-0026"),
    ("—", "Torch backend", "deferred", "user decision", "NumPy/SciPy float64 core", "D-0026"),
]


def rows_from_matrix():
    out = []
    for line in (ROOT / "FEATURE_MATRIX.md").read_text().splitlines():
        if not re.match(r"^\| [A-Z]+-[A-Z0-9]+ \|", line):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 9 and c[6] in EXCLUDED:
            out.append(c)
    return out


def decision(cid: str) -> str:
    fam, num = cid.split("-", 1)
    if num.startswith("M"):
        return "Q-02 (main-only, secondary scope)"
    n = int(re.sub(r"\D", "", num) or 0)
    table = {("IMP", None): "Q-05; D-0020", ("OPT", 23): "Q-07", ("OPT", 24): "Q-07",
             ("OPT", 30): "Q-07", ("OPT", 31): "Q-07", ("OPT", 18): "Q-09",
             ("LIB", 9): "Q-11", ("LIB", 10): "Q-11", ("INT", 12): "Q-03", ("INT", 2): "Q-04",
             ("INT", 5): "Q-04", ("INT", 14): "Q-04", ("UTL", 19): "Q-14"}
    if fam == "IMP":
        return table[("IMP", None)]
    if fam == "OPT" and n in (19, 20, 21, 22, 25, 26):
        return "Q-10"
    if fam == "DIF" and n in (11, 14, 15, 16, 17):
        return "Q-06"
    return table.get((fam, n), "")


def replay_counts(run: Path):
    rep = collections.Counter()
    for r in map(json.loads, (run / "outcomes.jsonl").open()):
        if r["replay_outcome"] == "intentional exclusion":
            for cap, d in r["dispositions"].items():
                if d in EXCLUDED:
                    rep[cap] += 1
    return rep


def esc(s: str) -> str:
    return s.replace("|", "\\|")


def render(run: Path) -> str:
    rep = replay_counts(run)
    lines = ["| ID | capability or combination | disposition | reason | replacement / adapter "
             "| evidence |", "|---|---|---|---|---|---|"]
    for c in rows_from_matrix():
        cap = c[1] if len(c[1]) <= 110 else c[1][:107].rsplit(" ", 1)[0] + " …"
        ev = ["FEATURE_MATRIX"] + ([decision(c[0])] if decision(c[0]) else []) + \
             ([f"replay: {rep[c[0]]} excluded"] if rep[c[0]] else [])
        lines.append(f"| {c[0]} | {esc(cap)} | {c[6]} | {esc(c[8])} | "
                     f"{esc(OVERRIDE.get(c[0], REPLACEMENT[c[6]]))} | {'; '.join(ev)} |")
    for row in EXTRA:
        lines.append("| " + " | ".join(esc(x) for x in row) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replay", default=str(ROOT / "results/replay/20261227-222855"))
    print(render(Path(ap.parse_args().replay)))
