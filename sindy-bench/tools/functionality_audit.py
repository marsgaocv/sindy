"""M7 functionality and compatibility audit (docs/plans/M7.md workstream 4).

Joins, for every capability row of research/upstream/capability_rows.jsonl:
  the disposition (also checked against the generated FEATURE_MATRIX.md cell), the package
  tests whose `cap` marker names the row, the compat refusals that cite it, the upstream replay
  outcomes of the tests linked to it, the docs/EXCLUSIONS.md rows that cite it, and checks the
  three sources for discrepancies. Also summarizes the M7 validation of heuristic test links
  (research/upstream/test_link_validation_m7.jsonl). Writes docs/reports/M7_FUNCTIONALITY_AUDIT.md.

    python sindy-bench/tools/functionality_audit.py --replay results/replay/<stamp> \
        --compare-replay results/replay/20261228-022319 \
        --pending research/upstream/m7_audit_pending.md \
        --out docs/reports/M7_FUNCTIONALITY_AUDIT.md
"""
from __future__ import annotations

import argparse
import ast
import collections
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "research" / "upstream"
ID = re.compile(r"\b(?:[A-Z]{3}-(?:\d\d|M\d)|PR-\d\d)\b")
STATUS = {"native-M3": "native", "native-M4": "native", "native-M5": "native",
          "native-M6": "native", "compat-shim": "compat", "benchmark-adapter-only": "adapter-only",
          "omit-with-reason": "excluded (omit-with-reason)", "deferred": "excluded (deferred)"}
EXCLUDED = ("benchmark-adapter-only", "omit-with-reason", "deferred")
OUTCOMES = ["unchanged pass", "adapted pass", "failure", "intentional exclusion",
            "pending implementation", "missing environment", "upstream failure",
            "collection error"]


def jl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def matrix_dispositions():
    """id -> disposition cell of the generated FEATURE_MATRIX tables."""
    out, header = {}, None
    for line in (ROOT / "FEATURE_MATRIX.md").read_text().splitlines():
        if line.startswith("| ID |"):
            header = [c.strip() for c in line.strip("|").split("|")]
            continue
        if header and line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) != len(header) or not ID.fullmatch(cells[0]):
                continue
            col = "Proposed disposition" if "Proposed disposition" in header else "Target"
            out[cells[0]] = cells[header.index(col)]
        elif not line.startswith("|"):
            header = None if not line.strip() == "" else header
    return out


def package_tests():
    """cap id -> sorted test ids (module-level and class test functions)."""
    caps = collections.defaultdict(set)
    for f in sorted((ROOT / "tests").rglob("test_*.py")):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test"):
                for d in node.decorator_list:
                    if isinstance(d, ast.Call) and ast.unparse(d.func) in ("cap", "pytest.mark.cap"):
                        for a in d.args:
                            if isinstance(a, ast.Constant):
                                caps[a.value].add(f"{f.relative_to(ROOT)}::{node.name}")
    return {k: sorted(v) for k, v in caps.items()}


def compat_refusals():
    src = (ROOT / "src" / "sindy" / "compat" / "pysindy.py").read_text()
    out = collections.Counter(re.findall(r'_nyi\("([A-Z]{3}-\d\d)"', src))
    m = re.search(r"_UNAVAILABLE = \{(.*?)\}", src, re.S)
    if m:
        for cap in re.findall(r'"([A-Z]{3}-\d\d)"', m.group(1)):
            out[cap] += 1
    return out


def exclusions_rows():
    rows = []
    for line in (ROOT / "docs" / "EXCLUSIONS.md").read_text().splitlines():
        if line.startswith("| ") and not line.startswith("| ID") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 6:
                rows.append({"ids": ID.findall(cells[0]), "item": cells[1], "kind": cells[2],
                             "evidence": cells[5]})
    return rows


def build(replay):
    rows = jl(UP / "capability_rows.jsonl")
    fm = matrix_dispositions()
    pkg = package_tests()
    refusals = compat_refusals()
    excl = exclusions_rows()
    outcomes = jl(Path(replay) / "outcomes.jsonl")
    inv = {t["id"]: t for t in jl(UP / "tests.jsonl")}
    per_cap = collections.defaultdict(collections.Counter)
    replay_disp = collections.defaultdict(set)
    for o in outcomes:
        for c in o["capability_ids"]:
            per_cap[c][o["replay_outcome"]] += 1
            replay_disp[c].add(o["dispositions"].get(c))
    excl_by_id = collections.defaultdict(list)
    for e in excl:
        for i in e["ids"]:
            excl_by_id[i].append(e)
    table, disc = [], collections.defaultdict(list)
    for r in rows:
        i, d = r["id"], r.get("disposition")
        if r["table"] == "plan-requirement":
            d = r.get("target")
        status = STATUS.get(d, d)
        combos = [e for e in excl_by_id.get(i, []) if e["kind"] in (
            "unsupported combination", "convention difference", "deferred", "not promoted")]
        rc = per_cap.get(i, collections.Counter())
        tests = pkg.get(i, [])
        table.append({"id": i, "table": r["table"], "section": r["section"],
                      "capability": r.get("capability") or r.get("requirement", ""), "disposition": d, "status": status,
                      "package_tests": tests, "compat_refusals": refusals.get(i, 0),
                      "replay": dict(rc), "combos": [f"{e['kind']}: {e['item']}" for e in combos],
                      "in_exclusions": any(e["kind"] in EXCLUDED for e in excl_by_id.get(i, []))})
        # ---- checks
        if fm.get(i) != d:
            disc["D1 FEATURE_MATRIX cell differs from capability_rows"].append(
                f"{i}: matrix {fm.get(i)!r} vs rows {d!r}")
        rd = {x.replace(" (merged)", "") for x in replay_disp.get(i, set()) if x}
        if rd and rd != {d}:
            disc["D2 replay disposition label differs from capability_rows"].append(
                f"{i}: replay {sorted(replay_disp[i])} vs rows {d}")
        if d in EXCLUDED and not table[-1]["in_exclusions"]:
            disc["D3 excluded row missing from docs/EXCLUSIONS.md"].append(i)
        if status in ("native", "compat") and not tests:
            disc["D4 native/compat row without a package test carrying its cap marker"].append(
                f"{i} ({d}): {(r.get('capability') or r.get('requirement', ''))[:90]}")
        if status in ("native", "compat") and rc.get("failure"):
            disc["D5 native/compat row with replay failures (all classified in REPLAY.md)"].append(
                f"{i}: {rc['failure']} failure(s)")
        if d in EXCLUDED and rc.get("unchanged pass"):
            disc["D6 excluded row with upstream tests that pass unchanged"].append(
                f"{i} ({d}): {rc['unchanged pass']} unchanged pass(es) of {sum(rc.values())}")
        if d in EXCLUDED and tests:
            disc["D7 excluded row cited by a package test marker"].append(
                f"{i} ({d}): {', '.join(t.split('::')[1] for t in tests[:3])}")
    totals = collections.Counter(o["replay_outcome"] for o in outcomes)
    cross = collections.defaultdict(collections.Counter)
    for o in outcomes:
        cross[inv[o["id"]]["replay_strategy"]][o["replay_outcome"]] += 1
    return {"table": table, "disc": disc, "totals": totals, "cross": cross,
            "n_outcomes": len(outcomes), "replay": str(replay), "excl": excl}


def link_validation():
    v = jl(UP / "test_link_validation_m7.jsonl")
    links = [(r["id"], c, x) for r in v for c, x in r["links"].items()]
    correct = [x for x in links if x[2]["verdict"] == "correct"]
    amb = [x for x in correct if x[2]["reason"].lower().startswith("ambiguous")]
    wrong = [x for x in links if x[2]["verdict"] == "incorrect"]
    by_cap = collections.Counter(c for _, c, _ in wrong)
    missing = collections.Counter(c for r in v for c in r["missing"])
    return {"tests": len(v), "links": len(links), "correct": len(correct), "ambiguous": len(amb),
            "wrong": len(wrong), "primary_correct": sum(bool(r["primary_correct"]) for r in v),
            "with_primary": sum(r["validated_primary"] is not None for r in v),
            "missing": sum(missing.values()), "wrong_by_cap": by_cap, "missing_by_cap": missing,
            "files": collections.Counter(r["id"].split("::")[0][5:] for r in v)}


def compare_replays(new, old):
    """Sentence comparing two replays' outcomes test by test (computed, not asserted)."""
    if not old:
        return "No earlier replay compared."
    a = {r["id"]: r["replay_outcome"] for r in jl(Path(old) / "outcomes.jsonl")}
    b = {r["id"]: r["replay_outcome"] for r in jl(Path(new) / "outcomes.jsonl")}
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    summ = Path(old) / "summary.json"
    prov = json.loads(summ.read_text()).get("primary", {}).get("provenance", {}) \
        if summ.exists() else {}
    at = prov.get("commit") or "an earlier commit"
    if not diff:
        return (f"The outcomes are identical, test by test, to replay {Path(old).name} "
                f"(at {str(at)[:10]}), so the source changes in between lost no upstream pass.")
    return (f"{len(diff)} outcome(s) differ from replay {Path(old).name}: "
            + ", ".join(diff[:10]) + ("…" if len(diff) > 10 else "") + ".")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def render(b, lv, pending):
    t, w = b["table"], []
    up = [r for r in t if r["table"] == "upstream"]
    pr = [r for r in t if r["table"] == "plan-requirement"]
    sc = collections.Counter(r["status"] for r in up)
    tot = b["totals"]
    w.append("# M7 functionality and compatibility audit")
    w.append("")
    w.append(f"Generated by `sindy-bench/tools/functionality_audit.py` at commit "
             f"`{git('rev-parse', '--short', 'HEAD')}` from `research/upstream/capability_rows.jsonl` "
             "(rendered into FEATURE_MATRIX.md), package test markers (`cap`), the compat layer's "
             f"refusals, docs/EXCLUSIONS.md and the upstream replay `{b['replay']}`. "
             "Narrative sections are written by hand in the tool; counts are computed.")
    w.append("")
    w.append("## 1. Summary")
    w.append("")
    w.append(f"- **{len(up)} upstream capability rows** (PySINDy v2.1.0 plus main-only rows): "
             + ", ".join(f"{k} {v}" for k, v in sorted(sc.items())) + f". Plus {len(pr)} "
             "plan-requirement rows (PR-xx, §2 table B).")
    nat = [r for r in up if r["status"] in ("native", "compat")]
    w.append(f"- Native or compat rows with at least one package test carrying their `cap` marker: "
             f"{sum(bool(r['package_tests']) for r in nat)} of {len(nat)}.")
    w.append("- **Upstream replay at the audit commit:** " + f"{b['n_outcomes']} = " + " + ".join(
        f"{tot.get(k, 0)} {k}" for k in OUTCOMES) + ". " + b["replay_compare"])
    w.append(f"- **Heuristic test→capability links, M7 validation sample:** {lv['tests']} tests, "
             f"{lv['links']} links; precision {lv['correct']}/{lv['links']} = "
             f"{lv['correct'] / lv['links']:.0%} ({lv['ambiguous']} of the correct ones are "
             f"ambiguous; counting them wrong gives {(lv['correct'] - lv['ambiguous']) / lv['links']:.0%}); "
             f"heuristic primary equals the validated primary in {lv['primary_correct']}/{lv['tests']}; "
             f"{lv['missing']} missing links found.")
    nd = sum(len(v) for v in b["disc"].values())
    w.append(f"- **Discrepancies:** {nd} computed findings in {len(b['disc'])} classes (section 5) "
             "plus the hand-checked ones in section 6. None is a package defect; the "
             "actionable ones are documentation drift and link corrections.")
    w.append("")
    w.append("Status vocabulary: `native` (implemented in `sindy`, the milestone in the disposition), "
             "`compat` (provided by `sindy.compat.pysindy` for parity, not a native capability), "
             "`adapter-only` (compared through the pinned PySINDy adapter in `sindy-ref`, never "
             "imported by `src/sindy`), `excluded (omit-with-reason | deferred)` with the reason "
             "in EXCLUSIONS.md, and `unsupported combination` notes attached to a row when a "
             "combination involving it is refused (actionable error naming the capability, C7).")
    w.append("")
    w.append("## 2. Replay reconciliation (671 = ...)")
    w.append("")
    w.append("| inventory replay strategy (M1 plan) | n | " + " | ".join(OUTCOMES) + " |")
    w.append("|---" * (len(OUTCOMES) + 2) + "|")
    for k, c in sorted(b["cross"].items()):
        w.append(f"| {k} | {sum(c.values())} | " + " | ".join(str(c.get(o, 0)) for o in OUTCOMES)
                 + " |")
    w.append(f"| **all** | {b['n_outcomes']} | " + " | ".join(str(tot.get(o, 0)) for o in OUTCOMES)
             + " |")
    w.append("")
    w.append("The 15 failures: 3 compat-layer gap (PDE or weak library inside a composite "
             "library, category b), 9 documented convention differences (list `t` accepted 4, "
             "`max_iter = 0` after construction 3, short Savitzky-Golay windows 2; category c), "
             "3 tests of upstream private helpers (category d). The 22 upstream failures are 14 "
             "upstream skips and 8 failing upstream notebooks; the 17 missing-environment cases "
             "need nbformat, cvxpy, derivative or jax, which the replay environment lacks. Every "
             "failure is listed with its root cause in the replay's REPLAY.md and every "
             "convention difference has an EXCLUSIONS.md row.")
    w.append("")
    w.append("## 3. Capability rows → status and evidence")
    w.append("")
    w.append("Evidence columns: `pkg` = package tests whose `cap` marker names the row (first two "
             "shown); `replay` = upstream tests linked to the row by outcome (P unchanged pass, "
             "F failure, X intentional exclusion, E missing environment, U upstream failure); "
             "`refusals` = compat refusal sites that name the row.")
    w.append("")
    sec = None
    for r in t:
        if r["section"] != sec:
            sec = r["section"]
            w.append(f"### {sec}")
            w.append("")
            w.append("| ID | status | disposition | pkg tests | replay | refusals | notes |")
            w.append("|---|---|---|---|---|---|---|")
        rp = r["replay"]
        rs = " ".join(f"{a}{rp[k]}" for a, k in (("P", "unchanged pass"), ("F", "failure"),
                                                  ("X", "intentional exclusion"),
                                                  ("E", "missing environment"),
                                                  ("U", "upstream failure")) if rp.get(k)) or "-"
        pt = r["package_tests"]
        pts = (f"{len(pt)}: " + "; ".join(f"`{x.split('/')[-1]}`" for x in pt[:2])) if pt else "0"
        notes = "; ".join(r["combos"])[:300]
        if r["in_exclusions"]:
            notes = ("EXCLUSIONS row; " + notes).rstrip("; ")
        w.append(f"| {r['id']} | {r['status']} | {r['disposition']} | {pts} | {rs} | "
                 f"{r['compat_refusals'] or '-'} | {notes.replace('|', '/') or '-'} |")
        nxt = t.index(r) + 1
        if nxt == len(t) or t[nxt]["section"] != sec:
            w.append("")
    w.append("## 4. Validation of heuristic test→capability links (M7 sample)")
    w.append("")
    w.append("Sample: the 219 upstream tests whose links are heuristic only (symbol overlap or "
             "module default; no manual override) and that no earlier validation (M3, M4, M5, "
             "M5c) had read; stratified by test file, seed 20261228, at least 2 per file: "
             f"{lv['tests']} tests ({', '.join(f'{k} {v}' for k, v in sorted(lv['files'].items()))}). "
             "Each test body, its parametrization and fixtures were read against the capability "
             "row text; verdicts and line ranges are in "
             "`research/upstream/test_link_validation_m7.jsonl` (lead spot-checked 3 verdicts "
             "against the source).")
    w.append("")
    w.append(f"- Links: {lv['links']}; correct {lv['correct']} (precision "
             f"{lv['correct'] / lv['links']:.1%}), incorrect {lv['wrong']}. Ambiguous-but-accepted: "
             f"{lv['ambiguous']} (precision {(lv['correct'] - lv['ambiguous']) / lv['links']:.1%} "
             "if they are counted wrong).")
    w.append(f"- Primary capability: heuristic primary = validated primary in "
             f"{lv['primary_correct']} of {lv['tests']} tests ({lv['with_primary']} have a "
             "validated primary; 4 skipped empty stubs exercise nothing).")
    w.append("- Incorrect links by capability: " + ", ".join(
        f"{k} {v}" for k, v in lv["wrong_by_cap"].most_common()) + ". All incorrect links came "
        "from symbol overlap; all 5 module-default links in the sample were correct.")
    w.append("- Missing links found: " + ", ".join(f"{k} {v}" for k, v in
                                                   lv["missing_by_cap"].most_common()) + ".")
    w.append("- Patterns: (1) UTL-01 (AxesArray) matches any `np.reshape`/`np.transpose`/"
             "`np.einsum` call and skipped stubs; (2) every TrappingSR3 test also receives OPT-21 "
             "(local method) and often OPT-22; (3) the heuristic links the parametrized class and "
             "misses the cross-cutting behaviour asserted (OPT-06 unbias rules, OPT-11 verbose, "
             "OPT-02 max_iter, INT-05 not-fitted guard, DIF-11 wrapper).")
    w.append("- Consequence: these tests are almost all `reference-only` or `intentional "
             "exclusion` in the replay, so the wrong links move exclusion attribution between "
             "excluded rows (per-row 'replay: n excluded' counts in EXCLUSIONS.md) but no test "
             "between pass and fail. Overrides for the 26 wrong and 24 missing links are not yet "
             "applied (pending, section 7).")
    w.append("")
    w.append("## 5. Discrepancies found by the cross-checks")
    w.append("")
    expl = {
        "D2 replay disposition label differs from capability_rows":
            "The replay labels rows with the disposition text of its own table (`native-M5 "
            "(merged)` is normalized away); any remaining difference means the replay's "
            "disposition table is out of date.",
        "D4 native/compat row without a package test carrying its cap marker":
            "Evidence for these rows is indirect (replay passes, tests marked with a related "
            "row or a PR row). Each needs a `cap` marker on an existing test or a new fixture "
            "before the freeze claims it (§6.3 'capability-specific fixture before advertising "
            "support').",
        "D5 native/compat row with replay failures (all classified in REPLAY.md)":
            "Every one of these failures is one of the 15 classified failures (section 2): a "
            "test linked to several rows counts under each.",
        "D6 excluded row with upstream tests that pass unchanged":
            "A passing upstream test linked to an excluded row means the link is wrong (the test "
            "exercises another, supported row) or the compat layer provides the behaviour; see "
            "the explanations below the list.",
        "D7 excluded row cited by a package test marker":
            "Package tests that cite an excluded row test its refusal (C7) or its adapter, which "
            "is the intended use.",
    }
    for k in sorted(b["disc"]):
        w.append(f"### {k} ({len(b['disc'][k])})")
        w.append("")
        if k in expl:
            w.append(expl[k])
            w.append("")
        for x in b["disc"][k]:
            w.append(f"- {x}")
        w.append("")
        if k in NOTES:
            w.append(NOTES[k])
            w.append("")
    for k in ("D1 FEATURE_MATRIX cell differs from capability_rows",
              "D2 replay disposition label differs from capability_rows",
              "D3 excluded row missing from docs/EXCLUSIONS.md",
              "D4 native/compat row without a package test carrying its cap marker"):
        if k not in b["disc"]:
            w.append(f"### {k} (0)")
            w.append("")
            w.append("None: the check passed.")
            w.append("")
            if k in NOTES_PASSED:
                w.append(NOTES_PASSED[k])
                w.append("")
    return w


NOTES = {
    "D6 excluded row with upstream tests that pass unchanged":
        "Read test by test: OPT-05 (`copy_X`) -- `test_alternate_parameters[kwargs1]` passes "
        "because compat accepts and ignores `copy_X`, the test asserts the STLSQ fit (OPT-08); "
        "OPT-14 (trimming) -- the 6 passes are parameter-validation tests "
        "(`test_sr3_bad_parameters[params2/3]`, `test_illegal_unbias`), which compat reproduces as "
        "ValueErrors while trimming itself is refused; OPT-18 (inequality constraints) -- "
        "`verbose_cvxpy` is accepted with a warning and the two bad-parameter ValueErrors are "
        "reproduced; INT-05 (optimizers as sklearn regressors, deferred) -- the two "
        "`test_not_fitted` cases only need the not-fitted guard. In all four cases the excluded "
        "behaviour is not exercised: the disposition stands and the replay correctly counts the "
        "tests as passes of their other linked rows. (OPT-29, listed here in the first audit, "
        "was relabelled `compat-shim` at the M7 freeze, D-0031, and is no longer excluded.)",
}

# notes printed under a check that passed (what closed an earlier finding)
NOTES_PASSED = {
    "D3 excluded row missing from docs/EXCLUSIONS.md":
        "The first audit (31070d89) found PR-31 (general missing-data inference, deferred) "
        "missing; EXCLUSIONS.md now has a PR-31 row (re-rendered by exclusions_table.py, M7 "
        "review M7-R4).",
    "D4 native/compat row without a package test carrying its cap marker":
        "The first audit found INT-03 (`GridSearchCV` / `TimeSeriesSplit` over compat `SINDy`) "
        "without evidence. `tests/sindy/test_int03_gridsearch.py` now runs a real scikit-learn "
        "GridSearchCV with TimeSeriesSplit over compat `SINDy` (in the sindy-replay environment "
        "when sindy-dev lacks scikit-learn): finite scores for every candidate, the right "
        "best parameters, `best_estimator_` equal to a direct fit, and the documented NaN scores "
        "for a scalar `t` (M7-R10). Three rows are covered more thinly than their wording (M7 "
        "review M7-R20): OPT-16 -- the objective history is tested (`status.objective`), but the "
        "relaxed iterate (`coef_full_`) is exposed neither natively nor by compat; INT-10 -- "
        "native has no optional extras, and the refusal of a cvxpy feature is now marked "
        "(`test_inequality_constraints_name_the_adapter`); there is still no missing-extra error "
        "to test, because no extras are declared (C9); MOD-09 -- `test_not_fitted_errors` now "
        "also covers `forecast`, `rhs`, `rollout_error`, `score`, `summary` and compat "
        "`simulate`/`predict`/`coefficients`.",
}


HAND = """## 6. Discrepancies checked by hand (documentation drift)

Re-checked at the regeneration after the M7 freeze (review M7-R4). The first audit (31070d89)
listed five items; their state now:

1. **FEATURE_MATRIX.md outside its generated tables.** The generated tables and section 16 counts
   agree with `capability_rows.jsonl` (check D1), including OPT-29 `compat-shim`, which the freeze
   commit changed in the rows without re-rendering (now re-rendered; §18 changelog entry
   "M7 regeneration"). The preamble points to this audit for implementation status, and the
   section 16 sentence "coverage of implementation is 0" is now dated to FM-v1. Still open: the
   footer keeps the M1 text below the M4 and M5 status notes (kept as history), and
   `research/upstream/capabilities.jsonl` still carries `implementation_status: pending`
   placeholders (ACCOUNTING.md says so).
2. **docs/EXCLUSIONS.md** is now byte-for-byte the output of
   `sindy-bench/tools/exclusions_table.py` (default `--replay results/replay/20261228-022319`,
   whose outcomes equal the audit replay's); the EXTRA rows cite the same stamp. OPT-29 left the
   matrix-derived rows (68 instead of 69) and is listed among the extra rows as
   `compat-shim (not native)`; PR-31 has its row.
3. **ACCOUNTING.md dispositions:** compatibility adapter 6, benchmark-only 33 since the OPT-29
   relabel (M1: 5 and 34); native 97, deferred 3, omitted 32 unchanged. OPT-29 is the only row
   that changed class after M1.
4. **CONTRACTS-v0.md wording:** settled by the v0.5 amendments (D-0031), see
   docs/contracts/CONTRACT_TESTS.md.
5. **Replay provenance:** the audit replay runs at the audit's input commit, after the M7-R5
   change of the ConstrainedSR3 blow-up check; its outcomes are compared test by test with the
   first audit's replay in section 1.
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pending", required=True, help="markdown file with the pending section")
    ap.add_argument("--compare-replay", default=None,
                    help="earlier replay to compare outcomes with, test by test")
    a = ap.parse_args(argv)
    b = build(a.replay)
    b["replay_compare"] = compare_replays(a.replay, a.compare_replay)
    lv = link_validation()
    w = render(b, lv, None)
    text = "\n".join(w) + "\n" + HAND + "\n" + Path(a.pending).read_text()
    Path(a.out).write_text(text)
    print(f"wrote {a.out}; discrepancy classes: " + ", ".join(
        f"{k.split()[0]}={len(v)}" for k, v in sorted(b["disc"].items())))


if __name__ == "__main__":
    main()
