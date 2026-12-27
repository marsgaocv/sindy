"""Build registry.jsonl and BUGS.md from meta/BUG-*.json and results.jsonl.

meta/*.json holds the hand-written fields of each bug; results.jsonl (written by run_all.sh)
holds the per-version outcomes. status and affected_versions are derived here, so the two
files cannot disagree. Run: python build_registry.py
"""
import collections
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
VERSIONS = ["v2.1.0", "main@c4421fc", "v2.0.0"]
MAP = {"REPRODUCED": "REPRODUCED", "NOT_REPRODUCED": "NOT_REPRODUCED",
       "NOT_APPLICABLE": "NOT_APPLICABLE", "UNTESTED": "untested"}
FIELDS = ["id", "title", "capability_ids", "source_finding", "upstream_location",
          "classification", "severity", "minimal_reproducer", "expected_independent",
          "observed", "affected_versions", "scientific_impact", "upstream_issue", "status",
          "regression_test", "verified_by", "verification", "m3_scope", "notes"]
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REGRESSION_FILE = "tests/sindy/test_upstream_regressions.py"


def regression_map():
    """BUG id -> 'file::test' (or 'n/a: reason') from the package regression-test module."""
    import ast
    tree = ast.parse(open(os.path.join(ROOT, REGRESSION_FILE)).read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for d in node.decorator_list:
                if (isinstance(d, ast.Call) and getattr(d.func, "id", "") == "_tested"):
                    out[d.args[0].value] = f"{REGRESSION_FILE}::{node.name}"
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "NOT_APPLICABLE":
            for k, v in zip(node.value.keys, node.value.values):
                out.setdefault(k.value, f"n/a: {v.value}")
    return out


def verification_map():
    path = os.path.join(HERE, "verification.jsonl")
    if not os.path.exists(path):
        return {}
    return {r["id"]: r for r in map(json.loads, open(path))}


def load():
    metas = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, "meta", "BUG-*.json")))]
    res = collections.defaultdict(dict)
    for line in open(os.path.join(HERE, "results.jsonl")):
        r = json.loads(line)
        res[r["bug_id"]][r["version"]] = r
    return metas, res


def derive(meta, res, reg=None, ver=None):
    av = {v: MAP[res[v]["result"]] if v in res else "untested" for v in VERSIONS}
    reproduced = av["v2.1.0"] == "REPRODUCED" or av["main@c4421fc"] == "REPRODUCED"
    if meta.get("hypothesis"):
        status = "hypothesis"
    elif reproduced:
        status = "confirmed"
    else:
        status = "not-reproduced"
    v = (ver or {}).get(meta["id"])
    if v and v["verdict"] == "disputed":
        status = "disputed"
    rec = dict(meta)
    rec.update(affected_versions=av, status=status,
               regression_test=(reg or {}).get(meta["id"], "pending"),
               verified_by=["registry-agent"] + ([v["verifier"]] if v else []),
               verification=({"verdict": v["verdict"], "corrections": v.get("corrections", ""),
                              "severity_assessment": v.get("severity_assessment", ""),
                              "check": "verify/V-" + meta["id"] + ".py"} if v else None))
    rec.pop("hypothesis", None)
    return {k: rec.get(k, "") for k in FIELDS}


def md_escape(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def main():
    metas, res = load()
    reg, ver = regression_map(), verification_map()
    recs = [derive(m, res.get(m["id"], {}), reg, ver) for m in metas]
    with open(os.path.join(HERE, "registry.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    head = open(os.path.join(HERE, "templates", "header.md")).read()
    tail = open(os.path.join(HERE, "templates", "footer.md")).read()
    by_status = collections.Counter(r["status"] for r in recs)
    by_sev = collections.Counter((r["status"], r["severity"]) for r in recs)
    out = [head.rstrip(), ""]
    out.append("## Summary counts (generated)")
    out.append("")
    out.append(f"{len(recs)} entries: " + ", ".join(f"{k} {v}" for k, v in sorted(by_status.items())) + ".")
    out.append("")
    sevs = ["silent-wrong-result", "crash", "misleading-warning-or-doc", "robustness"]
    out.append("| status | " + " | ".join(sevs) + " | total |")
    out.append("|---|" + "---|" * (len(sevs) + 1))
    for st in sorted(by_status):
        row = [str(by_sev[(st, s)]) for s in sevs]
        out.append(f"| {st} | " + " | ".join(row) + f" | {by_status[st]} |")
    per_ver = collections.Counter((v, r["affected_versions"][v]) for r in recs for v in VERSIONS)
    out.append("")
    out.append("| version | REPRODUCED | NOT_REPRODUCED | NOT_APPLICABLE | untested |")
    out.append("|---|---|---|---|---|")
    for v in VERSIONS:
        out.append(f"| {v} | " + " | ".join(str(per_ver[(v, k)]) for k in
                   ["REPRODUCED", "NOT_REPRODUCED", "NOT_APPLICABLE", "untested"]) + " |")
    out.append("")
    out.append("## Registry table (generated)")
    out.append("")
    out.append("M3 = touches a capability that the M3 package implements (SINDy fit/predict/score/simulate "
               "including the odeint path, equations, complexity; FiniteDifference; SmoothedFiniteDifference; "
               "Polynomial/Fourier/Custom/Concat libraries; STLSQ; SR3; normalize_columns; unbias; prox "
               "operators; WrappedOptimizer/Lasso). Version columns: R = REPRODUCED, NR = NOT_REPRODUCED, "
               "NA = NOT_APPLICABLE (API absent), u = untested.")
    out.append("")
    out.append("| id | M3 | title | severity | classification | v2.1.0 | main | v2.0.0 | status |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    ab = {"REPRODUCED": "R", "NOT_REPRODUCED": "NR", "NOT_APPLICABLE": "NA", "untested": "u"}
    for r in recs:
        av = r["affected_versions"]
        out.append(f"| [{r['id']}](#{r['id'].lower()}) | {'yes' if r['m3_scope'] else ''} | "
                   f"{md_escape(r['title'])} | {r['severity']} | {r['classification']} | "
                   + " | ".join(ab[av[v]] for v in VERSIONS) + f" | {r['status']} |")
    out.append("")
    out.append("## Entries (generated from meta/ and results.jsonl)")
    for r in recs:
        out.append("")
        out.append(f"### {r['id']}")
        out.append("")
        out.append(f"**{r['title']}**")
        out.append("")
        av = ", ".join(f"{v}: {r['affected_versions'][v]}" for v in VERSIONS)
        rows = [
            ("status", r["status"]),
            ("capability_ids", ", ".join(r["capability_ids"])),
            ("source_finding", ", ".join(r["source_finding"])),
            ("upstream_location", r["upstream_location"]),
            ("classification", r["classification"]),
            ("severity", r["severity"]),
            ("minimal_reproducer", f"`{r['minimal_reproducer']}`"),
            ("expected_independent", r["expected_independent"]),
            ("observed", r["observed"]),
            ("affected_versions", av),
            ("scientific_impact", r["scientific_impact"]),
            ("upstream_issue", r["upstream_issue"]),
            ("regression_test", r["regression_test"]),
            ("verified_by", ", ".join(r["verified_by"])),
        ]
        if r.get("notes"):
            rows.append(("notes", r["notes"]))
        for k, v in rows:
            out.append(f"- **{k}**: {v}")
    out.append("")
    out.append(tail.rstrip())
    out.append("")
    open(os.path.join(HERE, "BUGS.md"), "w").write("\n".join(out))
    print(f"wrote {len(recs)} records;", dict(by_status))


if __name__ == "__main__":
    main()
