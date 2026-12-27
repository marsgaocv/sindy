"""S6 report: m4-differential-v1, candidate vs PySINDy 2.1.0 (parity classes, timings, accuracy).

Usage: python sindy-bench/tools/m4_differential_report.py REF_RUN CAND_RUN DIFF_DIR
Writes results/reports/m4_differential.md and .json.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def results(run):
    out = {}
    for f in (ROOT / "results/runs" / run / "cases").glob("*.json"):
        res = json.loads(f.read_text())
        out[res["case"]["case_id"]] = res
    return out


def main(ref, cand, diffdir):
    R, C = results(ref), results(cand)
    rows = []
    for cid in sorted(R):
        r, c = R[cid], C[cid]
        preset = cid.split("preset=")[1].split("/")[0]
        rt, ct = r["timings"]["fit_s_median"], c["timings"]["fit_s_median"]
        rows.append({"case": cid, "preset": preset, "system": cid.split("/")[0],
                     "fit_ref_s": rt, "fit_cand_s": ct, "fit_speedup": rt / ct,
                     "sim_ref_s": r["timings"].get("simulate_s"), "sim_cand_s": c["timings"].get("simulate_s"),
                     "exact_ref": r["metrics"].get("exact_recovery"), "exact_cand": c["metrics"].get("exact_recovery"),
                     "coef_err_ref": r["metrics"].get("coef_rel_error"), "coef_err_cand": c["metrics"].get("coef_rel_error"),
                     "rss_ref": r.get("resources", {}).get("peak_rss_mb"), "rss_cand": c.get("resources", {}).get("peak_rss_mb")})
    by = collections.defaultdict(list)
    for x in rows:
        by[x["preset"]].append(x)
    L = ["# M4 differential comparison (S6): candidate vs PySINDy 2.1.0", "",
         f"Protocol `experiments/m4-differential-v1.yaml` (frozen). Reference run `{ref}`, candidate run "
         f"`{cand}`, paired diff `{diffdir}`. Generator: `sindy-bench/tools/m4_differential_report.py`.", "",
         "| preset | cases | median fit speedup (ref/cand) | range | exact recovery ref | exact recovery cand | median coef rel err ref | cand |",
         "|---|---|---|---|---|---|---|---|"]
    for p, xs in by.items():
        sp = [x["fit_speedup"] for x in xs]
        L.append(f"| {p} | {len(xs)} | {np.median(sp):.2f} | {min(sp):.2f}–{max(sp):.2f} | "
                 f"{np.mean([x['exact_ref'] or 0 for x in xs]):.2f} | {np.mean([x['exact_cand'] or 0 for x in xs]):.2f} | "
                 f"{np.median([x['coef_err_ref'] for x in xs]):.2e} | {np.median([x['coef_err_cand'] for x in xs]):.2e} |")
    (ROOT / "results/reports/m4_differential.json").write_text(json.dumps(rows, indent=1))
    (ROOT / "results/reports/m4_differential_table.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:4])
