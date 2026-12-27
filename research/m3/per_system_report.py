"""Per-system performance and accuracy, candidate vs reference, from two runs of one protocol.

Usage: python research/m3/per_system_report.py REF_RUN CAND_RUN [--out PREFIX]
Writes PREFIX.json and PREFIX.md (default results/reports/m3_per_system).  Per system and per
preset: median fit time (each side, ratio), exact-recovery rate, median coefficient relative
error, median forecast NRMSE at h=1, forecast failure rate.  Paired by case_id; only cases
completed on both sides.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KEYS = ("exact_recovery", "coef_rel_error", "forecast_nrmse_h1", "forecast_failure_rate")


def load(run):
    out = {}
    for f in (ROOT / "results/runs" / run / "cases").glob("*.json"):
        d = json.loads(f.read_text())
        if d["status"] == "completed":
            out[d["case"]["case_id"]] = d
    return out


def agg(pairs):
    fr = np.array([p[0]["timings"]["fit_s_median"] for p in pairs])
    fc = np.array([p[1]["timings"]["fit_s_median"] for p in pairs])
    row = {"n": len(pairs), "fit_ms_ref": 1e3 * float(np.median(fr)), "fit_ms_cand": 1e3 * float(np.median(fc)),
           "fit_speedup_median": float(np.median(fr / fc))}
    for k in KEYS:
        for side, i in (("ref", 0), ("cand", 1)):
            v = [p[i]["metrics"].get(k) for p in pairs]
            v = [x for x in v if x is not None and np.isfinite(x)]
            row[f"{k}_{side}"] = float(np.median(v) if "error" in k or "nrmse" in k else np.mean(v)) if v else None
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("--out", default=str(ROOT / "results/reports/m3_per_system"))
    a = ap.parse_args()
    ref, cand = load(a.ref), load(a.cand)
    by_sys, by_preset = collections.defaultdict(list), collections.defaultdict(list)
    for cid in sorted(set(ref) & set(cand)):
        c = ref[cid]["case"]
        by_sys[c["system"]].append((ref[cid], cand[cid]))
        by_preset[c["grid"]["preset"]].append((ref[cid], cand[cid]))
    out = {"ref_run": a.ref, "cand_run": a.cand, "paired_cases": sum(len(v) for v in by_sys.values()),
           "unpaired": sorted(set(ref) ^ set(cand)),
           "by_system": {k: agg(v) for k, v in by_sys.items()},
           "by_preset": {k: agg(v) for k, v in by_preset.items()},
           "all": agg([p for v in by_sys.values() for p in v])}
    Path(a.out + ".json").write_text(json.dumps(out, indent=1))

    def f(x, p=3):
        return "—" if x is None else (f"{x:.{p}g}")
    lines = [f"# Per-system comparison: `{a.ref}` (reference) vs `{a.cand}` (candidate)", "",
             f"Paired cases: {out['paired_cases']}; unpaired: {len(out['unpaired'])}. Fit time is the median of "
             "per-case medians (5 repeats after 1 warm-up, 1 thread); speedup is the median of per-case ratios "
             "ref/cand. Recovery is the mean exact-recovery rate; errors are medians.", ""]
    hdr = ("| {} | n | fit ms ref | fit ms cand | speedup | exact rec ref | exact rec cand | coef err ref | "
           "coef err cand | fc NRMSE h1 ref | fc NRMSE h1 cand | fc fail ref | fc fail cand |")
    for title, tab in (("system", out["by_system"]), ("preset", out["by_preset"]), ("all", {"all": out["all"]})):
        lines += [hdr.format(title), "|" + "---|" * 13]
        for k, r in tab.items():
            lines.append(f"| {k} | {r['n']} | {f(r['fit_ms_ref'])} | {f(r['fit_ms_cand'])} | {f(r['fit_speedup_median'])} | "
                         f"{f(r['exact_recovery_ref'])} | {f(r['exact_recovery_cand'])} | {f(r['coef_rel_error_ref'])} | "
                         f"{f(r['coef_rel_error_cand'])} | {f(r['forecast_nrmse_h1_ref'])} | {f(r['forecast_nrmse_h1_cand'])} | "
                         f"{f(r['forecast_failure_rate_ref'])} | {f(r['forecast_failure_rate_cand'])} |")
        lines.append("")
    Path(a.out + ".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
