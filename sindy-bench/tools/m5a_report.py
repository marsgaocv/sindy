"""M5a report: tables and the preregistered promotion rule (research/m5/M5A_PROTOCOL.md §7)
from the verified case records of runs of m5a-batched-v1 (and m5a-tb-v1).

Usage: python sindy-bench/tools/m5a_report.py RUN_ID [TB_RUN_ID [REP_RUN_ID]] > summary on stdout;
(REP_RUN_ID: the informative m5a-timing-rep-v1 replication, reported, never used by the rule);
writes results/reports/m5a_batched.json (machine-readable, every number in the .md comes from
it). The .md narrative is written by hand from this output.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import runs  # noqa: E402

SLOC_LIMIT, P2_MED, P2_MIN, P2_REG = 150, 1.5, 1.3, 1 / 1.05


def load(run_id):
    rdir = runs.find_run(run_id)
    res = runs.results(rdir)
    cfg = runs.load_config(rdir)
    return cfg, {r["case"]["grid"]["cell"]: r for r in res}, len(runs.expand_cases(cfg["protocol"]))


def timing_row(e):
    t, o = e["e2e"], e["optimizer_only"]
    return {"cls": e["cell"]["cls"], "B": e["cell"]["B"],
            "loop_median_s": t["loop_s"]["median"], "loop_iqr_s": t["loop_s"]["iqr"],
            "batched_median_s": t["batched_s"]["median"], "batched_iqr_s": t["batched_s"]["iqr"],
            "pair_ratio_median": t["pair_ratio"]["median"], "pair_ratio_min": t["pair_ratio"]["min"],
            "pair_ratio_max": t["pair_ratio"]["max"], "pair_ratio_iqr": t["pair_ratio"]["iqr"],
            "ratio_of_medians": t["ratio_of_medians"],
            "opt_pair_ratio_median": o["pair_ratio"]["median"],
            "opt_pair_ratio_min": o["pair_ratio"]["min"],
            "opt_loop_median_s": o["loop_s"]["median"], "opt_batched_median_s": o["batched_s"]["median"]}


def main():
    cfg, cells, n_expected = load(sys.argv[1])
    tb = load(sys.argv[2]) if len(sys.argv) > 2 else None
    out = {"run_id": cfg["run_id"], "protocol_sha256": cfg["protocol_sha256"],
           "code": cfg["code"], "env": cfg["env"], "n_cases_expected": n_expected,
           "n_cases_completed": sum(r["status"] == "completed" for r in cells.values()),
           "timing": {}, "equivalence": {}, "memory": {}}
    if tb:
        out["tb_run_id"] = tb[0]["run_id"]
        out["tb_protocol_sha256"] = tb[0]["protocol_sha256"]
    mism = 0
    for name, r in sorted(cells.items()):
        m, e = r.get("metrics", {}), r.get("extra", {})
        if r["status"] != "completed":
            out["equivalence"][name] = {"status": r["status"], "failure": r.get("failure_reason")}
            mism += 1
            continue
        mism += m.get("mismatches", 0)
        if name.startswith("t_"):
            cls, B = e["cell"]["cls"], e["cell"]["B"]
            out["timing"][f"{cls}/B{B}"] = timing_row(e)
            mem = e["memory"]
            out["memory"][f"{cls}/B{B}"] = {
                p: {"tracemalloc_peak_mb": mem[p]["tracemalloc_peak_b"] / 2 ** 20,
                    "child_peak_rss_mb": mem[p]["rss_peak_kb"] / 1024,
                    "child_rss_peak_before_fit_mb": mem[p]["rss_before_kb"] / 1024,
                    "fit_raised_peak_mb": mem[p]["rss_increase_kb"] / 1024}
                for p in ("loop", "batched")}
            out["equivalence"][name] = {**e["equivalence"], "mismatches": m["mismatches"],
                                        "kinds": e["kinds"]}
        else:
            keep = {k: v for k, v in e.items() if k not in ("achieved", "cell", "code")}
            out["equivalence"][name] = {"metrics": m, **keep}
    if tb:
        for name, r in tb[1].items():
            mism += r.get("metrics", {}).get("mismatches", 0) if r["status"] == "completed" else 1
            out["equivalence"][f"tb_run:{name}"] = {"status": r["status"], "metrics": r.get("metrics"),
                                                    **{k: v for k, v in r.get("extra", {}).items()
                                                       if k not in ("achieved", "cell", "code")}}
    if len(sys.argv) > 3:
        rc, rcells, rn = load(sys.argv[3])
        out["replication"] = {"run_id": rc["run_id"], "protocol_sha256": rc["protocol_sha256"],
                              "code": rc["code"], "n_cases_expected": rn, "timing": {},
                              "mismatches": sum(r.get("metrics", {}).get("mismatches", 0)
                                                for r in rcells.values()),
                              "n_cases_completed": sum(r["status"] == "completed"
                                                       for r in rcells.values())}
        for r in rcells.values():
            e = r["extra"]
            out["replication"]["timing"][f"{e['cell']['cls']}/B{e['cell']['B']}"] = timing_row(e)
    # promotion rule
    tim = out["timing"]
    p2 = []
    for key, v in tim.items():
        if v["B"] in (128, 1024):
            ok = v["pair_ratio_median"] >= P2_MED and v["pair_ratio_min"] >= P2_MIN
        else:
            ok = v["pair_ratio_median"] >= P2_REG
        p2.append({"cell": key, "ok": ok, "median": v["pair_ratio_median"], "min": v["pair_ratio_min"]})
    mem1024 = [out["memory"][k] for k in out["memory"] if k.endswith("B1024")]
    h3 = all(m["batched"]["tracemalloc_peak_mb"] <= 2 * m["loop"]["tracemalloc_peak_mb"] and
             m["batched"]["child_peak_rss_mb"] <= 2 * m["loop"]["child_peak_rss_mb"] for m in mem1024)
    out["rule"] = {
        "P1_numerical": {"ok": mism == 0 and out["n_cases_completed"] == n_expected,
                         "mismatches_total": mism},
        "P2_gain": {"ok": all(c["ok"] for c in p2), "cells": p2,
                    "failing": [c["cell"] for c in p2 if not c["ok"]]},
        "P3_cost": {"memory_ok": h3, "sloc_limit": SLOC_LIMIT,
                    "note": "SLOC counted separately (sindy-bench/tools/code_counts.py)"}}
    path = ROOT / "results/reports/m5a_batched.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({"rule": out["rule"], "timing": tim}, indent=1, default=float))


if __name__ == "__main__":
    main()
