"""M6c pilot analysis (preregistration research/m6/M6C_PROTOCOL.md §6).

Usage: python sindy-bench/tools/m6c_analysis.py RUN_DIR [--out PREFIX]
Writes PREFIX.json and PREFIX.md (default results/reports/m6c_pilot).

Statistical unit: the seed. Cells: system × view × noise. Primary contrasts pooled over the
full-observation cells (cell-stratified bootstrap over seeds, two-sided sign-flip p-values,
Holm over the four primary contrasts). Failed arms are charged score 10 (the cap) and F1 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q08_analysis import Clusters, boot_ci, ew_mean, holm, signflip_p  # noqa: E402

CAP = 10.0
PRIMARY = [  # (id, metric, a, b, description): estimate = mean(a - b)
    ("P1", "score", "SD", "SF", "forecast score, discovery-selected minus forecasting-selected"),
    ("P2", "support_f1", "SD", "SF", "support F1, discovery-selected minus forecasting-selected"),
    ("P3a", "support_f1", "SD", "D0", "support F1, discovery-selected minus default"),
    ("P3b", "score", "D0", "SF", "forecast score, default minus forecasting-selected"),
]
FAIL = {"score": CAP, "support_f1": 0.0, "exact_recovery": 0.0, "vpt_mean": 0.0,
        "failure_rate": 1.0}
STATE_ARMS = ["D0", "SD", "SF", "DF", "B0", "B1"]
HIST_ARMS = ["H0", "HT", "DF", "B0", "B1"]
CTX_ARMS = ["CX0", "CXT", "CB0", "CB1"]


def load(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    cases = {c["task_key"]: c for c in cfg["cases"]}
    rows = []
    for f in sorted((run / "cases").glob("*.json")):
        d = json.loads(f.read_text())
        c = cases[d["task_key"]]
        r = {"task_key": d["task_key"], "system_name": c["system"], "seed": c["seed"],
             "view": c["grid"]["preset"], "noise": c["grid"]["system.noise"],
             "status": d["status"], "reason": d.get("failure_reason"),
             "m": (d.get("metrics") or {}).get("m6c"), "timings": d.get("timings", {})}
        r["cell"] = f"{r['system_name']}/{r['view']}/{r['noise']:g}"
        r["system"] = r["cell"]                      # stratum for q08_analysis.Clusters
        rows.append(r)
    return cfg, rows


def val(r, arm, metric):
    """Metric of an arm, failures charged (FAIL); None if not applicable."""
    m = r["m"]
    if r["status"] != "completed" or m is None:
        return FAIL.get(metric)
    a = m["arms"].get(arm)
    if a is None:
        return None
    if a.get("error"):
        return FAIL.get(metric)
    v = a.get(metric)
    return FAIL.get(metric) if v is None and metric in ("score",) else v


def pool_val(r, i, metric):
    cand = r["m"]["pool"]["candidates"][i]
    v = cand.get(metric)
    return FAIL.get(metric) if v is None else v


def _cells(rows, view=None):
    return sorted({r["cell"] for r in rows if view is None or r["view"] == view})


def _seeds(rows):
    return sorted({r["seed"] for r in rows})


def contrast(rows, cells, seeds, metric, a, b, rng):
    def diff(r):
        va, vb = val(r, a, metric), val(r, b, metric)
        return None if va is None or vb is None else float(va) - float(vb)
    t = Clusters.table(rows, diff, cells, seeds, subset=lambda r: r["cell"] in cells)
    return {"estimate": ew_mean(t), "ci95": boot_ci(t, rng), "p": signflip_p(t, rng),
            "n_cells": len(cells), "n_seeds": len(seeds)}


def per_cell(rows, cell, arms, rng):
    rs = [r for r in rows if r["cell"] == cell]
    out = {"n": len(rs), "failed_cases": sum(r["status"] != "completed" for r in rs), "arms": {}}
    metrics = ["score", "vpt_mean", "failure_rate", "support_f1", "exact_recovery",
               "coef_rel_error", "n_fits", "tune_wall_s", "latency_total_s", "lags", "order"]
    for arm in arms:
        a = {}
        for k in metrics:
            v = [val(r, arm, k) for r in rs]
            v = [float(x) for x in v if isinstance(x, (int, float)) and x is not None]
            if v:
                a[k] = {"mean": float(np.mean(v)), "median": float(np.median(v)), "n": len(v)}
        fb = [val(r, arm, "fallback") for r in rs]
        if any(isinstance(x, bool) for x in fb):
            a["fallback_rate"] = float(np.mean([bool(x) for x in fb if isinstance(x, bool)]))
        rc = [val(r, arm, "refit_support_changed") for r in rs]
        if any(isinstance(x, bool) for x in rc):
            a["refit_support_changed_rate"] = float(np.mean([x for x in rc if isinstance(x, bool)]))
        out["arms"][arm] = a
    return out


def cell_p1(rows, cell, seeds, rng):
    """Per-cell P1 (bootstrap over seeds), same-model rate, median relative difference and the
    preregistered interpretation. Failed cases and arms are charged through val() (score 10),
    as in the primary contrasts (protocol §6; review M6 n-7: they used to be dropped here);
    the same-model rate needs both picks, so it counts completed cases only."""
    rs = [r for r in rows if r["cell"] == cell]
    d = [val(r, "SD", "score") - val(r, "SF", "score") for r in rs]
    rel = [(val(r, "SD", "score") - val(r, "SF", "score")) / max(val(r, "SF", "score"), 1e-12)
           for r in rs]
    same = [r["m"].get("pool", {}).get("chosen", {}).get("SD") ==
            r["m"].get("pool", {}).get("chosen", {}).get("SF") for r in rs
            if r["status"] == "completed" and r["m"] and "pool" in r["m"]]
    t = np.array([d], dtype=float) if d else np.full((1, 1), np.nan)
    ci = boot_ci(t, rng)
    same_rate = float(np.mean(same)) if same else float("nan")
    med_rel = float(np.median(rel)) if rel else float("nan")
    margin = 0.05 * float(np.mean([val(r, "SF", "score") for r in rs])) if rs else float("nan")
    if same_rate >= 0.8 or (-margin <= ci[0] and ci[1] <= margin):
        verdict = "supported (discovery pick also forecast-optimal: same model or equivalent)"
    elif ci[0] > 0 and med_rel >= 0.05:
        verdict = "rejected (forecasting pick forecasts better)"
    elif ci[1] < 0:
        verdict = "reversed (discovery pick forecasts better)"
    else:
        verdict = "inconclusive"
    return {"P1_mean": float(np.mean(d)) if d else float("nan"), "P1_ci95": ci,
            "same_model_rate": same_rate, "median_rel_diff": med_rel,
            "equivalence_margin": margin, "verdict": verdict}


def oracle_and_criteria(rows, cell):
    """Post hoc oracle (best pool member by truth/test) and the equal-pool criterion picks,
    all evaluated on the same pool metrics (pool forecasts on the saved horizon grid)."""
    rs = [r for r in rows if r["cell"] == cell and r["status"] == "completed" and r["m"]
          and "pool" in r["m"]]
    if not rs:
        return None
    acc = defaultdict(lambda: defaultdict(list))
    for r in rs:
        p = r["m"]["pool"]
        n = p["n"]
        f1 = [pool_val(r, i, "support_f1") for i in range(n)]
        sc = [pool_val(r, i, "score") for i in range(n)]
        picks = dict(p["picks"])
        picks["oracle_discovery"] = int(np.argmax(f1))
        picks["oracle_forecasting"] = int(np.argmin(sc))
        picks["SD"], picks["SF"] = p["chosen"]["SD"], p["chosen"]["SF"]
        picks["default(base)"] = 0
        for name, i in picks.items():
            if not isinstance(i, int):
                acc[name]["error"].append(1.0)
                continue
            acc[name]["support_f1"].append(f1[i])
            acc[name]["exact_recovery"].append(pool_val(r, i, "exact_recovery"))
            acc[name]["score"].append(sc[i])
            acc[name]["vpt_mean"].append(pool_val(r, i, "vpt_mean"))
        acc["_checks"]["same_pool"].append(float(p["same_pool"]))
        acc["_checks"]["same_table"].append(float(p["same_table"]))
        acc["_checks"]["identity"].append(float(all(p["identity_refit_equals_tuned"].values())))
    return {k: {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in acc.items()}


def analyse(run: Path):
    cfg, rows = load(run)
    rng = np.random.default_rng(20261228)
    seeds = _seeds(rows)
    full = _cells(rows, "full")
    res = {"run": run.name, "protocol": cfg["protocol"]["protocol_id"], "n_cases": len(rows),
           "n_failed_cases": sum(r["status"] != "completed" for r in rows),
           "failed": [{k: r[k] for k in ("cell", "seed", "status", "reason")} for r in rows
                      if r["status"] != "completed"],
           "seeds": seeds, "cells": _cells(rows)}
    prim = {}
    for pid, metric, a, b, desc in PRIMARY:
        prim[pid] = {"description": desc, **contrast(rows, full, seeds, metric, a, b, rng)}
    rej, adj = holm([prim[p]["p"] for p, *_ in PRIMARY])
    for (pid, *_), rj, ad in zip(PRIMARY, rej, adj):
        prim[pid]["p_holm"], prim[pid]["reject_holm_0.05"] = ad, bool(rj)
    res["primary"] = prim
    res["cells_detail"] = {}
    for c in res["cells"]:
        view = c.split("/")[1]
        d = per_cell(rows, c, (STATE_ARMS if view == "full" else HIST_ARMS) + CTX_ARMS, rng)
        if view == "full":
            d["P1"] = cell_p1(rows, c, seeds, rng)
            d["pool"] = oracle_and_criteria(rows, c)
        res["cells_detail"][c] = d
    return res


def _f(v, nd=3):
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}g}"


def write_md(res, path):
    L = [f"# M6c pilot results ({res['protocol']}, run {res['run']})", "",
         f"Cases: {res['n_cases']} ({res['n_failed_cases']} failed). Seeds: {res['seeds']}.", "",
         "## Primary contrasts (full-observation cells pooled; cell-stratified bootstrap over "
         "seeds; two-sided sign-flip; Holm over 4)", "",
         "| id | contrast | estimate | 95% CI | p | p (Holm) |", "|---|---|---|---|---|---|"]
    for pid, d in res["primary"].items():
        L.append(f"| {pid} | {d['description']} | {_f(d['estimate'])} | "
                 f"[{_f(d['ci95'][0])}, {_f(d['ci95'][1])}] | {_f(d['p'])} | {_f(d['p_holm'])} |")
    L += ["", "## Q1 per cell (preregistered interpretation)", "",
          "| cell | P1 mean | 95% CI | same-model rate | median rel. diff | verdict |",
          "|---|---|---|---|---|---|"]
    for c, d in res["cells_detail"].items():
        if "P1" in d:
            p = d["P1"]
            L.append(f"| {c} | {_f(p['P1_mean'])} | [{_f(p['P1_ci95'][0])}, "
                     f"{_f(p['P1_ci95'][1])}] | {_f(p['same_model_rate'])} | "
                     f"{_f(p['median_rel_diff'])} | {p['verdict']} |")
    L += ["", "## Arms per cell (means over seeds; score = mean capped NRMSE over horizons, "
          "lower is better; VPT in model time)", ""]
    for c, d in res["cells_detail"].items():
        L += [f"### {c}", "", "| arm | score | VPT | fail rate | F1 | exact | coef err | fits | "
              "tune s | latency s | refit Δsupport |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, a in d["arms"].items():
            g = lambda k: _f(a.get(k, {}).get("mean")) if isinstance(a.get(k), dict) else "—"  # noqa
            L.append(f"| {arm} | {g('score')} | {g('vpt_mean')} | {g('failure_rate')} | "
                     f"{g('support_f1')} | {g('exact_recovery')} | {g('coef_rel_error')} | "
                     f"{g('n_fits')} | {g('tune_wall_s')} | {g('latency_total_s')} | "
                     f"{_f(a.get('refit_support_changed_rate'))} |")
        if d.get("pool"):
            L += ["", "Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):", "",
                  "| pick | F1 | exact | score | VPT |", "|---|---|---|---|---|"]
            for k, v in d["pool"].items():
                if k == "_checks":
                    continue
                L.append(f"| {k} | {_f(v.get('support_f1'))} | {_f(v.get('exact_recovery'))} | "
                         f"{_f(v.get('score'))} | {_f(v.get('vpt_mean'))} |")
            ch = d["pool"].get("_checks", {})
            L.append(f"\nChecks: same pool {_f(ch.get('same_pool'))}, same table "
                     f"{_f(ch.get('same_table'))}, refit identity {_f(ch.get('identity'))}.")
        L.append("")
    if res["failed"]:
        L += ["## Failed cases", ""] + [f"- {f}" for f in res["failed"]]
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/reports/m6c_pilot"))
    a = ap.parse_args()
    res = analyse(a.run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    write_md(res, a.out.with_suffix(".md"))
    print(a.out.with_suffix(".md"))


if __name__ == "__main__":
    main()
