"""M6.5b forecast-stability analysis (plan docs/plans/M6.5.md §M6.5b).

Usage: python sindy-bench/tools/m65b_analysis.py RUN_DIR [--out PREFIX]
Writes PREFIX.json and PREFIX.md (default results/reports/m65b_stability).

Statistical unit: the seed; cell = system × view × noise. Primary contrasts (paired by case;
equal-weight mean over cells of the per-cell mean paired difference; cell-stratified bootstrap
over seeds, 95 % percentile CI; two-sided sign-flip p-values; Holm over the 3 contrasts at 0.05):
  B1 divergence rate (HT_long − HT_short), history family, lorenz x-only cells;
  B2 score (S_long − S_short), state family, chaotic cells (lorenz, rossler full);
  B3 score (D3 − R3), direct minus recursive at matched budgets, pooled over the b3 views.
Failures are never dropped from the primary metrics: a failed case or arm is charged score 10
(the cap), divergence and failure rate 1, VPT 0. Completed-case errors are reported separately.
Everything else is descriptive (per-cell tables, chosen-L distributions, cost).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q08_analysis import Clusters, boot_ci, ew_mean, holm, signflip_p  # noqa: E402

CAP = 10.0
FAIL = {"score": CAP, "divergence_rate": 1.0, "failure_rate": 1.0, "vpt_mean": 0.0,
        "vpt_grid_mean": 0.0, "support_f1": 0.0}
B3_ARMS = ["R3", "D3", "P0", "AR"]
STATE_ARMS = ["S_short", "S_long"]
HIST_ARMS = ["HT_short", "HT_long"]
L_ARMS = ["HT_short", "HT_long", "R3", "D3", "AR"]
PRIMARY = [  # (id, metric, a, b, cell filter, description): estimate = mean(a - b)
    ("B1", "divergence_rate", "HT_long", "HT_short",
     lambda c: c.startswith("lorenz/partial/"),
     "divergence rate, tuned history model, long minus short validation horizons, lorenz x-only"),
    ("B2", "score", "S_long", "S_short",
     lambda c: c.split("/")[0] in ("lorenz", "rossler") and c.split("/")[1] == "full",
     "forecast score, state family, long minus short validation horizons, chaotic cells"),
    ("B3", "score", "D3", "R3", None,
     "forecast score, direct minus recursive at matched budgets, pooled over b3 views"),
]
METRICS = ["score", "completed_score", "vpt_mean", "vpt_grid_mean", "failure_rate",
           "divergence_rate", "support_f1", "exact_recovery", "coef_rel_error", "lags", "order",
           "degree", "n_terms", "n_fits", "n_regressions", "n_candidates", "tune_wall_s", "wall_s"]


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
             "m": (d.get("metrics") or {}).get("m65b"), "timings": d.get("timings", {})}
        r["cell"] = f"{r['system_name']}/{r['view']}/{r['noise']:g}"
        r["system"] = r["cell"]                      # stratum for q08_analysis.Clusters
        rows.append(r)
    return cfg, rows


def has_arm(r, arm):
    """Is the arm part of this case's design? (a failed case keeps every arm of its view)."""
    if r["m"] is not None:
        return arm in r["m"]["arms"]
    return None


def val(r, arm, metric):
    """Metric of an arm with failures charged (FAIL); None if not applicable."""
    m = r["m"]
    if r["status"] != "completed" or m is None:
        return FAIL.get(metric)
    a = m["arms"].get(arm)
    if a is None:
        return None
    if a.get("error"):
        return FAIL.get(metric)
    v = a.get(metric)
    if v is None and metric in ("score", "divergence_rate", "failure_rate"):
        return FAIL[metric]
    return v


def _cells(rows, pred=None):
    return sorted({r["cell"] for r in rows if pred is None or pred(r["cell"])})


def b3_cells(rows):
    return _cells([r for r in rows if r["m"] is None or r["m"].get("b3")])


def contrast(rows, cells, seeds, metric, a, b, rng):
    def diff(r):
        va, vb = val(r, a, metric), val(r, b, metric)
        return None if va is None or vb is None else float(va) - float(vb)
    t = Clusters.table(rows, diff, cells, seeds, subset=lambda r: r["cell"] in cells)
    if not cells or not np.isfinite(t).any():
        return {"estimate": float("nan"), "ci95": [float("nan")] * 2, "p": 1.0,
                "n_cells": len(cells), "n_seeds": len(seeds), "n_pairs": 0}
    return {"estimate": ew_mean(t), "ci95": boot_ci(t, rng), "p": signflip_p(t, rng),
            "n_cells": len(cells), "n_seeds": len(seeds), "n_pairs": int(np.isfinite(t).sum()),
            "per_cell_mean": {c: float(np.nanmean(t[i])) for i, c in enumerate(cells)}}


def per_cell(rows, cell, arms):
    rs = [r for r in rows if r["cell"] == cell]
    out = {"n": len(rs), "failed_cases": sum(r["status"] != "completed" for r in rs), "arms": {}}
    for arm in arms:
        if not any(has_arm(r, arm) in (True, None) for r in rs):
            continue
        a = {}
        for k in METRICS:
            v = [val(r, arm, k) for r in rs]
            v = [float(x) for x in v if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if v:
                a[k] = {"mean": float(np.mean(v)), "median": float(np.median(v)), "n": len(v)}
        hz = sorted({k for r in rs if r["m"] and arm in r["m"]["arms"]
                     for k in r["m"]["arms"][arm] if k.startswith("nrmse_h")},
                    key=lambda s: int(s[len("nrmse_h"):]))
        a["nrmse"] = {}
        for k in hz:
            v = [val(r, arm, k) for r in rs]
            v = [CAP if x is None else float(x) for x in v]
            a["nrmse"][k] = float(np.mean(v))
        errs = sum(1 for r in rs if r["m"] and (r["m"]["arms"].get(arm) or {}).get("error"))
        a["arm_errors"] = errs
        fb = [val(r, arm, "fallback") for r in rs]
        if any(isinstance(x, bool) for x in fb):
            a["fallback_rate"] = float(np.mean([x for x in fb if isinstance(x, bool)]))
        out["arms"][arm] = a
    return out


def l_distributions(rows, cell):
    rs = [r for r in rows if r["cell"] == cell and r["m"]]
    out = {}
    for arm in L_ARMS:
        vals = [r["m"]["arms"][arm].get("lags") for r in rs if arm in r["m"]["arms"]
                and not r["m"]["arms"][arm].get("error")]
        if vals:
            out[arm] = {str(k): v for k, v in sorted(Counter(vals).items(),
                                                       key=lambda kv: (kv[0] is None, kv[0]))}
    return out


def checks(rows):
    c = defaultdict(list)
    for r in rows:
        if not r["m"]:
            continue
        a = r["m"]["arms"]
        if "S_long" in a:
            c["state_replay_identical_coefficients"].append(
                bool(a["S_long"].get("replay_checked")) and not a["S_long"].get("error"))
        if "HT_long" in a and "same_pool_as_short" in a["HT_long"]:
            c["history_same_pool"].append(bool(a["HT_long"]["same_pool_as_short"]))
        if "R3" in a and "D3" in a and not (a["R3"].get("error") or a["D3"].get("error")):
            c["b3_equal_candidates"].append(a["R3"].get("n_candidates") ==
                                            a["D3"].get("n_candidates"))
    return {k: {"rate": float(np.mean(v)), "n": len(v)} for k, v in c.items()}


def timing(rows):
    per = defaultdict(list)
    tot = defaultdict(list)
    for r in rows:
        if r["m"]:
            for k, v in (r["m"].get("timings") or {}).items():
                per[(r["cell"], k)].append(float(v))
        w = r["timings"].get("worker_total_s") or r["timings"].get("wall_s")
        if w is not None:
            tot[r["cell"]].append(float(w))
    out = defaultdict(dict)
    for (cell, k), v in per.items():
        out[cell][k] = {"mean": float(np.mean(v)), "max": float(np.max(v))}
    for cell, v in tot.items():
        out[cell]["case_total"] = {"mean": float(np.mean(v)), "max": float(np.max(v))}
    return dict(out)


def analyse(run: Path):
    cfg, rows = load(run)
    rng = np.random.default_rng(20261229)
    seeds = sorted({r["seed"] for r in rows})
    res = {"run": run.name, "protocol": cfg["protocol"]["protocol_id"],
           "frozen": bool(cfg["protocol"].get("frozen")), "n_cases": len(rows),
           "n_failed_cases": sum(r["status"] != "completed" for r in rows),
           "failed": [{k: r[k] for k in ("cell", "seed", "status", "reason")} for r in rows
                      if r["status"] != "completed"],
           "seeds": seeds, "cells": _cells(rows)}
    prim = {}
    for pid, metric, a, b, filt, desc in PRIMARY:
        cells = b3_cells(rows) if filt is None else _cells(rows, filt)
        prim[pid] = {"description": desc, "metric": metric, "a": a, "b": b, "cells": cells,
                     **contrast(rows, cells, seeds, metric, a, b, rng)}
    rej, adj = holm([prim[p]["p"] for p, *_ in PRIMARY])
    for (pid, *_), rj, ad in zip(PRIMARY, rej, adj):
        prim[pid]["p_holm"], prim[pid]["reject_holm_0.05"] = ad, bool(rj)
    res["primary"] = prim
    # descriptive companions (not tested): the same contrasts on the other cells/metrics
    sec = {}
    hist = _cells(rows, lambda c: c.split("/")[1] == "partial")
    state = _cells(rows, lambda c: c.split("/")[1] == "full")
    for sid, metric, a, b, cells in (
            ("b1_hist_score", "score", "HT_long", "HT_short", hist),
            ("b1_hist_divergence", "divergence_rate", "HT_long", "HT_short", hist),
            ("b1_state_divergence", "divergence_rate", "S_long", "S_short", state),
            ("b1_state_score_all", "score", "S_long", "S_short", state),
            ("b3_divergence", "divergence_rate", "D3", "R3", b3_cells(rows)),
            ("b3_direct_vs_AR", "score", "D3", "AR", b3_cells(rows)),
            ("b3_recursive_vs_AR", "score", "R3", "AR", b3_cells(rows))):
        sec[sid] = {"metric": metric, "a": a, "b": b,
                    **contrast(rows, cells, seeds, metric, a, b, rng)}
    res["descriptive_contrasts"] = sec
    res["cells_detail"] = {}
    for c in res["cells"]:
        view = c.split("/")[1]
        arms = (STATE_ARMS if view == "full" else HIST_ARMS) + B3_ARMS
        d = per_cell(rows, c, arms)
        d["L"] = l_distributions(rows, c)
        res["cells_detail"][c] = d
    res["checks"] = checks(rows)
    res["timing"] = timing(rows)
    return res


def _f(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}g}" if isinstance(v, (int, float)) else str(v)


def write_md(res, path):
    L = [f"# M6.5b forecast stability ({res['protocol']}, run {res['run']})", "",
         f"Protocol frozen: {res['frozen']}. Cases: {res['n_cases']} "
         f"({res['n_failed_cases']} failed). Seeds: {res['seeds']}.", ""]
    if not res["frozen"]:
        L += ["**Draft protocol: plumbing check only, not evidence.**", ""]
    L += ["## Primary contrasts (paired by case; cell-stratified bootstrap over seeds; "
          "two-sided sign-flip; Holm over 3; failures charged)", "",
          "| id | contrast | cells | estimate | 95% CI | p | p (Holm) | reject |",
          "|---|---|---|---|---|---|---|---|"]
    for pid, d in res["primary"].items():
        L.append(f"| {pid} | {d['description']} | {d['n_cells']} | {_f(d['estimate'])} | "
                 f"[{_f(d['ci95'][0])}, {_f(d['ci95'][1])}] | {_f(d['p'])} | "
                 f"{_f(d['p_holm'])} | {d['reject_holm_0.05']} |")
    L += ["", "## Descriptive contrasts (not tested)", "",
          "| id | metric | a − b | cells | estimate | 95% CI |", "|---|---|---|---|---|---|"]
    for sid, d in res["descriptive_contrasts"].items():
        L.append(f"| {sid} | {d['metric']} | {d['a']} − {d['b']} | {d['n_cells']} | "
                 f"{_f(d['estimate'])} | [{_f(d['ci95'][0])}, {_f(d['ci95'][1])}] |")
    L += ["", "## Checks", ""]
    for k, v in res["checks"].items():
        L.append(f"- {k}: {_f(v['rate'])} (n = {v['n']})")
    L += ["", "## Arms per cell (means over seeds; all eligible forecasts, failures charged; "
          "completed = forecasts without failure only)", ""]
    for c, d in res["cells_detail"].items():
        L += [f"### {c}", "",
              "| arm | score | completed | per-horizon NRMSE | VPT | fail | diverge | F1 | L | "
              "fits | regressions | tune s | arm s | errors |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, a in d["arms"].items():
            g = lambda k: _f(a.get(k, {}).get("mean")) if isinstance(a.get(k), dict) else "—"  # noqa
            nr = ", ".join(f"{k[len('nrmse_h'):]}: {_f(v)}" for k, v in a["nrmse"].items())
            L.append(f"| {arm} | {g('score')} | {g('completed_score')} | {nr} | "
                     f"{g('vpt_mean')} | {g('failure_rate')} | {g('divergence_rate')} | "
                     f"{g('support_f1')} | {g('lags')} | {g('n_fits')} | {g('n_regressions')} | "
                     f"{g('tune_wall_s')} | {g('wall_s')} | {a['arm_errors']} |")
        if d["L"]:
            L += ["", "Chosen history length L (counts over seeds): " + "; ".join(
                f"{arm} {dist}" for arm, dist in d["L"].items())]
        L.append("")
    L += ["## Timing per case (s; mean / max)", "", "| cell | case total | arms |",
          "|---|---|---|"]
    for c, t in sorted(res["timing"].items()):
        ct = t.get("case_total", {})
        arms = ", ".join(f"{k} {_f(v['mean'])}/{_f(v['max'])}" for k, v in t.items()
                         if k != "case_total")
        L.append(f"| {c} | {_f(ct.get('mean'))} / {_f(ct.get('max'))} | {arms} |")
    if res["failed"]:
        L += ["", "## Failed cases", ""] + [f"- {f}" for f in res["failed"]]
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/reports/m65b_stability"))
    a = ap.parse_args()
    res = analyse(a.run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    write_md(res, a.out.with_suffix(".md"))
    print(a.out.with_suffix(".md"))


if __name__ == "__main__":
    main()
