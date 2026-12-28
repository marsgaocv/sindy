"""M6.5a model-selection analysis (docs/plans/M6.5.md §M6.5a 8–10).

Usage: python sindy-bench/tools/m65a_analysis.py RUN_DIR [--out PREFIX]
Writes PREFIX.json and PREFIX.md (default results/reports/m65a_selection).

Statistical unit: the seed. Cell = system × noise. Primary contrasts C1–C8 are paired by case
over the noisy cells (1, 5, 10 %), with equal weight per cell (= per system: every system has
the same three noisy cells), a cell-stratified bootstrap over seeds (95 % percentile CI), a
two-sided sign-flip test and Holm over the eight contrasts (C1–C8) at 0.05. Failed cases and
selectors are charged score 10 (the cap), F1 / precision / recall / exact recovery 0 and divergence 1;
coefficient error and complexity are reported over the cases where they exist. Completed-case
forecast errors are reported separately. The recommendation rule (§9) is evaluated
mechanically.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q08_analysis import Clusters, boot_ci, ew_mean, holm, signflip_p  # noqa: E402

CAP = 10.0
SELECTORS = ["S1", "S2", "S3d", "S3r", "S4d", "S4r", "S5d", "S5r", "S7d", "S7r", "S6"]
ORACLES = ["O-F1", "O-fc"]
PRIMARY = [  # (id, metric, a, b): estimate = mean(a - b)
    ("C1", "support_f1", "S4d", "S1"),
    ("C2", "support_f1", "S5d", "S1"),
    ("C3", "support_f1", "S2", "S1"),
    ("C4", "support_f1", "S3d", "S1"),
    ("C5", "score", "S4d", "S1"),
    ("C6", "score", "S2", "S1"),
    # S7 paired-difference SE rule, added before the v1 freeze (lead request after the draft
    # smoke showed S4d/S5d margins at the size of S1's tolerance); Holm over C1-C8
    ("C7", "support_f1", "S7d", "S1"),
    ("C8", "score", "S7d", "S1"),
]
SECONDARY = [  # criterion gap under every rule (rollout minus derivative), F1 and score
    ("G-tol-F1", "support_f1", "S2", "S1"), ("G-min-F1", "support_f1", "S3r", "S3d"),
    ("G-1se-F1", "support_f1", "S4r", "S4d"), ("G-nf-F1", "support_f1", "S5r", "S5d"),
    ("G-tol-score", "score", "S2", "S1"), ("G-min-score", "score", "S3r", "S3d"),
    ("G-1se-score", "score", "S4r", "S4d"), ("G-nf-score", "score", "S5r", "S5d"),
    ("G-ps-F1", "support_f1", "S7r", "S7d"), ("G-ps-score", "score", "S7r", "S7d"),
    ("D-S7r-F1", "support_f1", "S7r", "S1"), ("D-S7r-score", "score", "S7r", "S1"),
    ("D-S6-F1", "support_f1", "S6", "S1"), ("D-S6-score", "score", "S6", "S1"),
]
# candidate discovery rules and their primary F1 contrast (§9)
RECOMMEND = {"S4d": "C1", "S5d": "C2", "S2": "C3", "S3d": "C4", "S7d": "C7"}
FAIL = {"score": CAP, "support_f1": 0.0, "support_precision": 0.0, "support_recall": 0.0,
        "exact_recovery": 0.0, "divergence_rate": 1.0, "failure_rate": 1.0, "vpt_mean": 0.0}
METRICS = ["support_precision", "support_recall", "support_f1", "exact_recovery",
           "coef_rel_error", "n_terms", "score", "score_completed", "vpt_mean",
           "divergence_rate", "wall_s"]
RNG_SEED = 20261229


def load(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    cases = {c["task_key"]: c for c in cfg["cases"]}
    rows = []
    for f in sorted((run / "cases").glob("*.json")):
        d = json.loads(f.read_text())
        c = cases[d["task_key"]]
        r = {"task_key": d["task_key"], "system_name": c["system"], "seed": c["seed"],
             "noise": float(c["grid"]["system.noise"]), "status": d["status"],
             "reason": d.get("failure_reason"),
             "m": (d.get("metrics") or {}).get("m65a"), "timings": d.get("timings", {})}
        r["cell"] = f"{r['system_name']}/{r['noise']:g}"
        r["system"] = r["cell"]                         # stratum for q08_analysis.Clusters
        rows.append(r)
    # cases scheduled but without a result file are failures of the eligible set
    seen = {r["task_key"] for r in rows}
    for k, c in cases.items():
        if k not in seen:
            r = {"task_key": k, "system_name": c["system"], "seed": c["seed"],
                 "noise": float(c["grid"]["system.noise"]), "status": "missing",
                 "reason": "no case result", "m": None, "timings": {}}
            r["cell"] = f"{r['system_name']}/{r['noise']:g}"
            r["system"] = r["cell"]
            rows.append(r)
    return cfg, rows


def ok(r):
    return r["status"] == "completed" and r["m"] is not None


def val(r, sel, metric):
    """Metric of a selector (or oracle) in one case, failures charged (FAIL); None where the
    metric does not exist (e.g. coefficient error of a failed refit)."""
    if not ok(r):
        return FAIL.get(metric)
    s = r["m"]["selectors"].get(sel)
    if s is None or s.get("error"):
        return FAIL.get(metric)
    v = s.get(metric)
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return FAIL.get(metric) if metric in ("score",) else None
    return v


def _cells(rows, pred=None):
    def key(c):
        s, n = c.split("/")
        return (s, float(n))
    return sorted({r["cell"] for r in rows if pred is None or pred(r)}, key=key)


def contrast(rows, cells, seeds, metric, a, b, rng):
    def diff(r):
        va, vb = val(r, a, metric), val(r, b, metric)
        return None if va is None or vb is None else float(va) - float(vb)
    t = Clusters.table(rows, diff, cells, seeds, subset=lambda r: r["cell"] in cells)
    return {"estimate": ew_mean(t), "ci95": boot_ci(t, rng), "p": signflip_p(t, rng),
            "n_cells": len(cells), "n_seeds": len(seeds),
            "n_cases": int(np.sum(np.isfinite(t)))}


def pooled(rows, cells, seeds, sel, metric, rng):
    t = Clusters.table(rows, lambda r: val(r, sel, metric), cells, seeds,
                       subset=lambda r: r["cell"] in cells)
    if not np.isfinite(t).any():
        return {"mean": None, "ci95": [None, None]}
    return {"mean": ew_mean(t), "ci95": boot_ci(t, rng)}


def _mean(xs):
    xs = [float(x) for x in xs if isinstance(x, (int, float)) and x is not None
          and np.isfinite(float(x))]
    return (float(np.mean(xs)), len(xs)) if xs else (None, 0)


def per_cell(rows, cell):
    rs = [r for r in rows if r["cell"] == cell]
    out = {"n": len(rs), "failed_cases": sum(not ok(r) for r in rs),
           "case_failure_rate": float(np.mean([not ok(r) for r in rs])) if rs else None,
           "selectors": {}}
    hkeys = sorted({k for r in rs if ok(r) for s in r["m"]["selectors"].values()
                    for k in s if k.startswith("nrmse_h")}, key=lambda k: int(k[7:]))
    for s in SELECTORS + ORACLES:
        a = {}
        for k in METRICS + hkeys:
            m, n = _mean([val(r, s, k) for r in rs])
            a[k] = m
            a[f"{k}_n"] = n
        out["selectors"][s] = a
    out["horizon_keys"] = hkeys
    # oracle gaps (oracle - selector): F1 gap >= 0 means the pool held better support;
    # score gap <= 0 means the pool held a better forecaster
    gaps = {}
    for s in SELECTORS:
        f1 = [val(r, "O-F1", "support_f1") - val(r, s, "support_f1") for r in rs]
        sc = [val(r, "O-fc", "score") - val(r, s, "score") for r in rs]
        gaps[s] = {"F1_gap": _mean(f1)[0], "score_gap": _mean(sc)[0]}
    out["oracle_gaps"] = gaps
    pe = [r["m"].get("pool_exact_any") for r in rs if ok(r)]
    out["pool_has_exact_rate"] = _mean(pe)[0]
    # cost: tables and refits (wall seconds, fits)
    cost = {}
    for k in ("T1", "T3", "S2_production", "refit_forecast", "S6"):
        cost[k] = {"wall_s": _mean([r["m"]["costs"].get(k, {}).get("wall_s") for r in rs
                                    if ok(r)])[0],
                   "n_fits": _mean([r["m"]["costs"].get(k, {}).get("n_fits") for r in rs
                                    if ok(r)])[0]}
    cost["case_wall_s"] = _mean([r["timings"].get("harness_wall_s") for r in rs])[0]
    out["cost"] = cost
    ids = {}
    for r in rs:
        if not ok(r):
            continue
        for k, v in r["m"]["identity"].items():
            if isinstance(v, bool):
                ids.setdefault(k, []).append(v)
            elif k == "T1_T3_coefficients":
                ids.setdefault(k, []).append(bool(v.get("equal")))
            elif k == "S7_per_unit":
                ids.setdefault(k, []).append(bool(v.get("ok")))
    out["identity_rates"] = {k: float(np.mean(v)) for k, v in ids.items()}
    return out


def recommendation(rows, prim, seeds, rng):
    """Preregistered rule (§9), evaluated mechanically for each candidate discovery rule."""
    clean = _cells(rows, lambda r: r["noise"] == 0)
    allc = _cells(rows)
    systems = sorted({r["system_name"] for r in rows})
    s1_f1c = pooled(rows, clean, seeds, "S1", "support_f1", rng)["mean"]
    s1_sc = pooled(rows, allc, seeds, "S1", "score", rng)["mean"]
    out = {}
    for R, cid in RECOMMEND.items():
        p = prim[cid]
        c1 = bool(p["estimate"] > 0 and p["reject_holm_0.05"])
        f1c = pooled(rows, clean, seeds, R, "support_f1", rng)["mean"]
        c2a = bool(f1c is not None and s1_f1c is not None and f1c >= s1_f1c - 0.02)
        drops = {}
        for sy in systems:
            rs = [r for r in rows if r["system_name"] == sy and r["noise"] == 0]
            if rs:
                drops[sy] = float(np.mean([val(r, R, "exact_recovery") for r in rs]) -
                                  np.mean([val(r, "S1", "exact_recovery") for r in rs]))
        c2b = all(d >= -0.10 for d in drops.values())
        sc = pooled(rows, allc, seeds, R, "score", rng)["mean"]
        c3 = bool(sc is not None and s1_sc is not None and sc <= 1.05 * s1_sc)
        out[R] = {"primary_contrast": cid, "F1_positive_holm_significant": c1,
                  "clean_mean_F1": f1c, "clean_mean_F1_S1": s1_f1c,
                  "clean_F1_within_0.02": c2a, "clean_exact_change_by_system": drops,
                  "no_clean_exact_drop_over_10pp": c2b, "pooled_score": sc,
                  "pooled_score_S1": s1_sc, "pooled_score_within_5pct": c3,
                  "recommended": bool(c1 and c2a and c2b and c3)}
    rec = [R for R, v in out.items() if v["recommended"]]
    return {"rules": out, "recommended": rec,
            "decision": ("current rule (S1) stays; limitation documented" if not rec else
                         f"rule(s) meeting the preregistered criteria: {rec} (user decision, "
                         "class 3; production defaults unchanged)"),
            "pooled_score_cells": "all cells (clean and noisy), equal weight per cell"}


def analyse(run: Path):
    cfg, rows = load(run)
    rng = np.random.default_rng(RNG_SEED)
    seeds = sorted({r["seed"] for r in rows})
    noisy = _cells(rows, lambda r: r["noise"] > 0)
    clean = _cells(rows, lambda r: r["noise"] == 0)
    allc = _cells(rows)
    res = {"run": run.name, "protocol": cfg["protocol"]["protocol_id"], "n_cases": len(rows),
           "n_failed_cases": sum(not ok(r) for r in rows),
           "case_failure_rate": float(np.mean([not ok(r) for r in rows])) if rows else None,
           "failed": [{k: r[k] for k in ("cell", "seed", "status", "reason")} for r in rows
                      if not ok(r)],
           "seeds": seeds, "cells": allc, "noisy_cells": noisy, "clean_cells": clean}
    prim = {}
    for cid, metric, a, b in PRIMARY:
        prim[cid] = {"description": f"{metric}({a}) - {metric}({b})", "metric": metric,
                     "a": a, "b": b, **contrast(rows, noisy, seeds, metric, a, b, rng)}
    ps = [prim[c]["p"] for c, *_ in PRIMARY]
    if all(np.isfinite(ps)):
        rej, adj = holm(ps)
    else:
        rej, adj = [False] * len(ps), [float("nan")] * len(ps)
    for (cid, *_), rj, ad in zip(PRIMARY, rej, adj):
        prim[cid]["p_holm"], prim[cid]["reject_holm_0.05"] = ad, bool(rj)
    res["primary"] = prim
    res["secondary"] = {sid: {"description": f"{m}({a}) - {m}({b})",
                              **contrast(rows, noisy, seeds, m, a, b, rng)}
                        for sid, m, a, b in SECONDARY}
    res["recommendation"] = recommendation(rows, prim, seeds, rng)
    summ = {}
    for name, cells in (("noisy", noisy), ("clean", clean), ("all", allc)):
        summ[name] = {s: {k: pooled(rows, cells, seeds, s, k, rng)
                          for k in ("support_f1", "exact_recovery", "score", "divergence_rate",
                                    "n_terms", "coef_rel_error", "score_completed")}
                      for s in SELECTORS + ORACLES}
    res["pooled"] = summ
    res["cells_detail"] = {c: per_cell(rows, c) for c in allc}
    # failure rates over all eligible cases, per selector (failed case = divergent)
    res["divergence_all_cases"] = {s: _mean([val(r, s, "divergence_rate") for r in rows])[0]
                                   for s in SELECTORS + ORACLES}
    return res


def _f(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{nd}g}" if isinstance(v, (int, float)) else str(v)


def write_md(res, path):
    L = [f"# M6.5a selection results ({res['protocol']}, run {res['run']})", "",
         f"Cases: {res['n_cases']} eligible, {res['n_failed_cases']} failed "
         f"(case failure rate {_f(res['case_failure_rate'])}). Seeds: {res['seeds']}.", "",
         "Failed cases/selectors are charged score 10, F1/exact 0, divergence 1 in every "
         "primary and pooled number; completed-case errors (`score_completed`) are separate.", "",
         "## Primary contrasts (noisy cells; equal weight per cell; cell-stratified bootstrap "
         "over seeds; two-sided sign-flip; Holm over 8)", "",
         "| id | contrast | estimate | 95% CI | p | p (Holm) | reject |",
         "|---|---|---|---|---|---|---|"]
    for cid, d in res["primary"].items():
        L.append(f"| {cid} | {d['description']} | {_f(d['estimate'])} | [{_f(d['ci95'][0])}, "
                 f"{_f(d['ci95'][1])}] | {_f(d['p'])} | {_f(d['p_holm'])} | "
                 f"{d['reject_holm_0.05']} |")
    L += ["", "## Secondary: criterion gap under every rule (rollout − derivative), S7r and S6 vs S1, noisy cells",
          "", "| id | contrast | estimate | 95% CI | p (unadjusted) |", "|---|---|---|---|---|"]
    for sid, d in res["secondary"].items():
        L.append(f"| {sid} | {d['description']} | {_f(d['estimate'])} | [{_f(d['ci95'][0])}, "
                 f"{_f(d['ci95'][1])}] | {_f(d['p'])} |")
    rec = res["recommendation"]
    L += ["", "## Preregistered recommendation rule (protocol §6), evaluated mechanically", "",
          "| rule | primary | F1 > 0 & Holm | clean F1 (S1) | within 0.02 | clean exact Δ max drop "
          "| ≤ 10 pp | pooled score (S1) | within 5 % | recommended |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for R, v in rec["rules"].items():
        dmin = min(v["clean_exact_change_by_system"].values()) \
            if v["clean_exact_change_by_system"] else None
        L.append(f"| {R} | {v['primary_contrast']} | {v['F1_positive_holm_significant']} | "
                 f"{_f(v['clean_mean_F1'])} ({_f(v['clean_mean_F1_S1'])}) | "
                 f"{v['clean_F1_within_0.02']} | {_f(dmin)} | {v['no_clean_exact_drop_over_10pp']}"
                 f" | {_f(v['pooled_score'])} ({_f(v['pooled_score_S1'])}) | "
                 f"{v['pooled_score_within_5pct']} | {v['recommended']} |")
    L += ["", f"Decision: {rec['decision']}. Pooled score over {rec['pooled_score_cells']}.", ""]
    L += ["## Pooled per selector (equal weight per cell; 95 % CI)", ""]
    for name, d in res["pooled"].items():
        L += [f"### {name} cells", "", "| selector | F1 | exact | score | score (completed) | "
              "divergence | n_terms | coef err |", "|---|---|---|---|---|---|---|---|"]
        for s, m in d.items():
            def g(k):
                x = m[k]
                return f"{_f(x['mean'])} [{_f(x['ci95'][0])}, {_f(x['ci95'][1])}]" \
                    if k in ("support_f1", "score") else _f(x["mean"])
            L.append(f"| {s} | {g('support_f1')} | {g('exact_recovery')} | {g('score')} | "
                     f"{g('score_completed')} | {g('divergence_rate')} | {g('n_terms')} | "
                     f"{g('coef_rel_error')} |")
        L.append("")
    L += ["Divergence over all eligible cases (failed case = divergent): " +
          ", ".join(f"{s} {_f(v)}" for s, v in res["divergence_all_cases"].items()), ""]
    L += ["## Per cell (means over seeds)", ""]
    for c, d in res["cells_detail"].items():
        hk = d["horizon_keys"]
        L += [f"### {c}", "", f"Cases {d['n']}, failed {d['failed_cases']}; pool contains an "
              f"exact-support candidate in {100 * d['pool_has_exact_rate']:.0f} % of cases.", "",
              "| selector | prec | recall | F1 | exact | coef err | n_terms | score | "
              + " | ".join(hk) + " | VPT | diverg. | score compl. | F1 gap (O-F1 − s) | "
              "score gap (O-fc − s) |",
              "|" + "---|" * (13 + len(hk))]
        for s, a in d["selectors"].items():
            gp = d["oracle_gaps"].get(s, {})
            L.append(f"| {s} | {_f(a['support_precision'])} | {_f(a['support_recall'])} | "
                     f"{_f(a['support_f1'])} | {_f(a['exact_recovery'])} | "
                     f"{_f(a['coef_rel_error'])} | {_f(a['n_terms'])} | {_f(a['score'])} | "
                     + " | ".join(_f(a[k]) for k in hk) +
                     f" | {_f(a['vpt_mean'])} | {_f(a['divergence_rate'])} | "
                     f"{_f(a['score_completed'])} | {_f(gp.get('F1_gap'))} | "
                     f"{_f(gp.get('score_gap'))} |")
        co = d["cost"]
        L += ["", "Cost (mean per case): " + "; ".join(
            f"{k} {_f(v['wall_s'])} s / {_f(v['n_fits'])} fits" for k, v in co.items()
            if isinstance(v, dict)) + f"; case wall {_f(co['case_wall_s'])} s.",
            "Identity checks (rate true): " + ", ".join(
                f"{k} {_f(v)}" for k, v in d["identity_rates"].items()), ""]
    if res["failed"]:
        L += ["## Failed cases", ""] + [f"- {f}" for f in res["failed"]]
    path.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/reports/m65a_selection"))
    a = ap.parse_args()
    res = analyse(a.run)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    write_md(res, a.out.with_suffix(".md"))
    print(a.out.with_suffix(".md"))


if __name__ == "__main__":
    main()
