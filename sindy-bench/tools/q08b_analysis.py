"""Q-08b study analysis (M5), implementing research/m5/Q08B_PROTOCOL.md §6-§8.

Usage: python sindy-bench/tools/q08b_analysis.py RUN_DIR [--out PREFIX]
Writes PREFIX.json and PREFIX.md (default results/reports/m5_q08b_study).

Statistics (preregistered, reused from the M4 analysis sindy-bench/tools/q08_analysis.py):
per-dataset values; equal-weight mean over systems of per-system means; 95% percentile CIs from
a stratified cluster bootstrap (clusters = (system, seed), seeds resampled within system,
10 000 replicates, seed 20261228); primary contrasts P1-P5 with two-sided sign-flip permutation
p-values on per-cluster paired mean differences (stratified equal-weight statistic, 20 000
draws) and Holm-Bonferroni at 0.05.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q08_analysis import Clusters, boot_ci, ew_mean, holm, signflip_p  # noqa: E402

HEAD = ["A0", "R1", "R2", "R1_default"]
FACTORS = {"noise": "system.noise", "n_steps_factor": "transform.n_steps_factor",
           "state_scale_base": "transform.state_scale_base"}
B_BOOT, B_PERM, RNG_SEED = 10_000, 20_000, 20261228
F1_MARGIN = 0.02
# (id, metric, A, B): contrast = metric(A) - metric(B)
PRIMARY = [
    ("P1", "exact_recovery", "R2", "R1"),
    ("P2", "support_f1", "R2", "R1"),
    ("P3", "forecast_score", "R2", "R1"),
    ("P4", "exact_recovery", "R2", "A0"),
    ("P5", "exact_recovery", "R1", "A0"),
]
METRICS = ["exact_recovery", "support_f1", "forecast_score", "forecast_failed_any",
           "log10_deriv_nrmse", "coef_rel_error", "false_pos", "false_neg", "n_active"]


def forecast_score(hm):
    """Failure-aware forecast error (protocol §5): (1-f)·log10(clip(e, 1e-8, 10)) + f·1, with
    e = forecast_nrmse_h0.1 over the finite forecasts and f the fraction of non-finite ones;
    1 (= log10 of the cap) if every forecast failed or the model is missing."""
    if hm is None:
        return 1.0
    f = hm.get("forecast_failure_rate")
    e = hm.get("forecast_nrmse_h0.1")
    if f is None:
        return 1.0
    if e is None or not math.isfinite(e):
        return 1.0
    return (1 - f) * math.log10(min(max(e, 1e-8), 10.0)) + f * 1.0


def load(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    cases = {c["task_key"]: c for c in cfg["cases"]}
    rows, failed = [], []
    for f in sorted((run / "cases").glob("*.json")):
        d = json.loads(f.read_text())
        c = cases[d["task_key"]]
        base = {"task_key": d["task_key"], "system": c["system"], "seed": c["seed"],
                **{k: c["grid"][v] for k, v in FACTORS.items()}, "status": d["status"]}
        q = d.get("metrics", {}).get("q08")
        if d["status"] != "completed" or q is None:
            failed.append({**base, "reason": d.get("failure_reason")})
            rows.append({**base, "ok": False})
            continue
        rows.append({**base, "ok": True, "q": q, "extra": d["extra"], "timings": d["timings"]})
    return cfg, rows, failed


FAIL = {"exact_recovery": 0.0, "support_f1": 0.0, "forecast_score": 1.0,
        "forecast_failed_any": 1.0, "failed": 1.0}


def headline_values(row):
    if not row["ok"]:
        return {a: dict(FAIL) for a in HEAD}
    V = row["q"]["variants"]
    out = {}
    for hm, meta in zip(row["q"]["headline"], row["extra"]["headline"]):
        vi = hm["variant"]
        m = {k: V[k][vi] for k in V}
        if m["exact_recovery"] is None:
            m = dict(FAIL)
        else:
            m["failed"] = 0.0
            m["forecast_score"] = forecast_score(hm)
            fr = hm.get("forecast_failure_rate")
            m["forecast_failed_any"] = 1.0 if fr is None or fr > 0 else 0.0
            dn = hm.get("deriv_nrmse")
            m["log10_deriv_nrmse"] = math.log10(max(dn, 1e-12)) if dn is not None and \
                math.isfinite(dn) else None
        m.update({"lam": meta["lam"], "alpha": meta["alpha"], "tau": meta["tau"]})
        out[meta["arm"]] = m
    return out


def per_lambda_values(row, arm):
    """exact recovery / F1 of the per-λ selected variant (τ tuned at fixed λ), exploratory."""
    lams = row["extra"]["lambdas"]
    V = row["q"]["variants"] if row["ok"] else None
    out = {}
    for j, lam in enumerate(lams):
        s = row["extra"]["per_lambda_selected"][arm][j] if row["ok"] else None
        if s is None or V["exact_recovery"][s["variant"]] is None:
            out[lam] = {"exact_recovery": 0.0, "support_f1": 0.0}
        else:
            out[lam] = {"exact_recovery": V["exact_recovery"][s["variant"]],
                        "support_f1": V["support_f1"][s["variant"]]}
    return out


def oracle(row, arm):
    """1 if any candidate of the arm's pool has the exact support (post hoc diagnostic)."""
    if not row["ok"]:
        return 0.0
    ex = row["q"]["variants"]["exact_recovery"]
    counts = row["extra"]["variant_arm_counts"]
    start = {"A0": 0, "R1": counts["A0"], "R2": counts["A0"] + counts["R1"]}[arm]
    return float(any(e for e in ex[start:start + counts[arm]] if e is not None))


def analyse(run: Path):
    cfg, rows, failed = load(run)
    systems, seeds = cfg["protocol"]["systems"], cfg["protocol"]["seeds"]
    for r in rows:
        r["hv"] = headline_values(r)
    rng = np.random.default_rng(RNG_SEED)
    res = {"run_id": cfg["run_id"], "protocol_id": cfg["protocol"]["protocol_id"],
           "code": cfg["code"], "n_cases": len(rows), "n_failed_cases": len(failed),
           "failed_cases": failed}

    def tab(arm, metric, subset=None):
        return Clusters.table(rows, lambda r: r["hv"][arm].get(metric), systems, seeds, subset)

    head = {}
    for a in HEAD:
        head[a] = {}
        for mt in METRICS:
            t = tab(a, mt)
            head[a][mt] = {"est": ew_mean(t), "ci": boot_ci(t, rng)}
    res["headline"] = head
    # primary contrasts
    prim, ps = [], []
    for cid, mt, A, B in PRIMARY:
        d = tab(A, mt) - tab(B, mt)
        p = signflip_p(d, rng)
        prim.append({"id": cid, "metric": mt, "A": A, "B": B, "diff": ew_mean(d),
                     "ci": boot_ci(d, rng), "p": p})
        ps.append(p)
    rej, adj = holm(ps)
    for c, rj, pa in zip(prim, rej, adj):
        c["holm_reject"], c["p_holm"] = bool(rj), float(pa)
    res["primary"] = prim
    res["decision"] = decide(prim)
    # breakdowns (exploratory)
    by_sys = {}
    for i, s in enumerate(systems):
        by_sys[s] = {}
        for a in HEAD:
            t = tab(a, "exact_recovery")[i:i + 1]
            by_sys[s][a] = {"exact": ew_mean(t), "ci": boot_ci(t, rng, 4000)}
        d = (tab("R2", "exact_recovery") - tab("R1", "exact_recovery"))[i:i + 1]
        by_sys[s]["R2-R1"] = {"diff": ew_mean(d), "ci": boot_ci(d, rng, 4000)}
    res["by_system"] = by_sys
    by_fac = {}
    for fk in FACTORS:
        by_fac[fk] = {}
        for lv in sorted({r[fk] for r in rows}):
            sub = (lambda r, fk=fk, lv=lv: r[fk] == lv)
            ent = {}
            for a in HEAD:
                t = tab(a, "exact_recovery", sub)
                ent[a] = {"exact": ew_mean(t), "ci": boot_ci(t, rng, 4000)}
            for mt in ("exact_recovery", "support_f1", "forecast_score"):
                d = tab("R2", mt, sub) - tab("R1", mt, sub)
                ent[f"R2-R1 {mt}"] = {"diff": ew_mean(d), "ci": boot_ci(d, rng, 4000)}
            by_fac[fk][str(lv)] = ent
    res["by_factor"] = by_fac
    # per-λ (τ tuned at fixed λ) exploratory curves
    lams = next(r["extra"]["lambdas"] for r in rows if r["ok"])
    curves = {}
    for arm in ("R1", "R2"):
        pl = {r["task_key"]: per_lambda_values(r, arm) for r in rows}
        curves[arm] = {}
        for lam in lams:
            t = Clusters.table(rows, lambda r, lam=lam: pl[r["task_key"]][lam]["exact_recovery"],
                               systems, seeds)
            curves[arm][str(lam)] = {"exact": ew_mean(t), "ci": boot_ci(t, rng, 4000)}
    res["per_lambda"] = curves
    # selected λ distribution and selected τ
    sel = {}
    for arm in ("R1", "R2"):
        cnt = Counter(str(r["hv"][arm].get("lam")) for r in rows if r["ok"])
        sel[arm] = {"lambda_counts": dict(sorted(cnt.items())),
                    "by_scaling": {str(b): dict(sorted(Counter(
                        str(r["hv"][arm].get("lam")) for r in rows
                        if r["ok"] and r["state_scale_base"] == b).items()))
                        for b in sorted({r["state_scale_base"] for r in rows})}}
    res["selected_lambda"] = sel
    # oracle pool coverage
    res["oracle"] = {}
    for arm in ("A0", "R1", "R2"):
        t = Clusters.table(rows, lambda r, arm=arm: oracle(r, arm), systems, seeds)
        res["oracle"][arm] = {"est": ew_mean(t), "ci": boot_ci(t, rng, 4000)}
    # identity checks and pipeline check
    idn = {"r2_vs_orig_n": 0, "r2_vs_orig_support_mismatch": 0,
           "r2_vs_orig_support_entries": 0, "r2_vs_orig_max_rel": 0.0,
           "r2_vs_orig_max_abs_norm": 0.0, "mismatch_margins": [],
           "r1_helper_vs_pkg_n": 0, "r1_helper_vs_pkg_max_abs": 0.0,
           "a0_r2_vs_pkg_n": 0, "a0_r2_vs_pkg_max_abs": 0.0, "cases": 0}
    pipe = []
    for r in rows:
        if not r["ok"]:
            continue
        i = r["extra"]["identity"]
        idn["cases"] += 1
        for k in ("r2_vs_orig_n", "r2_vs_orig_support_mismatch", "r2_vs_orig_support_entries",
                  "r1_helper_vs_pkg_n", "a0_r2_vs_pkg_n"):
            idn[k] += i[k]
        for k in ("r2_vs_orig_max_rel", "r2_vs_orig_max_abs_norm", "r1_helper_vs_pkg_max_abs",
                  "a0_r2_vs_pkg_max_abs"):
            idn[k] = max(idn[k], i[k])
        idn["mismatch_margins"] += i["r2_vs_orig_mismatch_margins"]
        pipe += [p for p in r["extra"]["pipeline_check_maxabs"] if p is not None]
    idn["mismatch_margin_max"] = max(idn["mismatch_margins"], default=None)
    del idn["mismatch_margins"]
    res["identity"] = idn
    res["pipeline_check"] = {"n": len(pipe), "max_abs": max(pipe, default=None)}
    res["variant_errors"] = sum(len(r["extra"]["variant_errors"]) for r in rows if r["ok"])
    res["cpu_s"] = sum(r["timings"].get("fit_all_s", 0) + r["timings"].get("headline_s", 0)
                       for r in rows if r["ok"])
    return res


def decide(prim):
    """Preregistered recommendation rule (protocol §8)."""
    P = {c["id"]: c for c in prim}
    p1, p2, p3, p4, p5 = (P[k] for k in ("P1", "P2", "P3", "P4", "P5"))
    r2_better = (p1["diff"] > 0 and p1["holm_reject"] and p2["ci"][0] > -F1_MARGIN
                 and not (p3["diff"] > 0 and p3["holm_reject"]))
    r1_better = (p1["diff"] < 0 and p1["holm_reject"] and p2["ci"][1] < F1_MARGIN
                 and not (p3["diff"] < 0 and p3["holm_reject"]))
    if r2_better:
        coords = "R2"
    elif r1_better:
        coords = "R1"
    else:
        coords = "none"
    ridge_helps = {a: (c["diff"] > 0 and c["holm_reject"]) for a, c in (("R2", p4), ("R1", p5))}
    return {"coordinates": coords, "ridge_beats_alpha0": ridge_helps}


def fmt_ci(v, ci, pct=True, nd=1):
    f = 100.0 if pct else 1.0
    return f"{v * f:+.{nd}f} [{ci[0] * f:+.{nd}f}, {ci[1] * f:+.{nd}f}]"


def fmt_rate(v, ci, pct=True, nd=1):
    f = 100.0 if pct else 1.0
    return f"{v * f:.{nd}f} [{ci[0] * f:.{nd}f}, {ci[1] * f:.{nd}f}]"


def write_md(res, path):
    L = [f"# Q-08b analysis tables ({res['protocol_id']}, run {res['run_id']})", "",
         f"Cases: {res['n_cases']}, failed: {res['n_failed_cases']}; variant errors: "
         f"{res['variant_errors']}; worker CPU {res['cpu_s'] / 60:.1f} min.", "",
         "## Headline (equal-weight over systems, 95 % stratified cluster-bootstrap CI)", "",
         "| arm | exact % | F1 | forecast score | any forecast failed % | log10 deriv NRMSE "
         "| coef rel err | FP | FN | n active |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a in HEAD:
        h = res["headline"][a]
        L.append(f"| {a} | {fmt_rate(h['exact_recovery']['est'], h['exact_recovery']['ci'])} "
                 f"| {fmt_rate(h['support_f1']['est'], h['support_f1']['ci'], False, 3)} "
                 f"| {fmt_rate(h['forecast_score']['est'], h['forecast_score']['ci'], False, 3)} "
                 f"| {fmt_rate(h['forecast_failed_any']['est'], h['forecast_failed_any']['ci'])} "
                 f"| {fmt_rate(h['log10_deriv_nrmse']['est'], h['log10_deriv_nrmse']['ci'], False, 2)} "
                 f"| {fmt_rate(h['coef_rel_error']['est'], h['coef_rel_error']['ci'], False, 3)} "
                 f"| {h['false_pos']['est']:.2f} | {h['false_neg']['est']:.2f} "
                 f"| {h['n_active']['est']:.1f} |")
    L += ["", "## Primary contrasts (Holm over 5)", "",
          "| id | metric | A − B | diff [95 % CI] | p | Holm p | reject |", "|---|---|---|---|---|---|---|"]
    for c in res["primary"]:
        pct = c["metric"] == "exact_recovery"
        L.append(f"| {c['id']} | {c['metric']} | {c['A']} − {c['B']} | "
                 f"{fmt_ci(c['diff'], c['ci'], pct, 1 if pct else 3)} | {c['p']:.2g} | "
                 f"{c['p_holm']:.2g} | {'yes' if c['holm_reject'] else 'no'} |")
    L += ["", f"Decision: {json.dumps(res['decision'])}", "", "## By system (exact %)", "",
          "| system | A0 | R1 | R2 | R1_default | R2 − R1 pp |", "|---|---|---|---|---|---|"]
    for s, e in res["by_system"].items():
        L.append(f"| {s} | " + " | ".join(fmt_rate(e[a]["exact"], e[a]["ci"]) for a in HEAD)
                 + f" | {fmt_ci(e['R2-R1']['diff'], e['R2-R1']['ci'])} |")
    for fk, lv in res["by_factor"].items():
        L += ["", f"## By {fk} (exact %; R2 − R1 contrasts)", "",
              f"| {fk} | A0 | R1 | R2 | R1_default | R2−R1 exact pp | R2−R1 F1 | R2−R1 forecast |",
              "|---|---|---|---|---|---|---|---|"]
        for v, e in lv.items():
            L.append(f"| {v} | " + " | ".join(fmt_rate(e[a]["exact"], e[a]["ci"]) for a in HEAD)
                     + f" | {fmt_ci(e['R2-R1 exact_recovery']['diff'], e['R2-R1 exact_recovery']['ci'])}"
                     f" | {fmt_ci(e['R2-R1 support_f1']['diff'], e['R2-R1 support_f1']['ci'], False, 3)}"
                     f" | {fmt_ci(e['R2-R1 forecast_score']['diff'], e['R2-R1 forecast_score']['ci'], False, 3)} |")
    L += ["", "## Per-λ (τ tuned at fixed λ; exact %)", "", "| λ | R1 | R2 |", "|---|---|---|"]
    for lam in res["per_lambda"]["R1"]:
        L.append(f"| {lam} | " + " | ".join(fmt_rate(res["per_lambda"][a][lam]["exact"],
                                                     res["per_lambda"][a][lam]["ci"])
                                            for a in ("R1", "R2")) + " |")
    L += ["", "## Selected λ counts", "", "```", json.dumps(res["selected_lambda"], indent=1), "```",
          "", "## Oracle pool coverage (exact support anywhere in the pool, %)", ""]
    for a, e in res["oracle"].items():
        L.append(f"* {a}: {fmt_rate(e['est'], e['ci'])}")
    L += ["", "## Identity and pipeline checks", "", "```",
          json.dumps({"identity": res["identity"], "pipeline": res["pipeline_check"]}, indent=1),
          "```", ""]
    Path(path).write_text("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", default="results/reports/m5_q08b_study")
    a = ap.parse_args()
    r = analyse(a.run)
    Path(a.out + ".json").write_text(json.dumps(r, indent=1, default=float))
    write_md(r, a.out + "_tables.md")
    print(json.dumps({"primary": r["primary"], "decision": r["decision"],
                      "identity": r["identity"]}, default=float)[:200] + " ...")
