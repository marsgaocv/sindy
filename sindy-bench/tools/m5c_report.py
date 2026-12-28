"""M5c variants report: parity with PySINDy 2.1.0, accuracy, runtime and memory.

    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/m5c_report.py \
        --candidate RUN_ID --reference RUN_ID [--out results/reports/m5c_variants]

Reads verified case results (harness.runs.results) and the adapters' output.npz. Criteria and
labels are those preregistered in research/m5/M5C_PROTOCOL.md §5 (copied in CRITERIA below;
the tool only evaluates them). Accuracy metrics come from the evaluator (score-v1).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sindy-bench"))
from harness import runs  # noqa: E402
from sindy_bench import variants  # noqa: E402

# preset -> (change class vs PySINDy, kind, expectation); M5C_PROTOCOL.md §4
LABELS = {
    "csr3_raw": (2, "deterministic", "same objective and iterate; KKT by orthonormal row basis "
                                     "+ eigh instead of explicit inverses"),
    "csr3_raw_feature": (2, "deterministic", "as csr3_raw, constraints in feature order"),
    "csr3_projected": (3, "constrained", "native output: KKT solve on the support (constraints "
                                         "hold); PySINDy returns the sparse iterate"),
    "csr3_pin_raw": (2, "deterministic", "as csr3_raw with a constraint pinning a coefficient "
                                         "below the l0 threshold (PySINDy coef_ violates it)"),
    "csr3_pin_projected": (3, "constrained", "as csr3_projected on the pinned constraints"),
    "wsr3_l0": (2, "deterministic", "SVD-based relaxed solve instead of Cholesky"),
    "wsr3_l1": (2, "deterministic", "SVD-based relaxed solve instead of Cholesky"),
    "wsr3_l2": (2, "deterministic", "SVD-based relaxed solve instead of Cholesky"),
    "sparse_a0": (2, "deterministic", "D-0016 gated solve instead of sklearn LinearRegression"),
    "sparse_ridge": (2, "deterministic", "augmented design through the D-0016 gate"),
    "sparse_ridge_unbias": (2, "deterministic", "as sparse_ridge plus LS refit (PySINDy "
                                                "expected to raise IndexError, OP-B-5)"),
    "ens_bag": (1, "ensemble", "different RNG streams: distributional comparison"),
    "ens_bag_norep_mean": (1, "ensemble", "different RNG streams: distributional comparison"),
    "ens_lib": (1, "ensemble", "different RNG streams: distributional comparison"),
    "ens_bag_multi": (3, "ensemble", "stratified (within-trajectory) vs pooled bagging; "
                                     "informative"),
    "param_lib": (1, "deterministic", "Tensor of Subsets vs ParameterizedLibrary"),
}
CRITERIA = {"coef_rel_tol": 1e-6, "near_threshold_frac": 0.01,
            "constraint_tol": 1e-10, "inclusion_tol": 0.25, "median_z_tol": 4.0,
            "active_inclusion": 0.5, "ks_alpha": 0.001}
ACC = ("exact_recovery", "support_f1", "coef_rel_error", "deriv_nrmse",
       "forecast_nrmse_h0.25", "vpt_mean", "forecast_failure_rate")


def _key(r):
    c = r["case"]
    return (c["system"], c["grid"]["preset"], float(c["grid"]["system.noise"]), int(c["seed"]))


def _load(run_id):
    rdir = runs.find_run(run_id)
    return rdir, {_key(r): r for r in runs.results(rdir)}


def _out(r):
    p = Path(r.get("artifacts", {}).get("output", ""))
    if r["status"] != "completed" or not p.exists():
        return None
    o = np.load(p, allow_pickle=False)
    terms = [tuple(int(v) for v in t) for t in json.loads(str(o["terms_json"]))]
    return {"terms": terms, **{k: o[k] for k in o.files if k not in ("terms_json",
                                                                     "feature_names_json")}}


def _align(a, b, key="coef"):
    """b's rows reordered to a's canonical terms (raises if the term sets differ)."""
    if set(a["terms"]) != set(b["terms"]):
        raise ValueError("term sets differ")
    pos = {t: i for i, t in enumerate(b["terms"])}
    perm = [pos[t] for t in a["terms"]]
    return np.asarray(b[key])[..., perm, :]


def _threshold(opt):
    if opt["type"] in ("sr3", "constrained_sr3") and opt.get("regularizer", "L0").lower() in (
            "l0", "weighted_l0"):
        return float(np.sqrt(2 * opt["threshold"] * opt.get("nu", 1.0)))
    if opt["type"] == "stlsq":
        return float(opt["threshold"])
    return None


def deterministic(c, r, opt):
    rc = _align(c, r)
    cc = np.asarray(c["coef"])
    sc, sr = cc != 0, rc != 0
    diff = np.abs(cc - rc)
    scale = max(1.0, float(np.abs(rc).max()))
    mism = np.argwhere(sc != sr)
    thr = _threshold(opt)
    near = []
    for i, j in mism:
        v = max(abs(cc[i, j]), abs(rc[i, j]))
        w = opt.get("weights")
        eff = thr
        if w is not None and thr is not None:    # weighted l0: sqrt(2 lam nu w_ij)
            eff = thr * np.sqrt(variants.term_weights(w, c["terms"], cc.shape[1])[i, j])
        near.append({"term": list(c["terms"][i]), "output": int(j), "candidate": float(cc[i, j]),
                     "reference": float(rc[i, j]),
                     "margin_frac": None if not eff else float(abs(v - eff) / eff)})
    both = sc & sr
    rel = float(np.linalg.norm(cc - rc) / max(np.linalg.norm(rc), 1e-300))
    max_on = float(diff[both].max()) if both.any() else 0.0
    support_ok = all(n["margin_frac"] is not None and n["margin_frac"] <=
                     CRITERIA["near_threshold_frac"] for n in near)
    # without support differences: relative Frobenius difference; with near-threshold ones:
    # the common-support coefficients (relative to the largest coefficient)
    coef_ok = rel <= CRITERIA["coef_rel_tol"] if not near else \
        max_on <= CRITERIA["coef_rel_tol"] * scale
    return {"support_mismatch": int(len(mism)), "near_threshold": near,
            "max_abs_diff": float(diff.max()), "max_abs_diff_common_support": max_on,
            "rel_fro_diff": rel, "pass": bool(support_ok and coef_ok)}


def constraint_residuals(c, r, opt):
    out = {}
    for name, o in (("candidate", c), ("reference", r)):
        if o is None:
            continue
        cm, d = variants.constraint_matrix(opt["constraints"], o["terms"],
                                           np.asarray(o["coef"]).shape[1])
        out[name] = float(np.max(np.abs(cm @ np.asarray(o["coef"]).ravel() - d)))
    return out


def ensemble(c, r):
    lc, lr = np.asarray(c["coef_list"]), _align(c, r, "coef_list")
    ic, ir = np.mean(lc != 0, axis=0), np.mean(lr != 0, axis=0)
    act = (ic >= CRITERIA["active_inclusion"]) & (ir >= CRITERIA["active_inclusion"])
    zs, ks = [], []
    m_c, m_r = lc.shape[0], lr.shape[0]
    for i, j in np.argwhere(act):
        a, b = lc[:, i, j], lr[:, i, j]
        se = np.sqrt((1.2533 * a.std(ddof=1)) ** 2 / m_c + (1.2533 * b.std(ddof=1)) ** 2 / m_r)
        dm = abs(np.median(a) - np.median(b))
        zs.append(0.0 if dm <= 1e-12 * max(1.0, abs(np.median(b))) else
                  (float(dm / se) if se > 0 else float("inf")))
        ks.append(ks_2samp(a, b))
    dinc = float(np.max(np.abs(ic - ir)))
    zmax = float(max(zs)) if zs else 0.0
    agg_c, agg_r = np.asarray(c["coef"]), _align(c, r)
    return {"n_models": [int(m_c), int(m_r)], "max_inclusion_diff": dinc,
            "mean_inclusion_diff": float(np.mean(np.abs(ic - ir))),
            "n_active": int(act.sum()), "max_median_z": zmax,
            "max_ks": float(max(k.statistic for k in ks)) if ks else 0.0,
            "n_ks_reject": int(sum(k.pvalue < CRITERIA["ks_alpha"] for k in ks)),
            "aggregate_support_mismatch": int(np.sum((agg_c != 0) != (agg_r != 0))),
            "aggregate_rel_fro_diff": float(np.linalg.norm(agg_c - agg_r) /
                                            max(np.linalg.norm(agg_r), 1e-300)),
            "pass": bool(dinc <= CRITERIA["inclusion_tol"] and zmax <= CRITERIA["median_z_tol"])}


def compare(cand, ref, cfg):
    rows = []
    for k in sorted(set(cand) | set(ref)):
        sysn, preset, noise, seed = k
        cr, rr = cand.get(k), ref.get(k)
        opt = (cr or rr)["case"]["params"]["method"]["optimizer"]
        cls, kind, why = LABELS[preset]
        row = {"system": sysn, "preset": preset, "noise": noise, "seed": seed,
               "class": cls, "kind": kind, "expectation": why,
               "status": {"candidate": cr["status"] if cr else "missing",
                          "reference": rr["status"] if rr else "missing"},
               "reference_failure": (rr or {}).get("failure_reason")}
        co, ro = (_out(cr) if cr else None), (_out(rr) if rr else None)
        if co is not None and ro is not None:
            if kind == "ensemble":
                row["parity"] = ensemble(co, ro)
            else:
                row["parity"] = deterministic(co, ro, opt)
            if kind == "constrained" or cls == 3:
                row["parity"]["gate"] = False    # class 3: reported, not a parity criterion
        if opt["type"] == "constrained_sr3":
            row["constraint_residual"] = constraint_residuals(co, ro, opt)
        for name, r in (("candidate", cr), ("reference", rr)):
            if r is None or r["status"] != "completed":
                continue
            row.setdefault("accuracy", {})[name] = {a: r["metrics"].get(a) for a in ACC}
            row.setdefault("cost", {})[name] = {
                "fit_s_median": r["timings"].get("fit_s_median"),
                "fit_alloc_peak_mb": r["metrics"].get("fit_alloc_peak_mb"),
                "peak_rss_mb": r["metrics"].get("peak_rss_mb")}
        rows.append(row)
    return rows


def candidate_internal(cand):
    """Checks that need no reference: projected constraint residuals; order invariance."""
    res, inv = [], []
    for k, r in cand.items():
        o = _out(r)
        if o is None:
            continue
        opt = r["case"]["params"]["method"]["optimizer"]
        if k[1] in ("csr3_projected", "csr3_pin_projected"):
            cm, d = variants.constraint_matrix(opt["constraints"], o["terms"], o["coef"].shape[1])
            v = float(np.max(np.abs(cm @ o["coef"].ravel() - d)))
            res.append({"case": list(k), "residual": v, "scale": float(np.abs(o["coef"]).max()),
                        "pass": v <= CRITERIA["constraint_tol"] * max(1, np.abs(o["coef"]).max())})
        if k[1] == "csr3_raw_feature":                     # same constraints, other order
            other = cand.get((k[0], "csr3_raw", k[2], k[3]))
            if other is not None and _out(other) is not None:
                inv.append({"case": list(k), "bitwise_equal_to_target_order": bool(
                    np.array_equal(_out(other)["coef"], o["coef"]))})
    return {"projected_residuals": res, "order_invariance": inv}


def summarize(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["preset"], r["noise"])].append(r)
    out = []
    for (preset, noise), rs in sorted(cells.items(), key=lambda kv: (list(LABELS).index(
            kv[0][0]), kv[0][1])):
        par = [r["parity"] for r in rs if "parity" in r]
        acc = lambda side, m: [r["accuracy"][side][m] for r in rs   # noqa: E731
                               if side in r.get("accuracy", {}) and
                               r["accuracy"][side][m] is not None]
        cost = lambda side, m: [r["cost"][side][m] for r in rs      # noqa: E731
                                if side in r.get("cost", {}) and r["cost"][side][m] is not None]
        cell = {"preset": preset, "noise": noise, "class": rs[0]["class"],
                "kind": rs[0]["kind"], "n": len(rs),
                "status": {s: dict(_count(r["status"][s] for r in rs))
                           for s in ("candidate", "reference")},
                "n_compared": len(par), "n_pass": int(sum(p["pass"] for p in par)),
                "parity_gate": all(p.get("gate", True) for p in par)}
        if par and rs[0]["kind"] == "ensemble":
            cell.update(max_inclusion_diff=max(p["max_inclusion_diff"] for p in par),
                        max_median_z=max(p["max_median_z"] for p in par),
                        n_ks_reject=sum(p["n_ks_reject"] for p in par),
                        aggregate_support_mismatch=sum(p["aggregate_support_mismatch"]
                                                       for p in par))
        elif par:
            cell.update(support_mismatch=sum(p["support_mismatch"] for p in par),
                        max_rel_fro_diff=max(p["rel_fro_diff"] for p in par),
                        max_abs_diff_common_support=max(p["max_abs_diff_common_support"]
                                                        for p in par))
        cres = [r["constraint_residual"] for r in rs if "constraint_residual" in r]
        if cres:
            cell["max_constraint_residual"] = {
                s: max((c[s] for c in cres if s in c), default=None)
                for s in ("candidate", "reference")}
        for side in ("candidate", "reference"):
            cell[f"{side}_accuracy"] = {m: _med(acc(side, m)) for m in ACC}
            cell[f"{side}_cost"] = {m: _med(cost(side, m)) for m in
                                    ("fit_s_median", "fit_alloc_peak_mb", "peak_rss_mb")}
        out.append(cell)
    return out


def _count(it):
    d = defaultdict(int)
    for v in it:
        d[v] += 1
    return d


def _med(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def _f(v, fmt="{:.3g}"):
    return "—" if v is None else fmt.format(v)


def markdown(doc):
    L = ["# M5c variants: differential comparison with PySINDy 2.1.0", "",
         f"Candidate run `{doc['candidate_run']}`, reference run `{doc['reference_run']}`, "
         f"protocol `{doc['protocol_id']}` (research/m5/M5C_PROTOCOL.md). Generated by "
         "`sindy-bench/tools/m5c_report.py`; numbers per cell are over 3 seeds (median for "
         "accuracy and cost, max for parity).", "",
         "Change class (MASTER_PLAN §6.4): 1 implementation, 2 numerical method, 3 algorithm "
         "or convention. Parity criteria (preregistered, §5): deterministic presets need "
         f"identical support (or mismatches within {CRITERIA['near_threshold_frac']:.0%} of "
         f"the threshold) and relative Frobenius difference <= {CRITERIA['coef_rel_tol']:g}; "
         f"ensembles need max |Δ inclusion| <= {CRITERIA['inclusion_tol']} and median z <= "
         f"{CRITERIA['median_z_tol']} on entries active in >= 50 % of models on both sides.", "",
         "## Parity", "",
         "| preset | noise | class | status cand / ref | pass / compared | support mismatches "
         "| max rel diff | max |Δincl| | max median z | constraint residual cand / ref |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in doc["cells"]:
        st = "/".join(",".join(f"{k}:{v}" for k, v in c["status"][s].items())
                      for s in ("candidate", "reference"))
        cr = c.get("max_constraint_residual") or {}
        gate = "" if c["parity_gate"] else " (class 3, not a gate)"
        L.append(f"| {c['preset']} | {c['noise']} | {c['class']} | {st} | {c['n_pass']}/"
                 f"{c['n_compared']}{gate} | {c.get('support_mismatch', c.get('aggregate_support_mismatch', '—'))} "
                 f"| {_f(c.get('max_rel_fro_diff'))} | {_f(c.get('max_inclusion_diff'))} | "
                 f"{_f(c.get('max_median_z'))} | "
                 f"{_f(cr.get('candidate')) if cr else '—'} / "
                 f"{_f(cr.get('reference')) if cr else '—'} |")
    L += ["", "## Accuracy (evaluator, median over seeds; candidate / reference)", "",
          "| preset | noise | exact recovery | support F1 | coef rel error | deriv NRMSE | "
          "forecast NRMSE h=0.25 | VPT |", "|---|---|---|---|---|---|---|---|"]
    for c in doc["cells"]:
        a, b = c["candidate_accuracy"], c["reference_accuracy"]
        L.append(f"| {c['preset']} | {c['noise']} | " + " | ".join(
            f"{_f(a[m])} / {_f(b[m])}" for m in ("exact_recovery", "support_f1",
                                                 "coef_rel_error", "deriv_nrmse",
                                                 "forecast_nrmse_h0.25", "vpt_mean")) + " |")
    L += ["", "## Cost (median fit wall time, one thread; memory of one extra untimed fit)", "",
          "| preset | noise | fit s cand | fit s ref | ref / cand | alloc peak MB cand / ref | "
          "peak RSS MB cand / ref |", "|---|---|---|---|---|---|---|"]
    for c in doc["cells"]:
        a, b = c["candidate_cost"], c["reference_cost"]
        ratio = (b["fit_s_median"] / a["fit_s_median"]) if a["fit_s_median"] and \
            b["fit_s_median"] else None
        L.append(f"| {c['preset']} | {c['noise']} | {_f(a['fit_s_median'])} | "
                 f"{_f(b['fit_s_median'])} | {_f(ratio, '{:.2f}')} | "
                 f"{_f(a['fit_alloc_peak_mb'])} / {_f(b['fit_alloc_peak_mb'])} | "
                 f"{_f(a['peak_rss_mb'], '{:.0f}')} / {_f(b['peak_rss_mb'], '{:.0f}')} |")
    ci = doc["candidate_internal"]
    L += ["", "## Candidate-internal checks", "",
          f"- Projected ConstrainedSR3 residual <= {CRITERIA['constraint_tol']:g}·max(1, |Ξ|): "
          f"{sum(r['pass'] for r in ci['projected_residuals'])}/{len(ci['projected_residuals'])}"
          f" (max {_f(max((r['residual'] for r in ci['projected_residuals']), default=None))}).",
          f"- Constraint order invariance (feature vs target order, bitwise): "
          f"{sum(r['bitwise_equal_to_target_order'] for r in ci['order_invariance'])}/"
          f"{len(ci['order_invariance'])}.", "",
          "## Failures and differences", ""]
    for key, name in (("addendum_A1_candidate_v1_vs_v2", "A1 candidate v1 vs v2"),
                      ("addendum_A2_reference_v1_vs_v2", "A2 reference v1 vs v2")):
        if key in doc:
            v = doc[key]
            L.insert(L.index("## Failures and differences") - 1,
                     f"- Addendum {name} (bitwise coefficients and coef_list): "
                     f"{v['n_bitwise_identical']}/{v['n_compared']} identical"
                     + (f"; different: {v['different']}" if v["different"] else "") + ".")
    for r in doc["rows"]:
        if r["status"]["candidate"] != "completed" or r["status"]["reference"] != "completed":
            L.append(f"- {r['system']} {r['preset']} noise {r['noise']} seed {r['seed']}: "
                     f"candidate {r['status']['candidate']}, reference {r['status']['reference']}"
                     f" ({(r['reference_failure'] or '')[:120]})")
    for r in doc["rows"]:
        p = r.get("parity")
        if p and not p["pass"] and p.get("gate", True):
            L.append(f"- parity not met: {r['system']} {r['preset']} noise {r['noise']} seed "
                     f"{r['seed']} (class {r['class']}): " + json.dumps(
                         {k: v for k, v in p.items() if k != "near_threshold"})[:300])
        if p and p.get("near_threshold"):
            L.append(f"- support differences {r['system']} {r['preset']} noise {r['noise']} "
                     f"seed {r['seed']}: " + json.dumps(p["near_threshold"])[:400])
    return "\n".join(L) + "\n"


def identity(run_a, run_b):
    """Addendum A checks: coefficients (and coef_list) bitwise equal between two runs for every
    case completed in both."""
    _, a = _load(run_a)
    _, b = _load(run_b)
    n, same, diff = 0, 0, []
    for k in sorted(set(a) & set(b)):
        oa, ob = _out(a[k]), _out(b[k])
        if oa is None or ob is None:
            continue
        n += 1
        eq = oa["terms"] == ob["terms"] and all(
            np.array_equal(oa[f], ob[f]) for f in ("coef", "coef_list") if f in oa or f in ob)
        same += eq
        if not eq:
            diff.append(list(k))
    return {"runs": [run_a, run_b], "n_compared": n, "n_bitwise_identical": same,
            "different": diff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "reports" / "m5c_variants"))
    ap.add_argument("--v1-candidate", help="earlier run of the same cases (Addendum A, A1)")
    ap.add_argument("--v1-reference", help="earlier run of the same cases (Addendum A, A2)")
    a = ap.parse_args()
    cdir, cand = _load(a.candidate)
    rdir, ref = _load(a.reference)
    rows = compare(cand, ref, None)
    pids = {json.loads((d / "config.json").read_text())["protocol"]["protocol_id"]
            for d in (cdir, rdir)}
    doc = {"candidate_run": cdir.name, "reference_run": rdir.name,
           "protocol_id": " / ".join(sorted(pids)), "criteria": CRITERIA,
           "labels": {k: {"class": v[0], "kind": v[1], "expectation": v[2]}
                      for k, v in LABELS.items()},
           "cells": summarize(rows), "rows": rows, "candidate_internal": candidate_internal(cand)}
    if a.v1_candidate:
        doc["addendum_A1_candidate_v1_vs_v2"] = identity(a.v1_candidate, a.candidate)
    if a.v1_reference:
        doc["addendum_A2_reference_v1_vs_v2"] = identity(a.v1_reference, a.reference)
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    out.with_suffix(".md").write_text(markdown(doc))
    print(f"wrote {out}.json and {out}.md")


if __name__ == "__main__":
    main()
