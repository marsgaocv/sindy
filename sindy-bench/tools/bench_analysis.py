"""Frozen SINDy-Bench analysis (analysis version `bench-analysis-v1`; protocol §7-§8).

    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/bench_analysis.py \
        --run default=results/runs/R...-m7-baseline-default-v1-candidate-xxxx \
        --run selected=results/runs/R... --run reference=results/runs/R... \
        [--out results/reports/m7_baseline_analysis.json]

Joins the case records of each setting's run(s) with research/bench/case_catalog_v1.jsonl by the
harness case ids the catalog lists, classifies every declared instance, charges failures and
aggregates per system first, then with equal weight per family and over families.

Outcome classes per (row, seed, setting): pending (no record: never interpolated), unsupported
(declared in the catalog; outside every error aggregate, reported as coverage), failed (status
failed / timeout / rejected / interrupted, adapter contract error, non-finite coefficients, or
an undeclared refusal) and completed. Within a completed forecast case each forecast trajectory
is completed, censored (VPT never crossed) or failed (bench-v1).
Charging (eligible = every non-pending instance not declared unsupported): a failed discovery
counts as the empty model (precision = recall = F1 = exact = 0, coef_err_true_rel = 1,
coef_err_false_abs = 0); a failed forecast case has every nRMSE and the score = CAP, VPT = 0,
failure and divergence rates = 1. Completed-case values are reported separately.
Statistics: unit = dataset seed (cluster of all cells of one seed within a system); estimates
per system = mean over its cells and seeds; family = equal-weight mean over its systems; panel =
equal-weight mean over families. Paired contrasts on instances eligible in both settings; 95 %
CI from a stratified cluster bootstrap (seeds resampled within each system, B = 2000, RNG seed
20261228); two-sided sign-flip test over (system, seed) clusters (10 000 flips); Holm over the
predeclared primary contrasts, Benjamini-Hochberg q-values over the exploratory ones.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "sindy-bench")]
from sindy_bench import bench  # noqa: E402

ANALYSIS_VERSION = "bench-analysis-v1"
CATALOG = ROOT / "research" / "bench" / "case_catalog_v1.jsonl"
FAILED = {"failed", "timeout", "rejected", "interrupted"}
DISC = ("support_precision", "support_recall", "support_f1", "exact_recovery",
        "coef_err_true_rel", "coef_err_false_abs", "n_active")
EMPTY_MODEL = {"support_precision": 0.0, "support_recall": 0.0, "support_f1": 0.0,
               "exact_recovery": 0.0, "coef_err_true_rel": 1.0, "coef_err_false_abs": 0.0,
               "n_active": 0.0}
FC = tuple(f"nrmse_h{h:g}" for h in bench.HORIZONS) + ("score", "vpt_mean", "failure_rate",
                                                         "divergence_rate")
B_BOOT, N_FLIP, RNG_SEED = 2000, 10000, 20261228

# Predeclared primary contrasts: (id, metric, setting A, setting B, slice) with estimate A - B.
PRIMARY = [
    ("P1", "score", "selected", "default", {"condition": "core-correct", "task": "forecasting"}),
    ("P2", "support_f1", "selected", "default", {"condition": "core-correct",
                                                 "task": "discovery"}),
    ("P3", "support_f1", "default", "reference", {"condition": "core-correct",
                                                  "task": "discovery"}),
    ("P4", "score", "default", "reference", {"condition": "core-correct",
                                             "task": "forecasting"}),
]


def load_catalog(path=CATALOG):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_run(rdir):
    """harness case_id -> case record (quarantined records are treated as pending)."""
    from harness import runs
    out = {}
    for r in runs.results(Path(rdir)):
        if "quarantine" not in r:
            out[r["case"]["case_id"]] = r
    return out


def classify(row, setting, rec):
    """-> (class, discovery metrics or None, forecast metrics or None, completed-only dict)."""
    if rec is None:
        return "pending", None, None, None
    declared_unsup = str(row["support"].get(setting, "")).startswith("unsupported")
    st = rec["status"]
    if st == "unsupported":
        if declared_unsup:
            return "unsupported", None, None, None
        st = "failed"                                    # undeclared refusal is a failure
    b = (rec.get("metrics") or {}).get("bench")
    if st == "completed" and (b is None or b.get("coef_finite", 1.0) == 0.0):
        st = "failed"
    if st in FAILED or st != "completed":
        disc = dict(EMPTY_MODEL)
        fc = {k: bench.CAP for k in FC if k.startswith("nrmse") or k == "score"}
        fc.update({"vpt_mean": 0.0, "failure_rate": 1.0, "divergence_rate": 1.0})
        return "failed", disc, fc, None
    disc = {k: float(b[k]) for k in DISC if k in b}
    f = b.get("forecast")
    fc = {k: float(f[k]) for k in FC if f is not None and k in f} if f else None
    done = {"completed_score": f.get("completed_score"), "n_completed": f.get("n_completed"),
            "vpt_censored_frac": f.get("vpt_censored_frac")} if f else None
    return "completed", disc, fc, done


def instances(catalog, records):
    """records: setting -> {harness case_id: record}. Yields one dict per (row, seed, setting)."""
    for row in catalog:
        if row["record"] != "case":
            continue
        for setting, proto in row["protocols"].items():
            if setting not in records:
                continue
            for seed, hid in proto["case_ids"].items():
                cls, disc, fc, done = classify(row, setting, records[setting].get(hid))
                yield {"case_id": row["case_id"], "system": row["system"],
                       "family": row["family"], "condition": row["condition"],
                       "task": row["task"], "noise": row["noise"], "seed": int(seed),
                       "setting": setting, "class": cls, "disc": disc, "fc": fc,
                       "completed": done, "truth": row.get("truth", {}).get("status")}


def _value(inst, metric):
    src = inst["fc"] if metric in FC else inst["disc"]
    if src is None or metric not in src:
        return None
    if metric in DISC and inst["truth"] != "available":
        return None
    return src[metric]


def _match(inst, sl):
    return all(inst.get(k) == v for k, v in sl.items())


def aggregate(insts, metric, sl=None):
    """Equal-weight hierarchy: system (mean over cells x seeds) -> family -> panel."""
    per_sys = defaultdict(list)
    fam_of = {}
    for i in insts:
        if i["class"] in ("pending", "unsupported") or (sl and not _match(i, sl)):
            continue
        v = _value(i, metric)
        if v is not None:
            per_sys[i["system"]].append(v)
            fam_of[i["system"]] = i["family"]
    sys_est = {s: float(np.mean(v)) for s, v in per_sys.items()}
    fam = defaultdict(list)
    for s, v in sys_est.items():
        fam[fam_of[s]].append(v)
    fam_est = {f: float(np.mean(v)) for f, v in fam.items()}
    return {"system": sys_est, "family": fam_est,
            "panel": float(np.mean(list(fam_est.values()))) if fam_est else None,
            "n": {s: len(v) for s, v in per_sys.items()}}


def outcome_table(insts):
    """Counts of every outcome class and failure rates over all eligible instances."""
    t = defaultdict(lambda: defaultdict(int))
    for i in insts:
        t[(i["setting"], i["system"])][i["class"]] += 1
    out = {}
    for (s, sysn), c in sorted(t.items()):
        elig = c["completed"] + c["failed"]
        out.setdefault(s, {})[sysn] = {**c, "eligible": elig,
                                      "case_failure_rate": c["failed"] / elig if elig else None}
    return out


def paired(insts, metric, a, b, sl, rng=None):
    """Paired contrast A - B on instances eligible (completed or failed) in both settings."""
    rng = np.random.default_rng(RNG_SEED) if rng is None else rng
    key = lambda i: (i["case_id"], i["seed"])  # noqa: E731
    va, vb = {}, {}
    for i in insts:
        if i["class"] in ("pending", "unsupported") or not _match(i, sl):
            continue
        v = _value(i, metric)
        if v is None:
            continue
        (va if i["setting"] == a else vb if i["setting"] == b else {})[key(i)] = (v, i)
    common = sorted(set(va) & set(vb))
    if not common:
        return {"n": 0}
    cl = defaultdict(list)                                # (system, seed) -> differences
    fam_of = {}
    for k in common:
        (x, i), (y, _) = va[k], vb[k]
        cl[(i["system"], i["seed"])].append(x - y)
        fam_of[i["system"]] = i["family"]
    clusters = {k: float(np.mean(v)) for k, v in cl.items()}
    by_sys = defaultdict(dict)
    for (s, seed), v in clusters.items():
        by_sys[s][seed] = v

    def panel_of(sysvals):
        fam = defaultdict(list)
        for s, v in sysvals.items():
            fam[fam_of[s]].append(v)
        return float(np.mean([np.mean(v) for v in fam.values()]))
    est = panel_of({s: np.mean(list(d.values())) for s, d in by_sys.items()})
    boots = []
    for _ in range(B_BOOT):
        sv = {}
        for s, d in by_sys.items():
            vals = np.array(list(d.values()))
            sv[s] = float(rng.choice(vals, size=vals.size, replace=True).mean())
        boots.append(panel_of(sv))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # sign-flip: each (system, seed) cluster's difference flips independently
    keys = list(clusters)
    vals = np.array([clusters[k] for k in keys])
    w = np.zeros(len(keys))
    fam_sys = defaultdict(set)
    for s in by_sys:
        fam_sys[fam_of[s]].add(s)
    nf = len(fam_sys)
    for j, (s, _) in enumerate(keys):
        w[j] = 1.0 / nf / len(fam_sys[fam_of[s]]) / len(by_sys[s])
    obs = float(w @ vals)
    flips = rng.choice([-1.0, 1.0], size=(N_FLIP, len(keys)))
    null = flips @ (w * vals)
    p = float((np.sum(np.abs(null) >= abs(obs) - 1e-15) + 1) / (N_FLIP + 1))
    return {"n": len(common), "n_clusters": len(keys), "estimate": est, "ci95": [lo, hi],
            "p": p, "per_system": {s: float(np.mean(list(d.values()))) for s, d in
                                   by_sys.items()}}


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, j in enumerate(order):
        run = max(run, (len(ps) - r) * ps[j])
        adj[j] = min(1.0, run)
    return adj.tolist()


def bh(ps):
    n = len(ps)
    order = np.argsort(ps)[::-1]
    q, run = np.empty(n), 1.0
    for r, j in enumerate(order):
        run = min(run, ps[j] * n / (n - r))
        q[j] = run
    return q.tolist()


def analyse(catalog, records):
    insts = list(instances(catalog, records))
    rep = {"analysis_version": ANALYSIS_VERSION, "bench_scoring_version":
           bench.BENCH_SCORING_VERSION, "settings": sorted(records),
           "outcomes": outcome_table(insts), "aggregates": {}, "primary": {}, "exploratory": {}}
    conds = sorted({i["condition"] for i in insts})
    for s in sorted(records):
        si = [i for i in insts if i["setting"] == s]
        rep["aggregates"][s] = {
            f"{c}/{t}/{m}": aggregate(si, m, {"condition": c, "task": t})
            for c in conds for t in ("discovery", "forecasting")
            for m in (("support_f1", "exact_recovery", "coef_err_true_rel") if t == "discovery"
                      else ("score", "vpt_mean", "failure_rate"))}
    prim = [(pid, m, a, b, sl) for pid, m, a, b, sl in PRIMARY if a in records and b in records]
    res = [paired(insts, m, a, b, sl) for _, m, a, b, sl in prim]
    ps = [r.get("p", 1.0) for r in res]
    for (pid, m, a, b, sl), r, adj in zip(prim, res, holm(ps) if ps else []):
        rep["primary"][pid] = {"metric": m, "contrast": f"{a} - {b}", "slice": sl, **r,
                               "p_holm": adj}
    expl = []
    pairs = [(a, b) for a, b in (("selected", "default"), ("default", "reference"))
             if a in records and b in records]
    for a, b in pairs:
        for c in conds:
            for t, m in (("discovery", "support_f1"), ("forecasting", "score")):
                sl = {"condition": c, "task": t}
                if any(p[2:] == (a, b, sl) and p[1] == m for p in prim):
                    continue
                r = paired(insts, m, a, b, sl)
                if r.get("n"):
                    expl.append((f"{a}-{b}/{c}/{t}/{m}", r))
    qs = bh([r["p"] for _, r in expl]) if expl else []
    for (k, r), q in zip(expl, qs):
        rep["exploratory"][k] = {**r, "q_bh": q}
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", default=[], help="setting=RUN_DIR (repeatable)")
    ap.add_argument("--catalog", default=str(CATALOG))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    records: dict = {}
    for spec in a.run:
        setting, rdir = spec.split("=", 1)
        records.setdefault(setting, {}).update(load_run(rdir))
    rep = analyse(load_catalog(a.catalog), records)
    text = json.dumps(rep, indent=1, default=float)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
