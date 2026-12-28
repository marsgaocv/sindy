"""SINDy-Bench analysis v2 (`bench-analysis-v2`; docs/bench/SINDY_BENCH_PROTOCOL_v2.md §5-§6).

    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/bench_analysis_v2.py \
        --run default=RUN_OR_RESCORE_DIR --run selected=... --run reference=... \
        [--run history=...] [--out results/reports/m7_v2_analysis.json]

Same statistics as bench-analysis-v1 (sindy-bench/tools/bench_analysis.py, unchanged and kept
for the v1 records): unit = dataset seed, per-system estimates first, equal-weight families,
paired contrasts on instances eligible in both settings, stratified cluster bootstrap, sign-flip
test, Holm over P1-P4, BH over the exploratory contrasts. Changes:
* reads the bench-v2 block (`metrics.bench_v2`: reference forecast scale, M7-R6) from a v2 run
  directory or from a rescore directory (sindy-bench/tools/rescore.py);
* forecast metrics (M7-R15): `forecast_failure_rate` (primary: non-finite or shape-mismatched
  trajectories; 1 for a failed case) and `forecast_cap_rate` (finite trajectories whose error
  exceeds CAP; 0 for a failed case, whose trajectories are all failures). Per instance the two
  rates and the within-cap rate partition all eligible trajectories;
* M7-R18: a completed forecasting instance without forecast metrics is `failed` (flag
  `missing_forecast`), never dropped from an aggregate or a paired contrast;
* timeouts flagged `host_induced_suspect` by the v2 runner (harness/case_v2.py) are counted
  separately in the outcome table (they stay failed until quarantined with a reason);
* the `history` setting (m6c_pilot records of the partial-observation and context rows) is
  analysed per arm: `history-default` = H0 (hist-x0) / CX0 (ctx-f*), `history-selected` = HT /
  CXT; a missing arm is a failed instance. (bench-analysis-v1 classified every history record
  as failed because those records carry no `metrics.bench` block.)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "sindy-bench"), str(Path(__file__).resolve().parent)]
import bench_analysis as v1  # noqa: E402
from sindy_bench import bench, bench2  # noqa: E402

ANALYSIS_VERSION = "bench-analysis-v2"
CATALOG = v1.CATALOG                       # v2 reuses the v1 rows and harness case ids
FAILED, DISC, EMPTY_MODEL = v1.FAILED, v1.DISC, v1.EMPTY_MODEL
FC = tuple(f"nrmse_h{h:g}" for h in bench.HORIZONS) + (
    "score", "vpt_mean", "forecast_failure_rate", "forecast_cap_rate")
FC_HISTORY = ("score", "vpt_mean", "forecast_failure_rate", "forecast_cap_rate")
HISTORY_ARMS = {"history-default": {"hist": "H0", "ctx": "CX0"},
                "history-selected": {"hist": "HT", "ctx": "CXT"}}
PRIMARY = v1.PRIMARY
B_BOOT, N_FLIP, RNG_SEED = v1.B_BOOT, v1.N_FLIP, v1.RNG_SEED


def load_dir(d) -> dict:
    """harness case_id -> record from a run directory (verified results) or a rescore output
    directory (cases/*.json). Quarantined records are treated as pending."""
    d = Path(d)
    if (d / "config.json").exists():
        return v1.load_run(d)
    out = {}
    for f in sorted((d / "cases").glob("*.json")):
        r = json.loads(f.read_text())
        if "quarantine" not in r:
            out[r["case"]["case_id"]] = r
    return out


def _charged_fc(metrics=FC) -> dict:
    fc = {k: bench.CAP for k in metrics if k.startswith("nrmse") or k == "score"}
    fc.update({"vpt_mean": 0.0, "forecast_failure_rate": 1.0, "forecast_cap_rate": 0.0})
    return fc


def _flags(rec) -> list[str]:
    t = (rec or {}).get("timings") or {}
    return ["host_induced_suspect"] if t.get("host_induced_suspect") else []


def classify(row, setting, rec):
    """-> (class, discovery or None, forecast or None, completed-only dict or None, flags)."""
    if rec is None:
        return "pending", None, None, None, []
    flags = _flags(rec)
    declared_unsup = str(row["support"].get(setting, "")).startswith("unsupported")
    st = rec["status"]
    if st == "unsupported":
        if declared_unsup:
            return "unsupported", None, None, None, flags
        st = "failed"                                    # undeclared refusal is a failure
        flags.append("undeclared_unsupported")
    b = (rec.get("metrics") or {}).get("bench_v2")
    if st == "completed" and b is None:
        st = "failed"
        flags.append("no_bench_v2_block")
    elif st == "completed" and b.get("coef_finite", 1.0) == 0.0:
        st = "failed"
        flags.append("nonfinite_coefficients")
    elif st == "completed" and row["task"] == "forecasting" and not b.get("forecast"):
        st = "failed"                                    # M7-R18: never silently dropped
        flags.append("missing_forecast")
    if st != "completed":
        return "failed", dict(EMPTY_MODEL), _charged_fc(), None, flags
    disc = {k: float(b[k]) for k in DISC if k in b}
    f = b.get("forecast")
    if not f:
        return "completed", disc, None, None, flags
    fc = {k: float(f[k]) for k in FC if k in f}
    fc["forecast_failure_rate"] = float(f["forecast_nonfinite_rate"])
    fc["forecast_cap_rate"] = float(f["forecast_cap_rate"])
    done = {"completed_score": f.get("completed_score"), "n_completed": f.get("n_completed"),
            "vpt_censored_frac": f.get("vpt_censored_frac")}
    return "completed", disc, fc, done, flags


def classify_history(row, setting, rec):
    """Per-arm instance of a history record (module docstring)."""
    if rec is None:
        return "pending", None, None, None, []
    flags = _flags(rec)
    st = rec["status"]
    arm = HISTORY_ARMS[setting]["hist" if row["condition"].startswith("hist") else "ctx"]
    b = (rec.get("metrics") or {}).get("bench_v2") or {}
    a = (b.get("m6c") or {}).get("arms", {}).get(arm)
    if st == "completed" and (a is None or "score" not in a):
        st = "failed"
        flags.append(f"missing_arm_{arm}")
    if st != "completed":
        return "failed", None, _charged_fc(FC_HISTORY), None, flags
    fc = {"score": float(a["score"]), "vpt_mean": float(a["vpt_mean"]),
          "forecast_failure_rate": float(a["forecast_nonfinite_rate"]),
          "forecast_cap_rate": float(a.get("forecast_cap_rate", 0.0))}
    return "completed", None, fc, {"vpt_censored_frac": a.get("vpt_censored_frac")}, flags


def instances(catalog, records):
    """records: setting -> {harness case_id: record}. Yields one dict per (row, seed, setting)."""
    for row in catalog:
        if row["record"] != "case":
            continue
        for setting, proto in row["protocols"].items():
            if setting not in records:
                continue
            subs = list(HISTORY_ARMS) if setting == "history" else [setting]
            for sub in subs:
                for seed, hid in proto["case_ids"].items():
                    rec = records[setting].get(hid)
                    if setting == "history":
                        cls, disc, fc, done, flags = classify_history(row, sub, rec)
                    else:
                        cls, disc, fc, done, flags = classify(row, sub, rec)
                    yield {"case_id": row["case_id"], "system": row["system"],
                           "family": row["family"], "condition": row["condition"],
                           "task": row["task"], "noise": row["noise"], "seed": int(seed),
                           "setting": sub, "class": cls, "disc": disc, "fc": fc,
                           "completed": done, "flags": flags,
                           "truth": row.get("truth", {}).get("status")}


def _value(inst, metric):
    src = inst["fc"] if metric in FC else inst["disc"]
    if src is None or metric not in src:
        return None
    if metric in DISC and inst["truth"] != "available":
        return None
    return src[metric]


def aggregate(insts, metric, sl=None):
    """Equal-weight hierarchy: system (mean over cells x seeds) -> family -> panel."""
    per_sys, fam_of = defaultdict(list), {}
    for i in insts:
        if i["class"] in ("pending", "unsupported") or (sl and not v1._match(i, sl)):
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
    t = defaultdict(lambda: defaultdict(int))
    for i in insts:
        c = t[(i["setting"], i["system"])]
        c[i["class"]] += 1
        for f in i["flags"]:
            c[f"flag_{f}"] += 1
    out = {}
    for (s, sysn), c in sorted(t.items()):
        elig = c["completed"] + c["failed"]
        out.setdefault(s, {})[sysn] = {**c, "eligible": elig,
                                      "case_failure_rate": c["failed"] / elig if elig else None}
    return out


def paired(insts, metric, a, b, sl, rng=None):
    """bench-analysis-v1 `paired` (same statistics and RNG seed) on the v2 values: each eligible
    instance's v2 value is handed to v1.paired in the slot of a discovery metric."""
    tmp = []
    for i in insts:
        v = None if i["class"] in ("pending", "unsupported") else _value(i, metric)
        if v is not None:
            tmp.append({**i, "disc": {"support_f1": v}, "fc": None, "truth": "available"})
    return v1.paired(tmp, "support_f1", a, b, sl, rng)


def analyse(catalog, records):
    insts = list(instances(catalog, records))
    settings = sorted({i["setting"] for i in insts})
    rep = {"analysis_version": ANALYSIS_VERSION,
           "bench_scoring_version": bench2.BENCH2_SCORING_VERSION, "settings": settings,
           "outcomes": outcome_table(insts), "aggregates": {}, "primary": {}, "exploratory": {}}
    conds = sorted({i["condition"] for i in insts})
    for s in settings:
        si = [i for i in insts if i["setting"] == s]
        rep["aggregates"][s] = {
            f"{c}/{t}/{m}": aggregate(si, m, {"condition": c, "task": t})
            for c in conds for t in ("discovery", "forecasting")
            for m in (("support_f1", "exact_recovery", "coef_err_true_rel") if t == "discovery"
                      else ("score", "vpt_mean", "forecast_failure_rate",
                            "forecast_cap_rate"))}
    prim = [(pid, m, a, b, sl) for pid, m, a, b, sl in PRIMARY if a in settings and
            b in settings]
    res = [paired(insts, m, a, b, sl) for _, m, a, b, sl in prim]
    ps = [r.get("p", 1.0) for r in res]
    for (pid, m, a, b, sl), r, adj in zip(prim, res, v1.holm(ps) if ps else []):
        rep["primary"][pid] = {"metric": m, "contrast": f"{a} - {b}", "slice": sl, **r,
                               "p_holm": adj}
    expl = []
    pairs = [(a, b) for a, b in (("selected", "default"), ("default", "reference"),
                                 ("history-selected", "history-default"))
             if a in settings and b in settings]
    for a, b in pairs:
        for c in conds:
            for t, m in (("discovery", "support_f1"), ("forecasting", "score"),
                         ("forecasting", "forecast_failure_rate")):
                sl = {"condition": c, "task": t}
                if any(p[2:] == (a, b, sl) and p[1] == m for p in prim):
                    continue
                r = paired(insts, m, a, b, sl)
                if r.get("n"):
                    expl.append((f"{a}-{b}/{c}/{t}/{m}", r))
    qs = v1.bh([r["p"] for _, r in expl]) if expl else []
    for (k, r), q in zip(expl, qs):
        rep["exploratory"][k] = {**r, "q_bh": q}
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", default=[],
                    help="setting=RUN_DIR or setting=RESCORE_DIR (repeatable)")
    ap.add_argument("--catalog", default=str(CATALOG))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    records: dict = {}
    for spec in a.run:
        setting, rdir = spec.split("=", 1)
        records.setdefault(setting, {}).update(load_dir(rdir))
    rep = analyse(v1.load_catalog(a.catalog), records)
    text = json.dumps(rep, indent=1, default=float)
    if a.out:
        Path(a.out).write_text(text)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
