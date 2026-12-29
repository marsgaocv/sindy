"""Analysis for the M8a follow-up F1 randomized multi-arm timing (research/m8a/M8A_F1_PROTOCOL.md §5).

    python sindy-bench/tools/m8a_multiarm_analyze.py DIR --ref M7 [--ref A5] --out DIR/analysis

For each case and each (arm, reference) pair: per-block ratio r_b = median_s(arm, b) / median_s(ref, b);
point estimate = geometric mean of r_b; 95 % percentile bootstrap CI over blocks (10 000 resamples,
seed 0); Wilcoxon signed-rank p on log r_b, Holm-adjusted over all (case, arm) pairs of a reference.
Verdict: `slower` if CI low > 1 and point >= 1.05; `faster` if CI high < 1 and point <= 0.95; else
`no_detectable_change`. The original M8a rule (every block ratio > 1 and median >= 1.05 → slower,
mirror for faster) is reported alongside for continuity.

Interference: a run is `interfered` if sibling CPU busy > 0.10, host busy > 0.50, max 1-min load > 20,
or the run failed. Primary analysis uses all blocks; the sensitivity analysis drops every block that
contains an interfered run. CPU frequency (ondemand governor) is not an exclusion criterion: it is
reported as a covariate (median run-mean frequency per arm; Spearman correlation between run-mean
frequency and the run's median time, per case).

Process-mode analysis (focused runs): for each case, slow-mode threshold = 1.2 x the 10th percentile
of per-run medians pooled over arms; slow-mode fraction per arm; Fisher exact test of each arm vs ref.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
from scipy import stats as sst


def load(d: Path):
    runs = [json.loads(l) for l in (d / "runs.jsonl").read_text().splitlines()]
    meta = json.loads((d / "meta.json").read_text())
    return runs, meta


def interference(runs):
    fm = [r["monitor"]["freq_khz_mean"] for r in runs if r["monitor"].get("freq_khz_mean")]
    med_f = statistics.median(fm) if fm else None
    for r in runs:
        m = r["monitor"]
        why = []
        if (m.get("busy_sibling") or 0) > 0.10:
            why.append("sibling_busy")
        if (m.get("busy_host") or 0) > 0.50:
            why.append("host_busy")
        if max(m["load_before"][0], m["load_after"][0]) > 20:
            why.append("load")
        if m.get("exit") != 0:
            why.append("run_failed")
        r["interfered"] = why
    return med_f


def holm(ps):
    idx = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def compare(runs, arms, ref, blocks):
    by = {(r["block"], r["arm"]): r for r in runs}
    cases = sorted({c for r in runs for c in r["cases"]})
    rng = np.random.default_rng(0)
    rows = []
    for arm in arms:
        if arm == ref:
            continue
        for c in cases:
            rb = []
            for b in blocks:
                x, y = by.get((b, arm)), by.get((b, ref))
                if x and y and c in x["cases"] and c in y["cases"]:
                    rb.append(x["cases"][c]["median_s"] / y["cases"][c]["median_s"])
            if len(rb) < 3:
                rows.append({"case": c, "arm": arm, "n": len(rb), "verdict": "insufficient"})
                continue
            lr = np.log(rb)
            boot = np.exp(rng.choice(lr, (10000, len(lr))).mean(1))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            point = float(np.exp(lr.mean()))
            try:
                p = float(sst.wilcoxon(lr).pvalue)
            except ValueError:
                p = 1.0
            v = ("slower" if lo > 1 and point >= 1.05 else
                 "faster" if hi < 1 and point <= 0.95 else "no_detectable_change")
            med = statistics.median(rb)
            orig = ("slower" if all(x > 1 for x in rb) and med >= 1.05 else
                    "faster" if all(x < 1 for x in rb) and med <= 0.95 else "")
            rows.append({"case": c, "arm": arm, "n": len(rb), "geomean": point, "ci95": [float(lo), float(hi)],
                         "median": med, "min": min(rb), "max": max(rb), "p": p, "verdict": v,
                         "original_rule": orig})
    ok = [r for r in rows if "p" in r]
    for r, a in zip(ok, holm([r["p"] for r in ok])):
        r["p_holm"] = a
    return rows


def modes(runs, arms, ref):
    cases = sorted({c for r in runs for c in r["cases"]})
    out = []
    for c in cases:
        meds = [r["cases"][c]["median_s"] for r in runs if c in r["cases"]]
        thr = 1.2 * float(np.percentile(meds, 10))
        cnt = {}
        for arm in arms:
            v = [r["cases"][c]["median_s"] for r in runs if r["arm"] == arm and c in r["cases"]]
            cnt[arm] = (sum(x > thr for x in v), len(v))
        row = {"case": c, "threshold_s": thr, "slow": {k: f"{s}/{n}" for k, (s, n) in cnt.items()}}
        s0, n0 = cnt[ref]
        row["fisher_p_vs_ref"] = {k: float(sst.fisher_exact([[s, n - s], [s0, n0 - s0]])[1])
                                  for k, (s, n) in cnt.items() if k != ref}
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ref", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", action="store_true")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    runs, meta = load(d)
    med_f = interference(runs)
    arms = sorted(meta["arms"])
    blocks = sorted({r["block"] for r in runs})
    bad = sorted({r["block"] for r in runs if r["interfered"]})
    clean = [b for b in blocks if b not in bad]
    res = {"meta": meta, "median_run_freq_khz": med_f, "blocks": blocks, "interfered_blocks": bad,
           "interfered_runs": [{"block": r["block"], "arm": r["arm"], "why": r["interfered"]}
                               for r in runs if r["interfered"]],
           "monitor": {arm: {k: statistics.median([r["monitor"][k] for r in runs
                                                   if r["arm"] == arm and r["monitor"].get(k) is not None] or [float("nan")])
                             for k in ("busy_sibling", "busy_host", "freq_khz_mean", "wall_s")} for arm in arms},
           "primary": {}, "sensitivity": {}}
    for ref in a.ref:
        res["primary"][ref] = compare(runs, arms, ref, blocks)
        res["sensitivity"][ref] = compare(runs, arms, ref, clean)
    cases = sorted({c for r in runs for c in r["cases"]})
    res["freq_covariate"] = {}
    for c in cases:
        pts = [(r["monitor"]["freq_khz_mean"], r["cases"][c]["median_s"]) for r in runs
               if c in r["cases"] and r["monitor"].get("freq_khz_mean")]
        if len(pts) >= 5:
            rho, p = sst.spearmanr([x for x, _ in pts], [y for _, y in pts])
            res["freq_covariate"][c] = {"spearman_rho": float(rho), "p": float(p), "n": len(pts)}
    if a.modes:
        res["modes"] = modes(runs, arms, a.ref[0])
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "analysis.json").write_text(json.dumps(res, indent=1))
    lines = [f"# {d.name}: randomized multi-arm timing", "",
             f"Blocks {len(blocks)}; interfered blocks {bad or 'none'}; median run frequency {med_f} kHz.", ""]
    for ref in a.ref:
        for label, key in (("primary (all blocks)", "primary"), (f"sensitivity ({len(clean)} clean blocks)", "sensitivity")):
            lines += [f"## vs {ref}: {label}", "", "| case | arm | n | geomean | 95% CI | p_holm | verdict | orig. rule |",
                      "|---|---|---|---|---|---|---|---|"]
            for r in res[key][ref]:
                if "geomean" in r:
                    lines.append(f"| {r['case']} | {r['arm']} | {r['n']} | {r['geomean']:.3f} | "
                                 f"{r['ci95'][0]:.3f}–{r['ci95'][1]:.3f} | {r.get('p_holm', float('nan')):.3g} | "
                                 f"{r['verdict']} | {r['original_rule']} |")
            lines.append("")
    if a.modes:
        lines += ["## process modes", "", "| case | threshold s | slow runs per arm | Fisher p vs ref |", "|---|---|---|---|"]
        for r in res["modes"]:
            lines.append(f"| {r['case']} | {r['threshold_s']:.4f} | {r['slow']} | "
                         + ", ".join(f"{k} {v:.3g}" for k, v in r["fisher_p_vs_ref"].items()) + " |")
    (o / "analysis.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
