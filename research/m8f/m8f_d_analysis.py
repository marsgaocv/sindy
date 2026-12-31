"""M8f Phase D analysis (preregistered in research/m8f/M8F_D_PROTOCOL.md §6-§7).

Usage: python research/m8f/m8f_d_analysis.py RUN_DIR [--out PREFIX]
Writes PREFIX.json and PREFIX.md (default results/m8f/phaseD/m8f_d_analysis).

Statistics reuse the M4 Q-08 helpers (sindy-bench/tools/q08_analysis.py) as in Phase C:
clusters = (system, seed); equal-weight mean over systems of per-system cluster means; 95 %
percentile CIs from a stratified cluster bootstrap (10 000 replicates); two-sided sign-flip
permutation p-values on paired cluster differences (20 000 draws). Supplementary: exact
two-sided binomial sign test on discordant cases (case level, ignores clustering).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench" / "tools"))
from q08_analysis import boot_ci, ew_mean, signflip_p  # noqa: E402

RNG_SEED = 20261231
SYSTEMS = ["burgers", "heat", "ks", "lambda_omega"]
NOISES = [0.0, 0.001, 0.01, 0.05]
SCALES = ["base", "amp0.1", "amp10", "units0.1", "units10"]
ARMS = ["F_fixed0.05", "A_auto", "E_fixed1e-5", "Z_fixed0"]
PRIMARY = ("P1", "A_auto", "F_fixed0.05")
SECONDARY = [("S1", "E_fixed1e-5", "F_fixed0.05"), ("S2", "Z_fixed0", "F_fixed0.05"),
             ("S3", "A_auto", "E_fixed1e-5"), ("S4", "A_auto", "Z_fixed0")]
GUARD = -0.10            # Phase C R3 margin (per-system mean difference, exact recovery)
FAIL_MARGIN = 0.01       # failure-rate guard


def load(run):
    with gzip.open(Path(run) / "cases.jsonl.gz", "rt") as fh:
        return [json.loads(line) for line in fh]


def cluster_table(rows, arm, metric, seeds, flt=None):
    acc = defaultdict(list)
    for r in rows:
        if r["arm"] == arm and (flt is None or flt(r)):
            acc[(r["system"], r["seed"])].append(float(r[metric]))
    t = np.full((len(SYSTEMS), len(seeds)), np.nan)
    for i, s in enumerate(SYSTEMS):
        for j, sd in enumerate(seeds):
            if acc.get((s, sd)):
                t[i, j] = np.mean(acc[(s, sd)])
    return t


def invariance_table(rows, arm, seeds):
    acc = defaultdict(dict)
    for r in rows:
        if r["arm"] == arm:
            acc[(r["system"], r["seed"], r["noise"])][r["scale"]] = r.get("support")
    t = np.full((len(SYSTEMS), len(seeds)), np.nan)
    for i, s in enumerate(SYSTEMS):
        for j, sd in enumerate(seeds):
            v = []
            for nz in NOISES:
                cell = acc.get((s, sd, nz), {})
                sups = {cell.get(sc) for sc in SCALES}
                v.append(float(len(cell) == len(SCALES) and len(sups) == 1 and None not in sups))
            t[i, j] = np.mean(v)
    return t


def contrast(t1, t0, rng):
    d = t1 - t0
    return dict(estimate=ew_mean(d), ci=boot_ci(d, rng), p=signflip_p(d, rng),
                per_system={s: float(np.nanmean(d[i])) for i, s in enumerate(SYSTEMS)})


def sign_test(rows, a1, a0):
    key = lambda r: (r["system"], r["seed"], r["noise"], r["scale"])  # noqa: E731
    e0 = {key(r): r["exact"] for r in rows if r["arm"] == a0}
    b = c = 0
    for r in rows:
        if r["arm"] == a1 and key(r) in e0:
            b += int(r["exact"] == 1 and e0[key(r)] == 0)
            c += int(r["exact"] == 0 and e0[key(r)] == 1)
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return dict(a1_only=b, a0_only=c, p_two_sided=p)


def cell_means(rows, arms, key, metric="exact"):
    out = {}
    for arm in arms:
        acc = defaultdict(list)
        for r in rows:
            if r["arm"] == arm:
                acc[key(r)].append(float(r[metric]))
        out[arm] = {k: float(np.mean(v)) for k, v in acc.items()}
    return out


def analyse(run):
    allrows = load(run)
    rows = [r for r in allrows if "arm" in r]
    gen_fail = [r for r in allrows if r.get("status") == "generator_failed"]
    seeds = sorted({r["seed"] for r in rows})
    rng = np.random.default_rng(RNG_SEED)
    res = dict(run=str(run), n_rows=len(rows), seeds=[seeds[0], seeds[-1], len(seeds)],
               generator_failures=[(r["system"], r["seed"], r["error"]) for r in gen_fail])
    mets = ("exact", "f1", "coef_err_mean", "fp", "fn", "t_sel_s")
    tabs = {(a, m): cluster_table(rows, a, m, seeds) for a in ARMS for m in mets}
    res["overall"] = {a: dict(
        exact=ew_mean(tabs[a, "exact"]), exact_ci=boot_ci(tabs[a, "exact"], rng),
        f1=ew_mean(tabs[a, "f1"]), coef_err_mean=ew_mean(tabs[a, "coef_err_mean"]),
        false_terms=ew_mean(tabs[a, "fp"]), missed_terms=ew_mean(tabs[a, "fn"]),
        failures=sum(1 for r in rows if r["arm"] == a and r["status"] != "ok"),
        failure_rate=float(np.mean([r["status"] != "ok" for r in rows if r["arm"] == a])),
        n=sum(1 for r in rows if r["arm"] == a),
        sel_time_ms_median=1e3 * float(np.median([r["t_sel_s"] for r in rows
                                                  if r["arm"] == a and "t_sel_s" in r])),
        n_candidates=sorted({r.get("n_candidates") for r in rows
                             if r["arm"] == a and r.get("n_candidates")}))
        for a in ARMS}
    cid, a1, a0 = PRIMARY
    prim = dict(arms=[a1, a0], **contrast(tabs[a1, "exact"], tabs[a0, "exact"], rng),
                sign_test=sign_test(rows, a1, a0))
    for m in ("f1", "coef_err_mean", "fp", "fn"):
        prim[m] = contrast(tabs[a1, m], tabs[a0, m], rng)
    res["primary"] = prim
    res["secondary"] = {c: dict(arms=[x, y], **contrast(tabs[x, "exact"], tabs[y, "exact"], rng),
                                sign_test=sign_test(rows, x, y),
                                f1=contrast(tabs[x, "f1"], tabs[y, "f1"], rng)["estimate"],
                                coef_err_mean=contrast(tabs[x, "coef_err_mean"],
                                                       tabs[y, "coef_err_mean"], rng)["estimate"])
                        for c, x, y in SECONDARY}
    # per system x noise contrast A - F
    res["primary_by_system_noise"] = {}
    for s in SYSTEMS:
        for nz in NOISES:
            flt = (lambda r, s=s, nz=nz: r["system"] == s and r["noise"] == nz)
            d = cluster_table(rows, a1, "exact", seeds, flt) - cluster_table(rows, a0, "exact",
                                                                             seeds, flt)
            res["primary_by_system_noise"][f"{s}|{nz}"] = float(np.nanmean(d[SYSTEMS.index(s)]))
    for nm, key in (("by_system_noise", lambda r: f"{r['system']}|{r['noise']}"),
                    ("by_system_scale", lambda r: f"{r['system']}|{r['scale']}")):
        res[nm] = {m: cell_means(rows, ARMS, key, m) for m in ("exact", "f1", "coef_err_mean",
                                                                 "fp", "fn")}
    inv = {a: invariance_table(rows, a, seeds) for a in ARMS}
    res["invariance"] = {a: ew_mean(inv[a]) for a in ARMS}
    # chosen alphas (arm A) and thresholds (all arms; tau / oracle tau is evaluator-side)
    res["alpha_chosen"] = {
        "overall": dict(Counter(str(r["alpha"]) for r in rows
                                if r["arm"] == "A_auto" and r["status"] == "ok")),
        "by_system": {s: dict(Counter(str(r["alpha"]) for r in rows if r["arm"] == "A_auto" and
                                      r["status"] == "ok" and r["system"] == s))
                      for s in SYSTEMS},
        "by_noise": {str(nz): dict(Counter(str(r["alpha"]) for r in rows
                                           if r["arm"] == "A_auto" and r["status"] == "ok" and
                                           r["noise"] == nz)) for nz in NOISES}}
    res["tau_over_oracle_median"] = {
        a: {s: float(np.median([r["tau"] / r["tau_oracle"] for r in rows
                                if r["arm"] == a and r["status"] == "ok" and r["system"] == s]))
            for s in SYSTEMS} for a in ARMS}
    jobs = {(r["system"], r["seed"]): (r["t_job_s"], r["t_gen_s"]) for r in rows}
    res["cost"] = dict(cpu_s_jobs=sum(v[0] for v in jobs.values()),
                       cpu_s_generation=sum(v[1] for v in jobs.values()),
                       cpu_s_rows=sum(r["t_rows_s"] for r in rows
                                      if r["arm"] == "F_fixed0.05" and "t_rows_s" in r),
                       cpu_s_selection_by_arm={a: sum(r.get("t_sel_s", 0.0) for r in rows
                                                      if r["arm"] == a) for a in ARMS})
    # preregistered decision (§7)
    fr = {a: res["overall"][a]["failure_rate"] for a in ARMS}
    d1 = prim["estimate"] > 0 and prim["p"] < 0.05
    d2 = min(prim["per_system"].values()) >= GUARD
    d3 = fr["A_auto"] <= fr["F_fixed0.05"] + FAIL_MARGIN
    verdict = ("offer opt-in" if d1 and d2 and d3 else
               "no: worse than fixed" if prim["ci"][1] < 0 else "not shown")
    res["decision"] = dict(D1_better_p05=bool(d1), D2_guard_no_system_below_minus10pp=bool(d2),
                           D3_failure_rate=bool(d3), verdict=verdict,
                           simpler_fixed_alpha_at_least_as_good=bool(
                               max(res["secondary"]["S1"]["estimate"],
                                   res["secondary"]["S2"]["estimate"]) >= prim["estimate"]))
    return res


def pct(x):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def write_md(res, path):
    L = [f"# M8f Phase D analysis output\n\nrun: `{res['run']}`; rows {res['n_rows']}; seeds "
         f"{res['seeds']}; generator failures {len(res['generator_failures'])}\n",
         "## Overall (equal weight over systems)\n",
         "| arm | exact % | 95 % CI | F1 | mean coef rel err | false terms | missed terms | "
         "failures (rate) | n | candidates | median selection ms |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for a, v in res["overall"].items():
        L.append(f"| {a} | {pct(v['exact'])} | [{pct(v['exact_ci'][0])}, {pct(v['exact_ci'][1])}]"
                 f" | {v['f1']:.3f} | {v['coef_err_mean']:.3g} | {v['false_terms']:.2f} | "
                 f"{v['missed_terms']:.2f} | {v['failures']} ({pct(v['failure_rate'])} %) | "
                 f"{v['n']} | {v['n_candidates']} | {v['sel_time_ms_median']:.1f} |")
    p = res["primary"]
    ps = "/".join(f"{100 * p['per_system'][s]:+.1f}" for s in SYSTEMS)
    L += ["\n## Primary contrast P1: A_auto − F_fixed0.05 (exact recovery)\n",
          f"estimate {100 * p['estimate']:+.1f} pp, 95 % CI [{100 * p['ci'][0]:+.1f}, "
          f"{100 * p['ci'][1]:+.1f}], sign-flip p = {p['p']:.4g}; per system "
          f"(burgers/heat/ks/lambda_omega) {ps}; case-level sign test {p['sign_test']}\n",
          "| metric | estimate | 95 % CI | p |", "|---|---|---|---|"]
    for m in ("f1", "coef_err_mean", "fp", "fn"):
        v = p[m]
        L.append(f"| {m} | {v['estimate']:+.4f} | [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | "
                 f"{v['p']:.4g} |")
    L += ["\n## Secondary contrasts (exact recovery, pp; descriptive)\n",
          "| id | contrast | estimate | 95 % CI | p | per system | sign test | ΔF1 | Δcoef err |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c, v in res["secondary"].items():
        ps = "/".join(f"{100 * v['per_system'][s]:+.1f}" for s in SYSTEMS)
        st = v["sign_test"]
        L.append(f"| {c} | {v['arms'][0]} − {v['arms'][1]} | {100 * v['estimate']:+.1f} | "
                 f"[{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] | {v['p']:.4g} | {ps} | "
                 f"{st['a1_only']}:{st['a0_only']} p={st['p_two_sided']:.3g} | "
                 f"{v['f1']:+.3f} | {v['coef_err_mean']:+.3f} |")
    L += ["\n## A − F by system × noise (exact, pp)\n", "| system | " +
          " | ".join(str(n) for n in NOISES) + " |", "|---|" + "---|" * len(NOISES)]
    for s in SYSTEMS:
        L.append(f"| {s} | " + " | ".join(f"{100 * res['primary_by_system_noise'][f'{s}|{nz}']:+.1f}"
                                          for nz in NOISES) + " |")
    for nm, cols in (("by_system_noise", NOISES), ("by_system_scale", SCALES)):
        for m in ("exact", "f1", "fp", "fn"):
            tab = res[nm][m]
            L += [f"\n## {m} ({'%' if m == 'exact' else 'mean'}), {nm.replace('_', ' ')}\n",
                  "| system | level | " + " | ".join(ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
            for s in SYSTEMS:
                for c in cols:
                    k = f"{s}|{c}"
                    L.append(f"| {s} | {c} | " + " | ".join(
                        pct(tab[a].get(k)) if m == "exact" else f"{tab[a].get(k, np.nan):.3f}"
                        for a in ARMS) + " |")
    L += ["\n## Support invariance across the 5 scale cells (%)\n", "```",
          json.dumps({a: pct(v) for a, v in res["invariance"].items()}), "```",
          "\n## Chosen alpha (arm A)\n", "```", json.dumps(res["alpha_chosen"], indent=1), "```",
          "\n## Median chosen tau / oracle tau (evaluator side)\n", "```",
          json.dumps(res["tau_over_oracle_median"], indent=1), "```",
          "\n## Cost\n", "```", json.dumps(res["cost"], indent=1), "```",
          "\n## Preregistered decision\n", "```", json.dumps(res["decision"], indent=1), "```"]
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=str(ROOT / "results/m8f/phaseD/m8f_d_analysis"))
    args = ap.parse_args()
    res = analyse(Path(args.run))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(res, indent=1))
    write_md(res, args.out + ".md")
    print(json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
