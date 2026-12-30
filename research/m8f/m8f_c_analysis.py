"""M8f Phase C analysis (preregistered in research/m8f/M8F_C_PROTOCOL.md §6-§7).

Usage: python research/m8f/m8f_c_analysis.py RUN_DIR [--out PREFIX]
Writes PREFIX.json and PREFIX.md (default research/m8f/results/m8f_c_analysis).

Statistics reuse the M4 Q-08 helpers (sindy-bench/tools/q08_analysis.py): clusters = (system,
seed); equal-weight mean over systems of per-system cluster means; 95 % percentile CIs from a
stratified cluster bootstrap (10 000 replicates); two-sided sign-flip permutation p-values on
paired cluster differences (20 000 draws); Holm-Bonferroni at 0.05 over the primary family.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench" / "tools"))
from q08_analysis import boot_ci, ew_mean, holm, signflip_p  # noqa: E402

RNG_SEED = 20261230
SYSTEMS = ["burgers", "heat", "ks", "lambda_omega"]
NOISES = [0.0, 0.001, 0.01, 0.05]
SCALES = ["base", "amp0.1", "amp10", "units0.1", "units10"]
WEAK_ARMS = ["A_default", "B1_rel0.05", "B2_rel1e-3", "C1_norm_phys", "C1b_norm_phys_1e-3",
             "C2_norm_normalized", "D_valsel", "E_fixed1e-5", "F_alpha0"]
STRONG_ARMS = ["A_default", "C1_norm_phys", "E_fixed1e-5", "F_alpha0"]
PRIMARY = [("P1", "C1_norm_phys", "A_default"), ("P2", "B2_rel1e-3", "A_default"),
           ("P3", "D_valsel", "A_default"), ("P4", "C1_norm_phys", "E_fixed1e-5"),
           ("P5", "D_valsel", "E_fixed1e-5")]
SECONDARY = [("S1", "F_alpha0", "A_default"), ("S2", "C1b_norm_phys_1e-3", "A_default"),
             ("S3", "B1_rel0.05", "A_default"), ("S4", "C2_norm_normalized", "A_default"),
             ("S5", "B2_rel1e-3", "E_fixed1e-5"), ("S6", "D_valsel", "F_alpha0"),
             ("S7", "C1b_norm_phys_1e-3", "F_alpha0"), ("S8", "E_fixed1e-5", "F_alpha0")]
CANDIDATES = [("C1_norm_phys", "P1", "P4"), ("B2_rel1e-3", "P2", "S5"),
              ("D_valsel", "P3", "P5")]


def load(run):
    rows = []
    with gzip.open(Path(run) / "cases.jsonl.gz", "rt") as fh:
        for line in fh:
            rows.append(json.loads(line))
    return rows


def cluster_table(rows, form, arm, metric, seeds, cell_filter=None):
    """(S, K) per-cluster mean of metric over the cells of (system, seed)."""
    acc = defaultdict(list)
    for r in rows:
        if r.get("form") == form and r.get("arm") == arm and (cell_filter is None or
                                                              cell_filter(r)):
            acc[(r["system"], r["seed"])].append(float(r[metric]))
    t = np.full((len(SYSTEMS), len(seeds)), np.nan)
    for i, s in enumerate(SYSTEMS):
        for j, sd in enumerate(seeds):
            if acc.get((s, sd)):
                t[i, j] = np.mean(acc[(s, sd)])
    return t


def invariance_table(rows, form, arm, seeds, what="support"):
    """(S, K): per cluster, mean over noise levels of 1[support identical across all scales]
    (what="support") or 1[exact at every scale] (what="exact_all")."""
    acc = defaultdict(dict)
    for r in rows:
        if r.get("form") == form and r.get("arm") == arm:
            acc[(r["system"], r["seed"], r["noise"])][r["scale"]] = r
    t = np.full((len(SYSTEMS), len(seeds)), np.nan)
    for i, s in enumerate(SYSTEMS):
        for j, sd in enumerate(seeds):
            vals = []
            for nz in NOISES:
                cell = acc.get((s, sd, nz), {})
                if len(cell) != len(SCALES):
                    vals.append(0.0)
                    continue
                if what == "support":
                    sups = {cell[sc].get("support") for sc in SCALES}
                    vals.append(float(len(sups) == 1 and None not in sups))
                else:
                    vals.append(float(all(cell[sc]["exact"] == 1 for sc in SCALES)))
            t[i, j] = np.mean(vals)
    return t


def contrast(t1, t0, rng):
    d = t1 - t0
    return dict(estimate=ew_mean(d), ci=boot_ci(d, rng), p=signflip_p(d, rng),
                per_system={s: float(np.nanmean(d[i])) for i, s in enumerate(SYSTEMS)})


def cell_means(rows, form, arms, key, metric="exact", agg="mean"):
    out = {}
    for arm in arms:
        acc = defaultdict(list)
        for r in rows:
            if r.get("form") == form and r.get("arm") == arm:
                acc[key(r)].append(float(r[metric]))
        out[arm] = {k: float(np.mean(v) if agg == "mean" else np.median(v))
                    for k, v in acc.items()}
    return out


def analyse(run):
    rows = [r for r in load(run) if "arm" in r]
    gen_fail = [r for r in load(run) if r.get("status") == "generator_failed"]
    seeds = sorted({r["seed"] for r in rows})
    rng = np.random.default_rng(RNG_SEED)
    res = dict(run=str(run), n_rows=len(rows), seeds=[seeds[0], seeds[-1], len(seeds)],
               generator_failures=[(r["system"], r["seed"], r["error"]) for r in gen_fail])
    tabs = {(f, a, m): cluster_table(rows, f, a, m, seeds)
            for f, arms in (("weak", WEAK_ARMS), ("strong", STRONG_ARMS)) for a in arms
            for m in ("exact", "f1", "coef_err_mean")}
    res["overall"] = {f"{f}/{a}": dict(
        exact=ew_mean(tabs[f, a, "exact"]), exact_ci=boot_ci(tabs[f, a, "exact"], rng),
        f1=ew_mean(tabs[f, a, "f1"]), coef_err_mean=ew_mean(tabs[f, a, "coef_err_mean"]),
        failures=sum(1 for r in rows if r["form"] == f and r["arm"] == a and
                     r["status"] != "ok"),
        n=sum(1 for r in rows if r["form"] == f and r["arm"] == a))
        for (f, a, m) in tabs if m == "exact"}
    # primary and secondary contrasts on exact recovery (weak form)
    prim = {}
    for cid, a1, a0 in PRIMARY:
        prim[cid] = dict(arms=[a1, a0], **contrast(tabs["weak", a1, "exact"],
                                                   tabs["weak", a0, "exact"], rng))
    rej, adj = holm([prim[c]["p"] for c, _, _ in PRIMARY])
    for (cid, _, _), rj, pa in zip(PRIMARY, rej, adj):
        prim[cid].update(holm_reject=bool(rj), p_holm=pa)
    res["primary"] = prim
    res["secondary"] = {cid: dict(arms=[a1, a0], **contrast(tabs["weak", a1, "exact"],
                                                            tabs["weak", a0, "exact"], rng))
                        for cid, a1, a0 in SECONDARY}
    res["secondary_f1"] = {cid: dict(arms=[a1, a0], **contrast(tabs["weak", a1, "f1"],
                                                               tabs["weak", a0, "f1"], rng))
                           for cid, a1, a0 in PRIMARY + SECONDARY}
    res["secondary_coef_err"] = {cid: dict(arms=[a1, a0], **contrast(
        tabs["weak", a1, "coef_err_mean"], tabs["weak", a0, "coef_err_mean"], rng))
        for cid, a1, a0 in PRIMARY + SECONDARY}
    # scale invariance
    inv = {a: invariance_table(rows, "weak", a, seeds) for a in WEAK_ARMS}
    inv_all = {a: invariance_table(rows, "weak", a, seeds, "exact_all") for a in WEAK_ARMS}
    res["invariance"] = {a: dict(support_identical=ew_mean(inv[a]),
                                 support_identical_ci=boot_ci(inv[a], rng),
                                 exact_all_scales=ew_mean(inv_all[a]))
                         for a in WEAK_ARMS}
    res["invariance_contrasts"] = {f"{a1}-{a0}": contrast(inv[a1], inv[a0], rng)
                                   for _, a1, a0 in PRIMARY[:3] + SECONDARY[:2]}
    # tables
    res["by_system_noise"] = {f: cell_means(rows, f, arms, lambda r: f"{r['system']}|{r['noise']}")
                              for f, arms in (("weak", WEAK_ARMS), ("strong", STRONG_ARMS))}
    res["by_system_scale"] = {f: cell_means(rows, f, arms, lambda r: f"{r['system']}|{r['scale']}")
                              for f, arms in (("weak", WEAK_ARMS), ("strong", STRONG_ARMS))}
    res["coef_err_median_by_system_noise"] = cell_means(
        [r for r in rows if r["exact"] == 1], "weak", WEAK_ARMS,
        lambda r: f"{r['system']}|{r['noise']}", "coef_err_max", "median")
    # U2 warning diagnostics (weak and strong, arm A and E)
    warn = {}
    for f in ("weak", "strong"):
        for a in ("A_default", "B2_rel1e-3", "D_valsel", "E_fixed1e-5"):
            sub = [r for r in rows if r["form"] == f and r["arm"] == a and r.get("warn") is not None]
            if not sub:
                continue
            c = {f"warn{w}_exact{e}": sum(1 for r in sub if r["warn"] == w and r["exact"] == e)
                 for w in (0, 1) for e in (0, 1)}
            # does the warning flag a case that a smaller alpha (F, alpha=0) would recover?
            ex_f = {(r["system"], r["seed"], r["noise"], r["scale"]): r["exact"] for r in rows
                    if r["form"] == f and r["arm"] == "F_alpha0"}
            c["warn1_wrong_but_alpha0_exact"] = sum(
                1 for r in sub if r["warn"] == 1 and r["exact"] == 0 and
                ex_f.get((r["system"], r["seed"], r["noise"], r["scale"])) == 1)
            c["warn0_wrong_but_alpha0_exact"] = sum(
                1 for r in sub if r["warn"] == 0 and r["exact"] == 0 and
                ex_f.get((r["system"], r["seed"], r["noise"], r["scale"])) == 1)
            warn[f"{f}/{a}"] = c
    res["warning"] = warn
    gsel = defaultdict(int)
    for r in rows:
        if r["arm"] == "D_valsel" and r["status"] == "ok":
            gsel[str(r["g_selected"])] += 1
    res["d_selected_g"] = dict(gsel)
    idd = [r["identity_maxdiff"] for r in rows if "identity_maxdiff" in r]
    res["identity"] = dict(n=len(idd), max_abs_diff=max(idd) if idd else None)
    # costs
    jobs = {}
    for r in rows:
        jobs[(r["system"], r["seed"])] = (r["t_job_s"], r["t_gen_s"])
    rows_t = defaultdict(float)
    for r in rows:
        if r["form"] == "weak" and r["arm"] == "A_default":
            rows_t[r["system"]] += r["t_rows_s"]
    fit_t = defaultdict(float)
    for r in rows:
        fit_t[f"{r['form']}/{r['arm']}"] += r.get("t_fit_s", 0.0)
    res["cost"] = dict(cpu_s_jobs=sum(v[0] for v in jobs.values()),
                       cpu_s_generation=sum(v[1] for v in jobs.values()),
                       cpu_s_weak_rows_by_system=dict(rows_t),
                       cpu_s_fit_by_arm=dict(fit_t),
                       median_fit_ms_by_arm={k: 1e3 * float(np.median(
                           [r.get("t_fit_s", 0.0) for r in rows
                            if f"{r['form']}/{r['arm']}" == k])) for k in fit_t})
    # preregistered decision rule (§7)
    dec = {}
    for cand, cid_a, cid_e in CANDIDATES:
        pa = prim[cid_a]
        ce = prim.get(cid_e) or res["secondary"][cid_e]
        r1 = pa["estimate"] > 0 and pa["holm_reject"]
        r2 = ce["ci"][0] >= -0.05
        r3 = min(pa["per_system"].values()) >= -0.10
        r4 = res["invariance"][cand]["support_identical"] >= \
            res["invariance"]["A_default"]["support_identical"]
        dec[cand] = dict(R1=bool(r1), R2=bool(r2), R3=bool(r3), R4=bool(r4),
                         verdict="adopt" if r1 and r2 and r3 and r4 else
                         "conditional" if r1 else "not")
    order = [c for c, _, _ in CANDIDATES]
    adopt = [c for c in order if dec[c]["verdict"] == "adopt"]
    cond = [c for c in order if dec[c]["verdict"] == "conditional"]
    res["decision"] = dict(per_candidate=dec,
                           recommendation=("adopt " + adopt[0]) if adopt else
                           ("conditionally " + cond[0]) if cond else "not adopted")
    return res


def pct(x):
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"


def write_md(res, path):
    L = [f"# M8f Phase C analysis output\n\nrun: `{res['run']}`; rows {res['n_rows']}; seeds "
         f"{res['seeds']}; generator failures {len(res['generator_failures'])}; identity "
         f"checks {res['identity']}\n",
         "## Overall (equal weight over systems; exact %, 95 % CI)\n",
         "| form/arm | exact % | CI | F1 | mean coef rel err | failures | n |",
         "|---|---|---|---|---|---|---|"]
    for k, v in res["overall"].items():
        L.append(f"| {k} | {pct(v['exact'])} | [{pct(v['exact_ci'][0])}, {pct(v['exact_ci'][1])}]"
                 f" | {v['f1']:.3f} | {v['coef_err_mean']:.3g} | {v['failures']} | {v['n']} |")
    for title, key in (("Primary contrasts (exact recovery, pp)", "primary"),
                       ("Secondary contrasts (exact recovery, pp)", "secondary")):
        L += [f"\n## {title}\n", "| id | contrast | estimate | 95 % CI | p | p Holm | reject |"
              " per system (burgers/heat/ks/lambda_omega) |", "|---|---|---|---|---|---|---|---|"]
        for cid, v in res[key].items():
            ps = "/".join(f"{100 * v['per_system'][s]:+.1f}" for s in SYSTEMS)
            L.append(f"| {cid} | {v['arms'][0]} − {v['arms'][1]} | {100 * v['estimate']:+.1f} | "
                     f"[{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}] | {v['p']:.4g} | "
                     f"{v.get('p_holm', float('nan')):.4g} | {v.get('holm_reject', '–')} | {ps} |")
    for title, key, scale in (("F1 contrasts", "secondary_f1", 1),
                              ("Mean coefficient relative error contrasts (lower is better)",
                               "secondary_coef_err", 1)):
        L += [f"\n## {title}\n", "| id | contrast | estimate | 95 % CI | p |", "|---|---|---|---|---|"]
        for cid, v in res[key].items():
            L.append(f"| {cid} | {v['arms'][0]} − {v['arms'][1]} | {v['estimate']:+.4f} | "
                     f"[{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] | {v['p']:.4g} |")
    L += ["\n## Scale invariance (weak form)\n",
          "| arm | support identical across 5 scales % | CI | exact at all scales % |",
          "|---|---|---|---|"]
    for a, v in res["invariance"].items():
        L.append(f"| {a} | {pct(v['support_identical'])} | [{pct(v['support_identical_ci'][0])}, "
                 f"{pct(v['support_identical_ci'][1])}] | {pct(v['exact_all_scales'])} |")
    L += ["\n| contrast | estimate pp | CI | p |", "|---|---|---|---|"]
    for k, v in res["invariance_contrasts"].items():
        L.append(f"| {k} | {100 * v['estimate']:+.1f} | [{100 * v['ci'][0]:+.1f}, "
                 f"{100 * v['ci'][1]:+.1f}] | {v['p']:.4g} |")
    for f in ("weak", "strong"):
        for title, key, cols in (("system × noise", "by_system_noise", NOISES),
                                 ("system × scale", "by_system_scale", SCALES)):
            tab = res[key][f]
            arms = list(tab)
            L += [f"\n## Exact recovery %, {f} form, {title}\n",
                  "| system | level | " + " | ".join(arms) + " |",
                  "|---|---|" + "---|" * len(arms)]
            for s in SYSTEMS:
                for c in cols:
                    k = f"{s}|{c}"
                    L.append(f"| {s} | {c} | " + " | ".join(pct(tab[a].get(k)) for a in arms)
                             + " |")
    L += ["\n## Median max coefficient relative error among exact recoveries (weak)\n",
          "| system | noise | " + " | ".join(WEAK_ARMS) + " |", "|---|---|" + "---|" * len(WEAK_ARMS)]
    tab = res["coef_err_median_by_system_noise"]
    for s in SYSTEMS:
        for nz in NOISES:
            k = f"{s}|{nz}"
            L.append(f"| {s} | {nz} | " + " | ".join(
                f"{tab[a][k]:.2g}" if k in tab[a] else "–" for a in WEAK_ARMS) + " |")
    L += ["\n## Ridge warning (U2) diagnostics\n", "```", json.dumps(res["warning"], indent=1),
          "```", "\n## Arm D selected g\n", "```", json.dumps(res["d_selected_g"]), "```",
          "\n## Cost\n", "```", json.dumps(res["cost"], indent=1), "```",
          "\n## Preregistered decision rule\n", "```", json.dumps(res["decision"], indent=1),
          "```"]
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", default=str(ROOT / "research/m8f/results/m8f_c_analysis"))
    args = ap.parse_args()
    res = analyse(Path(args.run))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(res, indent=1))
    write_md(res, args.out + ".md")
    print(json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    main()
