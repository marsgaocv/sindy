"""Q-08 study analysis (M4 S2), implementing research/m4/Q08_PROTOCOL.md §6-§8.

Usage: python sindy-bench/tools/q08_analysis.py RUN_DIR [--m3 M3_CANDIDATE_RUN_DIR] [--out PREFIX]
Writes PREFIX.json and PREFIX.md (default results/reports/m4_q08_study).

Statistics (preregistered): exact support recovery per dataset; equal-weight mean over systems of
per-system means; 95% percentile CIs from a stratified cluster bootstrap (clusters = (system,
seed), seeds resampled within system, 10 000 replicates, seed 20261227); primary contrasts C1-C8
with two-sided sign-flip permutation p-values on per-cluster paired mean differences (stratified
equal-weight statistic, 20 000 draws) and Holm-Bonferroni at 0.05.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["none", "norm_normalized", "norm_physical"]
ALPHAS = [0.0, 0.05]
SETTINGS = ["default", "selected"]
CONFIGS = [(a, al, s) for s in SETTINGS for al in ALPHAS for a in ARMS]
FACTORS = {"noise": "system.noise", "n_steps_factor": "transform.n_steps_factor",
           "state_scale_base": "transform.state_scale_base"}
B_BOOT, B_PERM, RNG_SEED = 10_000, 20_000, 20261227
PRIMARY = [
    ("C1", "default", 0.05, "norm_normalized", "none", None),
    ("C2", "default", 0.05, "norm_physical", "norm_normalized", None),
    ("C3", "default", 0.0, "norm_physical", "norm_normalized", None),
    ("C4", "default", None, "norm_normalized", "norm_normalized", (0.0, 0.05)),
    ("C5", "default", None, "norm_physical", "norm_physical", (0.0, 0.05)),
    ("C6", "selected", 0.05, "norm_physical", "norm_normalized", None),
    ("C7", "selected", 0.0, "norm_physical", "norm_normalized", None),
    ("C8", "selected", 0.05, "none", "norm_normalized", None),
]


def cfg_name(c):
    return f"{c[0]}|a={c[1]:g}|{c[2]}"


# ----------------------------------------------------------------------------- loading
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
        rows.append({**base, "ok": True, "q": q, "extra": d["extra"], "metrics": d["metrics"],
                     "timings": d["timings"]})
    return cfg, rows, failed


def headline_values(row):
    """{config: metric dict} for the 12 headline variants of a dataset."""
    out = {}
    if not row["ok"]:
        for c in CONFIGS:
            out[c] = {"exact_recovery": 0.0, "support_f1": 0.0, "failed": 1.0}
        return out
    V = row["q"]["variants"]
    for hm, meta in zip(row["q"]["headline"], row["extra"]["headline"]):
        c = (meta["arm"], float(meta["alpha"]), meta["setting"])
        vi = hm["variant"]
        m = {k: V[k][vi] for k in V}
        if m["exact_recovery"] is None:            # failed variant
            m = {"exact_recovery": 0.0, "support_f1": 0.0, "failed": 1.0}
        else:
            m["failed"] = 0.0
        for k in ("deriv_nrmse", "forecast_nrmse_h0.1", "forecast_failure_rate", "vpt_mean"):
            m[k] = hm.get(k)
        m["tau"] = row["extra"]["variants"]["tau"][vi]
        m["val_loss"] = row["extra"]["variants"]["val_loss"][vi]
        out[c] = m
    return out


# ----------------------------------------------------------------------------- statistics
class Clusters:
    """Per-cluster means of a per-dataset value, organised for the stratified bootstrap."""

    def __init__(self, rows, systems, seeds):
        self.systems, self.seeds = systems, seeds

    @staticmethod
    def table(rows, value, systems, seeds, subset=None):
        """array (S, K) of per-cluster means (NaN if the cluster has no dataset in subset)."""
        acc = defaultdict(list)
        for r in rows:
            if subset is not None and not subset(r):
                continue
            v = value(r)
            if v is None:
                continue
            acc[(r["system"], r["seed"])].append(float(v))
        t = np.full((len(systems), len(seeds)), np.nan)
        for i, s in enumerate(systems):
            for j, sd in enumerate(seeds):
                if acc.get((s, sd)):
                    t[i, j] = np.mean(acc[(s, sd)])
        return t


def ew_mean(t):
    """equal-weight mean over systems of the per-system mean over clusters."""
    return float(np.nanmean(np.nanmean(t, axis=1)))


def boot_ci(t, rng, B=B_BOOT):
    S, K = t.shape
    idx = rng.integers(0, K, size=(B, S, K))
    vals = np.take_along_axis(np.broadcast_to(t, (B, S, K)), idx, axis=2)
    with np.errstate(all="ignore"):
        est = np.nanmean(np.nanmean(vals, axis=2), axis=1)
    est = est[np.isfinite(est)]
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def signflip_p(d, rng, B=B_PERM):
    """two-sided sign-flip p-value for the stratified equal-weight mean of cluster differences."""
    obs = ew_mean(d)
    S, K = d.shape
    flips = rng.choice([-1.0, 1.0], size=(B, S, K))
    with np.errstate(all="ignore"):
        st = np.nanmean(np.nanmean(flips * d, axis=2), axis=1)
    return float((1 + np.sum(np.abs(st) >= abs(obs) - 1e-15)) / (1 + B))


def holm(ps, level=0.05):
    order = np.argsort(ps)
    m = len(ps)
    rej = [False] * m
    adj = [1.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    for rank, i in enumerate(order):
        if ps[i] <= level / (m - rank):
            rej[i] = True
        else:
            break
    return rej, adj


# ----------------------------------------------------------------------------- analysis
def analyse(run: Path, m3: Path | None):
    cfg, rows, failed = load(run)
    systems = cfg["protocol"]["systems"]
    seeds = cfg["protocol"]["seeds"]
    for r in rows:
        r["hv"] = headline_values(r)
    rng = np.random.default_rng(RNG_SEED)
    res: dict = {"run_id": cfg["run_id"], "protocol_id": cfg["protocol"]["protocol_id"],
                 "code": cfg["code"], "n_cases": len(rows), "n_systems": len(systems), "n_failed_cases": len(failed),
                 "failed_cases": failed}

    def rate_table(c, metric="exact_recovery", subset=None):
        return Clusters.table(rows, lambda r: r["hv"][c].get(metric), systems, seeds, subset)

    # headline rates overall and by factor
    head = {}
    for c in CONFIGS:
        t = rate_table(c)
        tf = rate_table(c, "support_f1")
        head[cfg_name(c)] = {"exact": ew_mean(t), "exact_ci": boot_ci(t, rng),
                             "f1": ew_mean(tf), "f1_ci": boot_ci(tf, rng)}
    res["headline"] = head
    # by system (mean over its datasets; CI from bootstrap over its seeds)
    by_sys = {}
    for s_i, s in enumerate(systems):
        by_sys[s] = {}
        for c in CONFIGS:
            t = rate_table(c)[s_i:s_i + 1]
            by_sys[s][cfg_name(c)] = {"exact": ew_mean(t), "exact_ci": boot_ci(t, rng, 4000)}
    res["by_system"] = by_sys
    by_fac = {}
    for fk in FACTORS:
        levels = sorted({r[fk] for r in rows})
        by_fac[fk] = {}
        for lv in levels:
            by_fac[fk][str(lv)] = {}
            for c in CONFIGS:
                t = rate_table(c, subset=lambda r, fk=fk, lv=lv: r[fk] == lv)
                by_fac[fk][str(lv)][cfg_name(c)] = {"exact": ew_mean(t),
                                                    "exact_ci": boot_ci(t, rng, 4000)}
    res["by_factor"] = by_fac
    # noise x size for the default/selected alpha=0.05 and alpha=0 configs (exploratory)
    cross = {}
    for nz in sorted({r["noise"] for r in rows}):
        for nf in sorted({r["n_steps_factor"] for r in rows}):
            key = f"noise={nz:g},N×{nf:g}"
            cross[key] = {cfg_name(c): ew_mean(rate_table(
                c, subset=lambda r, nz=nz, nf=nf: r["noise"] == nz and r["n_steps_factor"] == nf))
                for c in CONFIGS}
    res["noise_x_size"] = cross

    # primary contrasts
    prim, ps = [], []
    for cid, setting, alpha, a_arm, b_arm, alphas in PRIMARY:
        if alphas is None:
            ca, cb = (a_arm, alpha, setting), (b_arm, alpha, setting)
        else:
            ca, cb = (a_arm, alphas[0], setting), (b_arm, alphas[1], setting)
        d = Clusters.table(rows, lambda r: r["hv"][ca]["exact_recovery"] -
                           r["hv"][cb]["exact_recovery"], systems, seeds)
        p = signflip_p(d, rng)
        ps.append(p)
        prim.append({"id": cid, "a": cfg_name(ca), "b": cfg_name(cb), "diff": ew_mean(d),
                     "ci": boot_ci(d, rng), "p": p,
                     "rate_a": ew_mean(rate_table(ca)), "rate_b": ew_mean(rate_table(cb))})
    rej, adj = holm(ps)
    for pr, rj, a in zip(prim, rej, adj):
        pr["holm_reject"], pr["p_holm"] = bool(rj), a
    res["primary"] = prim
    # exploratory contrasts: none vs norm_physical per alpha and setting, default vs selected
    expl = []
    for setting in SETTINGS:
        for alpha in ALPHAS:
            for a_arm, b_arm in [("norm_physical", "none"), ("none", "norm_normalized")]:
                ca, cb = (a_arm, alpha, setting), (b_arm, alpha, setting)
                d = Clusters.table(rows, lambda r: r["hv"][ca]["exact_recovery"] -
                                   r["hv"][cb]["exact_recovery"], systems, seeds)
                expl.append({"a": cfg_name(ca), "b": cfg_name(cb), "diff": ew_mean(d),
                             "ci": boot_ci(d, rng)})
    for arm in ARMS:
        for alpha in ALPHAS:
            ca, cb = (arm, alpha, "selected"), (arm, alpha, "default")
            d = Clusters.table(rows, lambda r: r["hv"][ca]["exact_recovery"] -
                               r["hv"][cb]["exact_recovery"], systems, seeds)
            expl.append({"a": cfg_name(ca), "b": cfg_name(cb), "diff": ew_mean(d),
                         "ci": boot_ci(d, rng)})
    res["exploratory_contrasts"] = expl

    # secondary metrics (pooled medians / means over completed datasets)
    sec = {}
    for c in CONFIGS:
        vals = defaultdict(list)
        for r in rows:
            m = r["hv"][c]
            for k in ("n_active", "false_pos", "false_neg", "coef_rel_error", "deriv_nrmse",
                      "forecast_nrmse_h0.1", "forecast_failure_rate", "tau"):
                if m.get(k) is not None and np.isfinite(m[k]):
                    vals[k].append(float(m[k]))
        sec[cfg_name(c)] = {
            "mean_false_pos": float(np.mean(vals["false_pos"])),
            "mean_false_neg": float(np.mean(vals["false_neg"])),
            "median_n_active": float(np.median(vals["n_active"])),
            "median_coef_rel_error": float(np.median(vals["coef_rel_error"])),
            "median_deriv_nrmse": float(np.median(vals["deriv_nrmse"])),
            "median_forecast_nrmse_h0.1": float(np.median(vals["forecast_nrmse_h0.1"]))
            if vals["forecast_nrmse_h0.1"] else None,
            "rollout_failure_rate": float(np.mean(vals["forecast_failure_rate"]))
            if vals["forecast_failure_rate"] else None,
            "median_tau": float(np.median(vals["tau"])),
            "tau_q10_q90": [float(np.percentile(vals["tau"], 10)),
                            float(np.percentile(vals["tau"], 90))]}
    res["secondary"] = sec

    # oracle pool coverage and selection gap
    orc = {}
    for arm in ARMS:
        for alpha in ALPHAS:
            def pool_ok(r, arm=arm, alpha=alpha):
                if not r["ok"]:
                    return 0.0
                V, X = r["q"]["variants"], r["extra"]["variants"]
                return float(any(X["arm"][i] == arm and float(X["alpha"][i]) == alpha and
                                 X["setting"][i] == "candidate" and V["exact_recovery"][i] == 1.0
                                 for i in range(len(X["arm"]))))
            t = Clusters.table(rows, pool_ok, systems, seeds)
            orc[f"{arm}|a={alpha:g}"] = {"oracle_exact": ew_mean(t), "ci": boot_ci(t, rng)}
    res["oracle_pool"] = orc

    # mechanism diagnostics: first iterate at the default threshold (arms x alphas order)
    fi = defaultdict(lambda: defaultdict(list))
    tvt = defaultdict(list)
    for r in rows:
        if not r["ok"]:
            continue
        for i, d in enumerate(r["q"]["first_iterate"]):
            arm, alpha = ARMS[i // 2], ALPHAS[i % 2]
            k = f"{arm}|a={alpha:g}"
            fi[k]["false_kept_frac"].append(d["false_kept"] / max(d["n_false"], 1))
            fi[k]["true_kept_frac"].append(d["true_kept"] / d["n_true"])
        tv = r["q"]["truth_vs_threshold"]
        for k2 in ("true_below_tau_physical", "true_below_tau_normalized",
                   "min_true_normalized", "min_true_physical", "col_norm_min", "col_norm_max"):
            tvt[k2].append(tv[k2])
        tvt["n_true"].append(r["q"]["first_iterate"][0]["n_true"])
        tvt["n_steps_factor"].append(r["n_steps_factor"])
    res["first_iterate"] = {k: {kk: float(np.mean(v)) for kk, v in d.items()}
                            for k, d in fi.items()}
    tv_arr = {k: np.array(v) for k, v in tvt.items()}
    res["truth_vs_default_threshold"] = {
        "frac_datasets_any_true_below_tau_physical":
            float(np.mean(tv_arr["true_below_tau_physical"] > 0)),
        "frac_datasets_any_true_below_tau_normalized":
            float(np.mean(tv_arr["true_below_tau_normalized"] > 0)),
        "median_min_true_normalized_over_tau_by_size": {
            str(f): float(np.median(tv_arr["min_true_normalized"][tv_arr["n_steps_factor"] == f]
                                    / 0.1)) for f in sorted(set(tvt["n_steps_factor"]))},
        "median_col_norm_ratio_max_over_min": float(np.median(tv_arr["col_norm_max"] /
                                                             tv_arr["col_norm_min"])),
        "median_col_norm_min": float(np.median(tv_arr["col_norm_min"])),
        "median_col_norm_max": float(np.median(tv_arr["col_norm_max"]))}

    # H2: support identity none vs norm_physical at alpha=0 (all variants) from output.npz
    same, tot, diffs, coefd = 0, 0, [], []
    same_a05, tot_a05 = 0, 0
    for r in rows:
        if not r["ok"]:
            continue
        o = np.load(run / "work" / r["task_key"] / "artifacts" / "output.npz")
        coefs = o["q08_coefs"]
        X = r["extra"]["variants"]
        for alpha in ALPHAS:
            def key(i):
                return (X["setting"][i], X["k"][i])
            a = {key(i): i for i in range(len(X["arm"]))
                 if X["arm"][i] == "none" and float(X["alpha"][i]) == alpha}
            b = {key(i): i for i in range(len(X["arm"]))
                 if X["arm"][i] == "norm_physical" and float(X["alpha"][i]) == alpha}
            for k in a:
                if k not in b or k[0] not in ("default", "candidate"):
                    continue
                ca, cb = coefs[a[k]], coefs[b[k]]
                eq = bool(np.array_equal(ca != 0, cb != 0))
                if alpha == 0.0:
                    tot += 1
                    same += eq
                    if np.all(np.isfinite(ca)) and np.all(np.isfinite(cb)):
                        coefd.append(float(np.max(np.abs(ca - cb)) /
                                           max(np.max(np.abs(ca)), 1e-300)))
                    if not eq and len(diffs) < 25:
                        diffs.append({"task_key": r["task_key"], "system": r["system"],
                                      "noise": r["noise"], "N": r["n_steps_factor"],
                                      "scale": r["state_scale_base"], "variant": list(k),
                                      "tau_none": X["tau"][a[k]], "tau_phys": X["tau"][b[k]]})
                else:
                    tot_a05 += 1
                    same_a05 += eq
    res["H2_equivalence"] = {
        "alpha0_variants": tot, "alpha0_identical_support": same,
        "alpha0_frac_identical": same / max(tot, 1),
        "alpha0_coef_maxrel_diff_median": float(np.median(coefd)) if coefd else None,
        "alpha0_coef_maxrel_diff_q99": float(np.percentile(coefd, 99)) if coefd else None,
        "alpha0_coef_maxrel_diff_max": float(np.max(coefd)) if coefd else None,
        "alpha005_variants": tot_a05, "alpha005_frac_identical": same_a05 / max(tot_a05, 1),
        "examples_of_differences": diffs}
    # candidate grids at alpha=0: same rule on mathematically identical coefficients
    # pipeline check (headline refit through sindy.SINDy reproduces direct optimizer)
    pc = [x for r in rows if r["ok"] for x in r["extra"]["pipeline_check_maxabs"] if x is not None]
    res["pipeline_check"] = {"n": len(pc), "max_abs_diff": float(np.max(pc)) if pc else None}

    # selected thresholds (each arm's own units) by sample size, unscaled datasets
    st = defaultdict(list)
    for r in rows:
        if not r["ok"] or r["state_scale_base"] != 1.0:
            continue
        X = r["extra"]["variants"]
        for i in range(len(X["arm"])):
            if X["selected"][i]:
                st[f"{X['arm'][i]}|a={float(X['alpha'][i]):g}|Nx{r['n_steps_factor']:g}"].append(
                    X["tau"][i])
    res["selected_tau_unscaled_by_size"] = {k: float(np.median(v)) for k, v in sorted(st.items())}
    res["gram_spectrum"] = gram_spectrum(systems, cfg)
    # M3 replication check
    if m3 is not None:
        res["m3_check"] = m3_check(run, rows, m3)
    # timing
    wt = [r["timings"]["worker_total_s"] for r in rows if r["ok"]]
    hw = [r["timings"].get("harness_wall_s", np.nan) for r in rows if r["ok"]]
    res["cost"] = {"worker_s_total": float(np.sum(wt)), "worker_s_median": float(np.median(wt)),
                   "worker_s_max": float(np.max(wt)), "harness_wall_s_median": float(np.nanmedian(hw))}
    return res


def gram_spectrum(systems, cfg):
    """Eigenvalues of the Gram matrix of the training library (seed 11, default size, clean,
    unscaled) with unit-norm columns vs physical columns: how many directions a ridge alpha
    dominates in each unit system (explains the alpha x normalization interaction)."""
    import sys
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))
    sys.path.insert(0, str(root / "sindy-bench"))
    import sindy
    from sindy_bench import systems as S
    out = {}
    cp = cfg["protocol"]["case_params"]
    for name in systems:
        deg = cp[name]["method"]["library"]["degree"]
        x = S.generate(name, 11, {})["x_train"][0]
        th = sindy.Polynomial(deg).transform(x)
        n = np.linalg.norm(th, axis=0)
        ev_n = np.linalg.eigvalsh((th / n).T @ (th / n))
        ev_p = np.linalg.eigvalsh(th.T @ th)
        out[name] = {"normalized_eig_min": float(ev_n[0]), "normalized_eig_max": float(ev_n[-1]),
                     "normalized_n_eig_below_0.05": int(np.sum(ev_n < 0.05)), "P": len(ev_n),
                     "physical_eig_min": float(ev_p[0]), "physical_diag_min": float(np.min(n ** 2))}
    return out


def m3_check(run, rows, m3):
    cfg = json.loads((m3 / "config.json").read_text())
    want = {}
    for c in cfg["cases"]:
        if c["grid"].get("preset") == "stlsq_norm":
            want[(c["system"], c["seed"], c["grid"]["system.noise"])] = c["task_key"]
    out = []
    for r in rows:
        k = (r["system"], r["seed"], r["noise"])
        if not (r["ok"] and r["n_steps_factor"] == 1.0 and r["state_scale_base"] == 1.0 and
                k in want):
            continue
        mine = np.load(run / "work" / r["task_key"] / "artifacts" / "output.npz")["coef"]
        theirs_p = m3 / "work" / want[k] / "artifacts" / "output.npz"
        theirs = np.load(theirs_p)["coef"]
        mres = json.loads((m3 / "cases" / f"{want[k]}.json").read_text())["metrics"]
        rel = float(np.max(np.abs(mine - theirs)) / max(np.max(np.abs(theirs)), 1e-300))
        out.append({"system": k[0], "seed": k[1], "noise": k[2], "coef_max_rel_diff": rel,
                    "support_equal": bool(np.array_equal(mine != 0, theirs != 0)),
                    "n_active_q08": r["metrics"].get("n_active"),
                    "n_active_m3": mres.get("n_active"),
                    "exact_q08": r["metrics"].get("exact_recovery"),
                    "exact_m3": mres.get("exact_recovery")})
    return {"m3_run": m3.name, "n": len(out),
            "all_support_equal": all(o["support_equal"] for o in out),
            "all_metrics_equal": all(o["n_active_q08"] == o["n_active_m3"] and
                                     o["exact_q08"] == o["exact_m3"] for o in out),
            "max_coef_rel_diff": max(o["coef_max_rel_diff"] for o in out) if out else None,
            "cases": out}


# ----------------------------------------------------------------------------- report
def pct(x):
    return f"{100 * x:.1f}"


def ci(c):
    return f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def write_md(res, path):
    L = []
    L.append(f"# Q-08 study results tables (run `{res['run_id']}`)\n")
    L.append(f"Protocol `{res['protocol_id']}`, code `{res['code'].get('commit', '')[:10]}` "
             f"(dirty={res['code'].get('dirty')}); {res['n_cases']} cases, "
             f"{res['n_failed_cases']} failed. Rates in %, equal-weight over {res['n_systems']} systems, 95% "
             "stratified cluster-bootstrap CIs.\n")
    L.append("## Headline: exact support recovery\n")
    L.append("| setting | α | none | norm_normalized | norm_physical |")
    L.append("|---|---|---|---|---|")
    for s in SETTINGS:
        for al in ALPHAS:
            cells = [f"{pct(res['headline'][cfg_name((a, al, s))]['exact'])} "
                     f"{ci(res['headline'][cfg_name((a, al, s))]['exact_ci'])}" for a in ARMS]
            L.append(f"| {s} | {al:g} | " + " | ".join(cells) + " |")
    L.append("\n## Primary contrasts (difference in exact-recovery rate, percentage points)\n")
    L.append("| id | A | B | rate A | rate B | A − B [95% CI] | p (sign-flip) | p Holm | reject |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for p in res["primary"]:
        L.append(f"| {p['id']} | `{p['a']}` | `{p['b']}` | {pct(p['rate_a'])} | {pct(p['rate_b'])}"
                 f" | {100 * p['diff']:+.1f} {ci(p['ci'])} | {p['p']:.2g} | {p['p_holm']:.2g} | "
                 f"{'yes' if p['holm_reject'] else 'no'} |")
    L.append("\n## Exploratory contrasts\n")
    L.append("| A | B | A − B [95% CI] |")
    L.append("|---|---|---|")
    for p in res["exploratory_contrasts"]:
        L.append(f"| `{p['a']}` | `{p['b']}` | {100 * p['diff']:+.1f} {ci(p['ci'])} |")
    L.append("\n## By system (exact recovery %, CI over the system's 8 seeds)\n")
    L.append("| system | " + " | ".join(f"`{cfg_name(c)}`" for c in CONFIGS) + " |")
    L.append("|---" * (len(CONFIGS) + 1) + "|")
    for s, d in res["by_system"].items():
        L.append(f"| {s} | " + " | ".join(f"{pct(d[cfg_name(c)]['exact'])}" for c in CONFIGS)
                 + " |")
    for fk, levels in res["by_factor"].items():
        L.append(f"\n## By {fk} (exact recovery %, 95% CI)\n")
        L.append(f"| {fk} | " + " | ".join(f"`{cfg_name(c)}`" for c in CONFIGS) + " |")
        L.append("|---" * (len(CONFIGS) + 1) + "|")
        for lv, d in levels.items():
            L.append(f"| {lv} | " + " | ".join(
                f"{pct(d[cfg_name(c)]['exact'])} {ci(d[cfg_name(c)]['exact_ci'])}"
                for c in CONFIGS) + " |")
    L.append("\n## Noise × sample size (exact recovery %, point estimates)\n")
    L.append("| cell | " + " | ".join(f"`{cfg_name(c)}`" for c in CONFIGS) + " |")
    L.append("|---" * (len(CONFIGS) + 1) + "|")
    for k, d in res["noise_x_size"].items():
        L.append(f"| {k} | " + " | ".join(pct(d[cfg_name(c)]) for c in CONFIGS) + " |")
    L.append("\n## Secondary metrics (pooled over datasets)\n")
    L.append("| config | F1 [CI] | mean FP | mean FN | median #active | median coef rel err | "
             "median test deriv NRMSE | median rollout NRMSE h0.1 | rollout failure | "
             "median τ [q10, q90] |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for c in CONFIGS:
        n = cfg_name(c)
        s, h = res["secondary"][n], res["headline"][n]
        rf = s["rollout_failure_rate"]
        fr = s["median_forecast_nrmse_h0.1"]
        L.append(f"| `{n}` | {h['f1']:.3f} [{h['f1_ci'][0]:.3f}, {h['f1_ci'][1]:.3f}] | "
                 f"{s['mean_false_pos']:.2f} | {s['mean_false_neg']:.2f} | "
                 f"{s['median_n_active']:.0f} | {s['median_coef_rel_error']:.3g} | "
                 f"{s['median_deriv_nrmse']:.3g} | {fr if fr is None else f'{fr:.3g}'} | "
                 f"{rf if rf is None else f'{rf:.3f}'} | {s['median_tau']:.3g} "
                 f"[{s['tau_q10_q90'][0]:.3g}, {s['tau_q10_q90'][1]:.3g}] |")
    L.append("\n## Oracle pool coverage (some candidate threshold gives the exact support)\n")
    L.append("| arm, α | oracle exact % [CI] |")
    L.append("|---|---|")
    for k, v in res["oracle_pool"].items():
        L.append(f"| `{k}` | {pct(v['oracle_exact'])} {ci(v['ci'])} |")
    L.append("\n## Mechanism diagnostics (first STLSQ iterate at the default threshold)\n")
    L.append("| arm, α | mean frac. false terms kept | mean frac. true terms kept |")
    L.append("|---|---|---|")
    for k, v in res["first_iterate"].items():
        L.append(f"| `{k}` | {v['false_kept_frac']:.3f} | {v['true_kept_frac']:.3f} |")
    L.append("\n```\n" + json.dumps(res["truth_vs_default_threshold"], indent=1) + "\n```\n")
    L.append("Median selected threshold (arm's own units), unscaled datasets:\n")
    L.append("```\n" + json.dumps(res["selected_tau_unscaled_by_size"], indent=1) + "\n```\n")
    L.append("Gram spectrum of the training library (seed 11, default size, clean):\n")
    L.append("```\n" + json.dumps(res["gram_spectrum"], indent=1) + "\n```\n")
    L.append("## H2 equivalence (none vs norm_physical)\n")
    L.append("```\n" + json.dumps({k: v for k, v in res["H2_equivalence"].items()
                                    if k != "examples_of_differences"}, indent=1) + "\n```\n")
    if res["H2_equivalence"]["examples_of_differences"]:
        L.append("First differing variants (α = 0):\n")
        L.append("```\n" + "\n".join(json.dumps(e) for e in
                                      res["H2_equivalence"]["examples_of_differences"]) + "\n```\n")
    L.append("## Pipeline and M3 checks\n")
    L.append("```\n" + json.dumps(res["pipeline_check"]) + "\n" + json.dumps(
        {k: v for k, v in res.get("m3_check", {}).items() if k != "cases"}, indent=1) + "\n```\n")
    if res["failed_cases"]:
        L.append("## Failed cases\n")
        for f in res["failed_cases"]:
            L.append(f"- {f}")
    L.append("\n## Cost\n")
    L.append("```\n" + json.dumps(res["cost"], indent=1) + "\n```\n")
    Path(path).write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--m3", default=None)
    ap.add_argument("--out", default="results/reports/m4_q08_study")
    a = ap.parse_args()
    res = analyse(Path(a.run), Path(a.m3) if a.m3 else None)
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    write_md(res, a.out + "_tables.md")
    print(json.dumps({"headline": {k: round(v["exact"], 3) for k, v in res["headline"].items()},
                      "primary": [(p["id"], round(p["diff"], 3), [round(x, 3) for x in p["ci"]],
                                   p["p_holm"], p["holm_reject"]) for p in res["primary"]]},
                     indent=1))


if __name__ == "__main__":
    main()
