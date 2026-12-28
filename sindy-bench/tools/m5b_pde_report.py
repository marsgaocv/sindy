"""M5b PDE report: accuracy (candidate and reference), strong-vs-weak contrasts, PySINDy parity.

    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/m5b_pde_report.py \
        --candidate RUN_ID --reference RUN_ID [--out results/reports/m5b_pde]

Reads verified case results (harness.runs.results) and the adapters' output.npz (coefficients
and canonical terms, for parity). Accuracy metrics come from the evaluator (scoring version
score-v1, sindy_bench.evaluate.score_pde); this tool only aggregates. Aggregation follows the
preregistration research/m5/M5B_PROTOCOL.md §5: per cell (system, mode, form, noise) the
median and min-max over seeds; exact recovery as a rate over seeds (and members); strong vs
weak paired by (system, mode, noise, seed). Parity is reported separately from accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from harness import runs  # noqa: E402

ACT = 1e-8


def _key(r):
    c = r["case"]
    g = c["grid"]
    return (c["system"], g.get("method.mode", "shared"), g["preset"], float(g["system.noise"]),
            int(c["seed"]))


def _load(run_id):
    rdir = runs.find_run(run_id)
    out = {}
    for r in runs.results(rdir):
        out[_key(r)] = r
    return rdir, out


def _coefs(r):
    """{(output, canonical term): coefficient} per block, or None without artifacts."""
    p = Path(r.get("artifacts", {}).get("output", ""))
    if not p.exists():
        return None
    o = np.load(p, allow_pickle=False)
    terms = [tuple(json.dumps(t)) for t in json.loads(str(o["terms_json"]))]
    terms = [json.loads("".join(t)) for t in terms]
    coef = o["coef"]
    return terms, coef, o["deriv_pred"] if "deriv_pred" in o else None


def _cell_stats(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if not v.size:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max()),
            "n": int(v.size)}


def accuracy(results):
    cells = defaultdict(list)
    for k, r in results.items():
        cells[k[:4]].append(r)
    out = []
    for (sysn, mode, form, noise), rs in sorted(cells.items()):
        st = defaultdict(int)
        for r in rs:
            st[r["status"]] += 1
        done = [r for r in rs if r["status"] == "completed" and not r.get("quarantine")]
        m = lambda key: [r["metrics"].get(key) for r in done]     # noqa: E731
        t = [r["timings"].get("fit_s_median") for r in done]
        out.append({"system": sysn, "mode": mode, "form": form, "noise": noise,
                    "status": dict(st), "n_seeds": len(rs),
                    "exact_recovery_rate": float(np.mean(m("exact_recovery"))) if done else None,
                    "support_f1": _cell_stats(m("support_f1")),
                    "false_pos": _cell_stats(m("false_pos")),
                    "false_neg": _cell_stats(m("false_neg")),
                    "coef_rel_error": _cell_stats(m("coef_rel_error")),
                    "deriv_nrmse": _cell_stats(m("deriv_nrmse")),
                    "fit_s": _cell_stats(t),
                    "peak_rss_mb": _cell_stats(m("peak_rss_mb")),
                    "fit_alloc_peak_mb": _cell_stats(m("fit_alloc_peak_mb"))})
    return out


def strong_vs_weak(results):
    pairs = defaultdict(dict)
    for k, r in results.items():
        if r["status"] == "completed":
            pairs[(k[0], k[1], k[3])].setdefault(k[4], {})[k[2]] = r["metrics"]
    out = []
    for (sysn, mode, noise), seeds in sorted(pairs.items()):
        both = {s: v for s, v in seeds.items() if "strong" in v and "weak" in v}
        if not both:
            continue
        ce = [(v["weak"]["coef_rel_error"], v["strong"]["coef_rel_error"]) for v in both.values()]
        de = [(v["weak"]["deriv_nrmse"], v["strong"]["deriv_nrmse"]) for v in both.values()]
        out.append({"system": sysn, "mode": mode, "noise": noise, "n_pairs": len(both),
                    "weak_lower_coef_error": int(sum(w < s for w, s in ce)),
                    "median_coef_error_ratio_weak_over_strong":
                        float(np.median([w / s if s > 0 else np.inf for w, s in ce])),
                    "weak_lower_deriv_error": int(sum(w < s for w, s in de)),
                    "exact_recovery": {"strong": float(np.mean([v["strong"]["exact_recovery"]
                                                                for v in both.values()])),
                                       "weak": float(np.mean([v["weak"]["exact_recovery"]
                                                              for v in both.values()]))}})
    return out


def parity(cand, ref):
    rows = []
    for k, rr in sorted(ref.items()):
        rc = cand.get(k)
        if rr["status"] != "completed" or rc is None or rc["status"] != "completed":
            continue
        a, b = _coefs(rc), _coefs(rr)
        row = {"system": k[0], "mode": k[1], "form": k[2], "noise": k[3], "seed": k[4],
               "exact_recovery": {"candidate": rc["metrics"].get("exact_recovery"),
                                  "reference": rr["metrics"].get("exact_recovery")},
               "coef_rel_error": {"candidate": rc["metrics"].get("coef_rel_error"),
                                  "reference": rr["metrics"].get("coef_rel_error")},
               "fit_s": {"candidate": rc["timings"].get("fit_s_median"),
                         "reference": rr["timings"].get("fit_s_median")},
               "peak_rss_mb": {"candidate": rc["metrics"].get("peak_rss_mb"),
                               "reference": rr["metrics"].get("peak_rss_mb")}}
        if a is not None and b is not None:
            ta, ca, pa = a
            tb, cb, pb = b
            ia = {json.dumps(t): i for i, t in enumerate(ta)}
            ib = {json.dumps(t): i for i, t in enumerate(tb)}
            row["same_term_set"] = set(ia) == set(ib)
            common = sorted(set(ia) & set(ib))
            va = np.array([ca[ia[t]] for t in common])
            vb = np.array([cb[ib[t]] for t in common])
            row["same_support"] = bool(np.array_equal(np.abs(va) > ACT, np.abs(vb) > ACT))
            row["max_abs_coef_diff"] = float(np.max(np.abs(va - vb)))
            row["rel_coef_diff"] = float(np.linalg.norm(va - vb) / max(np.linalg.norm(vb), 1e-300))
            if pa is not None and pb is not None and pa.shape == pb.shape:
                row["deriv_pred_rel_diff"] = float(np.sqrt(np.mean((pa - pb) ** 2)) /
                                                   max(np.std(pb), 1e-300))
        rows.append(row)
    return rows


def _f(v, fmt="{:.3g}"):
    return "–" if v is None else fmt.format(v)


def _rng(s, fmt="{:.2g}"):
    if s["median"] is None:
        return "–"
    return f"{fmt.format(s['median'])} [{fmt.format(s['min'])}, {fmt.format(s['max'])}]"


def render(rep):
    L = [f"# M5b PDE results ({rep['protocol']})", "",
         f"- candidate run `{rep['candidate_run']}`, reference run `{rep['reference_run']}`",
         "- preregistration: `research/m5/M5B_PROTOCOL.md`; protocol "
         "`experiments/m5b-pde-v1.yaml` (frozen)",
         "- metrics: evaluator `score_pde` (score-v1). Medians [min, max] over seeds; exact "
         "recovery = rate over seeds and members. Derivative error = cell-weighted nRMSE of the "
         "predicted field time derivative u_t on clean held-out test fields (a field-derivative "
         "metric; no state forecasts: PDE forecasting is not implemented).",
         "- timing: fit wall time, median of 3 repeats after 1 warm-up, one thread; memory: "
         "worker peak RSS and (candidate) tracemalloc peak of one fit.", ""]
    for adapter in ("candidate", "reference"):
        L += [f"## Accuracy: {adapter}", "",
              "| system | mode | form | noise | n | exact rec. | coef rel. err | deriv nRMSE | "
              "FP | FN | fit s | peak RSS MB | fit alloc MB | status |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in rep["accuracy"][adapter]:
            L.append(f"| {c['system']} | {c['mode']} | {c['form']} | {c['noise']:g} | "
                     f"{c['n_seeds']} | {_f(c['exact_recovery_rate'], '{:.2f}')} | "
                     f"{_rng(c['coef_rel_error'])} | {_rng(c['deriv_nrmse'])} | "
                     f"{_f(c['false_pos']['median'], '{:.2g}')} | "
                     f"{_f(c['false_neg']['median'], '{:.2g}')} | {_rng(c['fit_s'])} | "
                     f"{_f(c['peak_rss_mb']['median'], '{:.0f}')} | "
                     f"{_f(c['fit_alloc_peak_mb']['median'], '{:.1f}')} | "
                     f"{', '.join(f'{k} {v}' for k, v in c['status'].items())} |")
        L.append("")
    L += ["## Strong vs weak (candidate, paired by seed)", "",
          "| system | mode | noise | pairs | exact rec. strong | exact rec. weak | weak lower coef "
          "err | median ratio weak/strong | weak lower deriv err |", "|---|---|---|---|---|---|---|---|---|"]
    for c in rep["strong_vs_weak"]:
        L.append(f"| {c['system']} | {c['mode']} | {c['noise']:g} | {c['n_pairs']} | "
                 f"{c['exact_recovery']['strong']:.2f} | {c['exact_recovery']['weak']:.2f} | "
                 f"{c['weak_lower_coef_error']}/{c['n_pairs']} | "
                 f"{c['median_coef_error_ratio_weak_over_strong']:.3g} | "
                 f"{c['weak_lower_deriv_error']}/{c['n_pairs']} |")
    L += ["", "## PySINDy 2.1.0 parity (separate from accuracy)", "",
          "Matched cases only (1-D Burgers; shared and independent modes). Coefficients aligned "
          "by canonical term.", "",
          "| system | mode | form | noise | pairs | same support | median max abs coef diff | "
          "max of max abs coef diff | median deriv-pred rel diff | fit s cand / ref |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for c in rep["parity_summary"]:
        L.append(f"| {c['system']} | {c['mode']} | {c['form']} | {c['noise']:g} | {c['n']} | "
                 f"{c['same_support']}/{c['n']} | {_f(c['median_max_abs_coef_diff'])} | "
                 f"{_f(c['max_max_abs_coef_diff'])} | {_f(c['median_deriv_pred_rel_diff'])} | "
                 f"{_f(c['median_fit_s_candidate'])} / {_f(c['median_fit_s_reference'])} |")
    if rep.get("assessment"):
        L += ["", "## Hypotheses (preregistered, M5B_PROTOCOL.md §5)", ""] + \
            [f"- {a}" for a in rep["assessment"]]
    if rep.get("verification"):
        v = rep["verification"]
        L += ["", "## Numerical verification (sindy-bench/tools/m5b_verify.py)", "",
              "| derivative check | order | d | observed rates (refinement) | final max err |",
              "|---|---|---|---|---|"]
        for r in v["derivatives"]["finite_difference"]:
            L.append(f"| {r['case']} | {r['order']} | {r['d']} | "
                     f"{', '.join(f'{x:.2f}' for x in r['observed_rates'])} | "
                     f"{r['max_err'][-1]:.1e} |")
        sp = v["derivatives"]["spectral_max_err"]
        L += ["", f"Spectral d=1 max error at n={sp['n']}: "
              + ", ".join(f"{e:.1e}" for e in sp["d1"]),
              f"Axis permutation: max |difference| = {v['permutation']['max_abs_diff_after_permutation']:.1e}.",
              "", "Space/time swap: non-square input is rejected with: "
              f"\"{v['swap']['non_square_error']}\". A square field passes the shape check; the "
              f"swapped fit gives `{v['swap']['square_swapped']['equation']}` "
              f"(R² {v['swap']['square_swapped']['r2']:.3f}) against the correct "
              f"`{v['swap']['square_correct']['equation']}` (R² "
              f"{v['swap']['square_correct']['r2']:.4f}).", "",
              "Weak integrals vs Gauss-Legendre integrals of the analytic integrands (max abs "
              "error over 8 windows; same physical windows under refinement):", "",
              "| quantity | " + " | ".join(f"nt={r['nt']}" for r in v["weak"]["refinement"])
              + " | observed rates |", "|---|" + "---|" * (len(v["weak"]["refinement"]) + 1)]
        for q in v["weak"]["refinement"][0]["max_abs_err"]:
            L.append(f"| {q} | " + " | ".join(f"{r['max_abs_err'][q]:.1e}"
                                               for r in v["weak"]["refinement"])
                     + " | " + ", ".join(f"{x:.2f}" for x in v["weak"]["observed_rates"][q]) + " |")
        g = v["generators"]
        L += ["", "Generators: λ–ω space 64/128 vs 256: "
              f"{g['lambda_omega_space']['max_diff_64_vs_256']:.1e} / "
              f"{g['lambda_omega_space']['max_diff_128_vs_256']:.1e}; ETDRK4 time-step orders "
              f"{', '.join(f'{x:.2f}' for x in g['lambda_omega_time']['observed_order'])}; Burgers "
              f"512 vs 1024 solver points on the 256-point grid: "
              f"{g['burgers_space']['max_diff_512_vs_1024_on_256']:.1e}."]
    return "\n".join(L) + "\n"


def parity_summary(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["system"], r["mode"], r["form"], r["noise"])].append(r)
    out = []
    for (s, m, f, n), rs in sorted(cells.items()):
        md = [r.get("max_abs_coef_diff") for r in rs if "max_abs_coef_diff" in r]
        dp = [r.get("deriv_pred_rel_diff") for r in rs if "deriv_pred_rel_diff" in r]
        out.append({"system": s, "mode": m, "form": f, "noise": n, "n": len(rs),
                    "same_support": int(sum(bool(r.get("same_support")) for r in rs)),
                    "median_max_abs_coef_diff": float(np.median(md)) if md else None,
                    "max_max_abs_coef_diff": float(np.max(md)) if md else None,
                    "median_deriv_pred_rel_diff": float(np.median(dp)) if dp else None,
                    "median_fit_s_candidate": float(np.median([r["fit_s"]["candidate"]
                                                               for r in rs])),
                    "median_fit_s_reference": float(np.median([r["fit_s"]["reference"]
                                                               for r in rs]))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "reports" / "m5b_pde"))
    a = ap.parse_args()
    cdir, cand = _load(a.candidate)
    rdir, ref = _load(a.reference)
    par = parity(cand, ref)
    vpath = ROOT / "results" / "reports" / "m5b_verification.json"
    rep = {"protocol": runs.load_config(cdir)["protocol"]["protocol_id"],
           "candidate_run": cdir.name, "reference_run": rdir.name,
           "accuracy": {"candidate": accuracy(cand), "reference": accuracy(ref)},
           "strong_vs_weak": strong_vs_weak(cand), "parity": par,
           "parity_summary": parity_summary(par),
           "verification": json.loads(vpath.read_text()) if vpath.exists() else None}
    apath = Path(a.out).with_name(Path(a.out).name + "_assessment.json")
    if apath.exists():                       # hand-written assessment, checked against tables
        rep["assessment"] = json.loads(apath.read_text())
    out = Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1))
    out.with_suffix(".md").write_text(render(rep))
    print(render(rep))


if __name__ == "__main__":
    main()
