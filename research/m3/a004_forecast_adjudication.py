"""Adjudicate candidate-vs-reference forecast mismatches in a differential run pair.

For each case flagged output_mismatch (coefficients agree), integrate the CANDIDATE's fitted
model and the REFERENCE's fitted model with DOP853 at rtol=atol=1e-13 from the same query
initial condition and compare each adapter's LSODA(1e-10) forecast to its own high-accuracy
rollout.  If both adapters' errors are of the size of the candidate–reference difference, the
mismatch is LSODA global error amplified by step-sequence divergence, not an implementation
difference.  Usage: python research/m3/a004_forecast_adjudication.py REF_RUN CAND_RUN
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
from sindy_bench.evaluate import _canon  # noqa: E402,F401


def load(run):
    out = {}
    for f in (ROOT / "results/runs" / run / "cases").glob("*.json"):
        d = json.loads(f.read_text())
        w = ROOT / "results/runs" / run / "work" / d["task_key"] / "artifacts"
        out[d["case"]["case_id"]] = (d, w)
    return out


def rhs_from(terms, coef):
    """Canonical terms: exponent tuples, or ["sin"|"cos", k, i]."""
    def phi(x):
        out = []
        for t in terms:
            if t and isinstance(t[0], str):
                fn = np.sin if t[0] == "sin" else np.cos
                out.append(fn(t[1] * x[t[2]]))
            else:
                out.append(np.prod(np.power(x, np.array(t, dtype=float))))
        return np.array(out)

    def f(_t, x):
        return phi(x) @ coef
    return f


def main(ref_run, cand_run, max_cases=10**6, triage_dir=None):
    ref, cand = load(ref_run), load(cand_run)
    rows = []
    for cid in sorted(set(ref) & set(cand)):
        (_, wr), (_, wc) = ref[cid], cand[cid]
        o_r, o_c = np.load(wr / "output.npz", allow_pickle=True), np.load(wc / "output.npz", allow_pickle=True)
        q = np.load(wc / "query.npz", allow_pickle=True)
        if "forecast" not in o_r or "forecast" not in o_c:
            continue
        fr, fc = o_r["forecast"][0], o_c["forecast"][0]
        diff = float(np.max(np.abs(fr - fc)))
        if triage_dir is None and diff < 1e-6:
            continue
        rep = None
        if triage_dir is not None:
            rep = Path(triage_dir) / (cid.replace("/", "__").replace("=", "-") + ".json")
            if not rep.exists():
                continue
        tr = json.loads(str(o_r["terms_json"]))
        tc = json.loads(str(o_c["terms_json"]))
        t = q["t_forecast"] if "t_forecast" in q else None
        x0 = q["x0"][0] if "x0" in q else None
        if t is None or x0 is None:
            print("query keys:", list(q.keys()), file=sys.stderr)
            return
        res = {}
        for name, terms, coef, fc_ in (("reference", tr, o_r["coef"], fr), ("candidate", tc, o_c["coef"], fc)):
            s = solve_ivp(rhs_from(terms, coef), (t[0], t[-1]), x0, t_eval=t, method="DOP853",
                          rtol=1e-13, atol=1e-13)
            n = min(len(s.t), len(fc_))
            res[name] = float(np.max(np.abs(fc_[:n] - s.y.T[:n])))
        env = max(res["reference"], res["candidate"])
        verdict = "numerical_ambiguity" if diff <= 2 * env else "unresolved"
        row = {"case": cid, "cand_vs_ref": diff, "ref_err_vs_dop853": res["reference"],
               "cand_err_vs_dop853": res["candidate"], "triage": verdict}
        rows.append(row)
        if rep is not None:
            d = json.loads(rep.read_text())
            d["triage"] = verdict
            d["triage_evidence"] = {
                "method": "research/m3/a004_forecast_adjudication.py: each side's LSODA(1e-10) forecast vs "
                          "DOP853(1e-13) rollout of its own fitted model; numerical_ambiguity iff "
                          "|cand-ref| <= 2*max(own integrator errors)", **row}
            rep.write_text(json.dumps(d, indent=1))
        if len(rows) >= max_cases:
            break
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], triage_dir=sys.argv[3] if len(sys.argv) > 3 else None)
