"""Tabulate a run's per-case metrics (used by docs and reports)."""
import glob
import json
import sys

KEYS = ["support_f1", "exact_recovery", "coef_rel_error", "n_active", "deriv_nrmse",
        "forecast_nrmse_h0.25", "vpt_mean", "forecast_failure_rate"]


def table(run_dir, keys=KEYS, timing=("fit_s_median", "predict_s", "simulate_s")):
    rows = []
    for f in sorted(glob.glob(f"{run_dir}/cases/*.json")):
        r = json.load(open(f))
        m, t = r["metrics"], r.get("timings", {})
        rows.append([r["case"]["case_id"], r["status"]] +
                    [m.get(k, "–") for k in keys] + [t.get(k, "–") for k in timing])
    rows.sort()
    head = ["case", "status", *keys, *timing]
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)  # noqa: E731
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(out)


if __name__ == "__main__":
    print(table(sys.argv[1]))
