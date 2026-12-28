"""M6c exploratory (post hoc, labelled as such in the report): rank agreement between each
validation criterion and the test outcomes across the pool candidates of every case.
Spearman rho per case between validation rollout / derivative error and the test forecast
score, and between validation derivative error and -F1; median per cell.
Usage: python sindy-bench/tools/m6c_criterion_validity.py RUN_DIR > out.json"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

run = Path(sys.argv[1])
cfg = json.loads((run / "config.json").read_text())
cases = {c["task_key"]: c for c in cfg["cases"]}
acc = defaultdict(lambda: defaultdict(list))
for f in sorted((run / "cases").glob("*.json")):
    d = json.loads(f.read_text())
    c = cases[d["task_key"]]
    m = (d.get("metrics") or {}).get("m6c") or {}
    if "pool" not in m:
        continue
    o = np.load(d["artifacts"]["output"])
    tab = json.loads(str(o["m6c_json"]))["arms"]["pool"]["table"]
    cand = m["pool"]["candidates"]
    cell = f"{c['system']}/{c['grid']['preset']}/{c['grid']['system.noise']:g}"
    test_score = np.array([x["score"] for x in cand])
    f1 = np.array([x.get("support_f1", np.nan) for x in cand], dtype=float)
    for crit in ("rollout", "derivative", "one_step"):
        v = np.array([r.get(crit, np.nan) for r in tab], dtype=float)
        ok = np.isfinite(v) & np.isfinite(test_score)
        if ok.sum() > 5 and np.ptp(v[ok]) > 0 and np.ptp(test_score[ok]) > 0:
            acc[cell][f"{crit}~test_score"].append(spearmanr(v[ok], test_score[ok])[0])
        ok = np.isfinite(v) & np.isfinite(f1)
        if ok.sum() > 5 and np.ptp(v[ok]) > 0 and np.ptp(f1[ok]) > 0:
            acc[cell][f"{crit}~(-F1)"].append(spearmanr(v[ok], -f1[ok])[0])
out = {cell: {k: {"median_rho": float(np.median(v)), "n": len(v)} for k, v in d.items()}
       for cell, d in sorted(acc.items())}
out = {"_label": "EXPLORATORY / POST HOC (not preregistered): Spearman rank agreement between "
        "validation criteria and test outcomes across pool candidates, per case, median per "
        "cell; rollout, derivative and one-step criteria only. Run: " + run.name, **out}
print(json.dumps(out, indent=1))
