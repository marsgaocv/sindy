"""M6c exploratory (post hoc): F1 / test score / active terms of each criterion under the
preregistered rule (auto: tolerance 5 % + fewest terms) versus plain argmin, from the saved pool
tables. Usage: python sindy-bench/tools/m6c_rule_check.py RUN_DIR"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from sindy import select as sel
run = Path(sys.argv[1])
cfg = json.loads((run / "config.json").read_text()); cases = {c["task_key"]: c for c in cfg["cases"]}
print("EXPLORATORY / POST HOC (not preregistered): M6c rule check from the saved pools of " + run.name + "; columns per pick: (mean support F1, mean test forecast score, mean active terms). See results/reports/m6c_findings.md section 3.")
acc = defaultdict(lambda: defaultdict(list))
for f in sorted((run / "cases").glob("*.json")):
    d = json.loads(f.read_text()); c = cases[d["task_key"]]
    m = (d.get("metrics") or {}).get("m6c") or {}
    if "pool" not in m: continue
    tab = json.loads(str(np.load(d["artifacts"]["output"])["m6c_json"]))["arms"]["pool"]["table"]
    cand = m["pool"]["candidates"]
    cell = f"{c['system']}/{c['grid']['system.noise']:g}"
    for crit in ("derivative", "rollout"):
        for rule in ("auto", "min"):
            i, _ = sel.select(tab, crit, rule=rule)
            acc[cell][f"{crit}/{rule}"].append((cand[i].get("support_f1", np.nan), cand[i]["score"], cand[i].get("n_active", np.nan)))
for cell, d in sorted(acc.items()):
    print(cell, {k: tuple(round(float(np.nanmean([x[j] for x in v])), 3) for j in range(3)) for k, v in d.items()})
