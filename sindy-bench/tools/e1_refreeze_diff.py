"""E1 re-freeze (D-0046): which records differ between the M7 baseline runs and the E1 runs.

For every case that compare_runs.py reports as different, open both output.npz files and list
the differing arrays; for JSON-valued arrays (m6c_json, selection records) descend into the JSON
and list every differing leaf path (full depth, timing keys ignored as in compare_runs). Writes a JSON summary and prints a table.
Usage: e1_refreeze_diff.py COMPARE_JSON RUN_A RUN_B OUT_JSON
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np


def _load(run, work):
    return np.load(Path(run) / "work" / work / "artifacts" / "output.npz", allow_pickle=False)


def _json_paths(a, b, ignore, prefix="", out=None):
    """Every leaf path at which two JSON values differ (full depth); keys in `ignore` (the
    timing keys that compare_runs.py --ignore-metadata also ignores) are skipped at any depth."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in ignore:
                continue
            if a.get(k, "<missing>") != b.get(k, "<missing>"):
                _json_paths(a.get(k), b.get(k), ignore, f"{prefix}{k}/", out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (u, v) in enumerate(zip(a, b)):
            if u != v:
                _json_paths(u, v, ignore, f"{prefix}[]/", out)
    elif a != b:
        out.append(prefix.rstrip("/") or "<root>")
    return out


def main(cmp_path, run_a, run_b, out_path):
    cmp = json.load(open(cmp_path))
    ignore = {"latency", "timings", "tune_wall_s", "wall_time"}      # timing only; settings shown
    arrays, paths, by_task = collections.Counter(), collections.Counter(), collections.Counter()
    n_diff = 0
    examples = {}
    for cid, c in cmp["cases"].items():
        if c["match"]:
            continue
        n_diff += 1
        task = cid.split("/")[1]
        by_task[task] += 1
        a, b = _load(run_a, c["work_a"]), _load(run_b, c["work_b"])
        for p in c["problems"]:
            arr = p.get("array")
            arrays[arr] += 1
            if arr in a.files and arr in b.files and a[arr].dtype.kind == "U":
                try:
                    ja, jb = json.loads(str(a[arr])), json.loads(str(b[arr]))
                except ValueError:
                    continue
                for q in sorted(set(_json_paths(ja, jb, ignore))):
                    paths[f"{arr}:{q}"] += 1
                    examples.setdefault(f"{arr}:{q}", cid)
    out = {"n_cases": cmp["n_cases"], "n_match": cmp["n_match"], "n_differ": n_diff,
           "differing_cases_by_task": dict(by_task), "differing_arrays": dict(arrays),
           "differing_json_paths": dict(paths.most_common()), "example_case": examples}
    Path(out_path).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "example_case"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
