"""Compare two run directories case by case, bitwise (M6.5c: m6c-pilot-v1r-v1 vs
R20261227-230132).

    python sindy-bench/tools/compare_runs.py RUN_A RUN_B [--inputs] [--ignore-json-key K ...]
                                             [--ignore-metadata] [--json OUT.json]

Cases are matched by `case.case_id` from the latest `input.a<k>.json` of each work directory
(the work-directory key depends on the protocol id, the case id does not). For each matched
case, every array of every adapter output (`artifacts/*.npz` except the evaluator-written
inputs fit.npz and query.npz) is compared by dtype, shape and raw bytes (NaN positions
included). A 0-d string array that holds JSON (e.g. `m6c_json`) is also compared after removing
the keys given by --ignore-json-key at any depth (default: `timings`, wall-clock times that
differ between runs by nature). --ignore-metadata adds the other keys that are run metadata rather
than results (METADATA_KEYS: `latency`, `tune_wall_s`, `wall_time` are wall-clock times;
`settings` is the configuration echo, which the M6.5c adapters record differently, e.g. the pool
split settings as None and no HT `lags`). The M6.5c replication check (M7 review M7-R14) needs
it: with the default list no m6c case matches, only because of these keys. The raw-byte result is
always reported too. The case status
(result.a<k>.json "status") must agree.

--inputs also compares fit.npz and query.npz: arrays present in only one run are listed
(m6c-pilot-v1r-v1 has no x_query/x0 by design), and common arrays must be bitwise equal.

Exit status: 0 if every case matches (ignoring the listed JSON keys), 1 otherwise."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

INPUT_FILES = ("fit.npz", "query.npz")
METADATA_KEYS = ("latency", "tune_wall_s", "wall_time", "settings")


def _latest(work: Path, stem: str) -> Path | None:
    files = sorted(work.glob(f"{stem}.a*.json"),
                   key=lambda f: int(re.search(r"\.a(\d+)\.json$", f.name).group(1)))
    return files[-1] if files else None


def cases(run: Path) -> dict[str, Path]:
    # bench-v2 worker inputs carry no case id (M7-R7 isolation); the runner's case records
    # (cases/<task_key>.json) map the work directory back to it.
    by_key = {}
    for f in (run / "cases").glob("*.json"):
        r = json.loads(f.read_text())
        by_key[r["task_key"]] = r["case"]["case_id"]
    out = {}
    for w in sorted((run / "work").iterdir()):
        inp = _latest(w, "input")
        if inp is None:
            continue
        cid = json.loads(inp.read_text())["case"].get("case_id") or by_key.get(w.name)
        if cid is None:
            raise ValueError(f"{run.name}: no case id for work directory {w.name}")
        if cid in out:
            raise ValueError(f"{run.name}: case {cid} appears in two work directories")
        out[cid] = w
    return out


def _status(w: Path):
    r = _latest(w, "result")
    return None if r is None else json.loads(r.read_text()).get("status")


def _strip(obj, keys):
    if isinstance(obj, dict):
        return {k: _strip(v, keys) for k, v in obj.items() if k not in keys}
    if isinstance(obj, list):
        return [_strip(v, keys) for v in obj]
    return obj


def _same_bytes(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _json_of(a):
    if a.ndim == 0 and a.dtype.kind == "U":
        try:
            return json.loads(str(a))
        except ValueError:
            return None
    return None


def compare_npz(fa: Path, fb: Path, ignore, inputs=False) -> list[dict]:
    """Mismatches between two .npz files (one dict per problem)."""
    za, zb = np.load(fa, allow_pickle=False), np.load(fb, allow_pickle=False)
    out = []
    for k in sorted(set(za.files) - set(zb.files)):
        out.append({"array": k, "problem": "only in A", "expected": inputs})
    for k in sorted(set(zb.files) - set(za.files)):
        out.append({"array": k, "problem": "only in B", "expected": inputs})
    for k in sorted(set(za.files) & set(zb.files)):
        a, b = za[k], zb[k]
        if _same_bytes(a, b):
            continue
        ja, jb = _json_of(a), _json_of(b)
        if ja is not None and jb is not None and _strip(ja, ignore) == _strip(jb, ignore):
            out.append({"array": k, "problem": f"raw bytes differ only in ignored JSON keys "
                        f"{sorted(ignore)}", "expected": True})
            continue
        rec = {"array": k, "problem": "differs", "expected": False,
               "dtype": [str(a.dtype), str(b.dtype)], "shape": [list(a.shape), list(b.shape)]}
        if a.shape == b.shape and a.dtype.kind == "f" and b.dtype.kind == "f":
            fin = np.isfinite(a) & np.isfinite(b)
            rec["nan_pattern_equal"] = bool(np.array_equal(np.isnan(a), np.isnan(b)))
            rec["n_differ"] = int(np.sum(a != b) - np.sum(np.isnan(a) & np.isnan(b)))
            if fin.any():
                rec["max_abs_diff"] = float(np.max(np.abs(a[fin] - b[fin])))
        out.append(rec)
    return out


def compare(run_a: Path, run_b: Path, ignore=("timings",), inputs=False) -> dict:
    ca, cb = cases(run_a), cases(run_b)
    rep = {"run_a": str(run_a), "run_b": str(run_b), "ignored_json_keys": sorted(ignore),
           "only_in_a": sorted(set(ca) - set(cb)), "only_in_b": sorted(set(cb) - set(ca)),
           "cases": {}}
    for cid in sorted(set(ca) & set(cb)):
        wa, wb = ca[cid], cb[cid]
        probs = []
        sa, sb = _status(wa), _status(wb)
        if sa != sb:
            probs.append({"array": None, "problem": f"status {sa} vs {sb}", "expected": False})
        names_a = {f.name for f in (wa / "artifacts").glob("*.npz")}
        names_b = {f.name for f in (wb / "artifacts").glob("*.npz")}
        for n in sorted(names_a | names_b):
            if n in INPUT_FILES and not inputs:
                continue
            if n not in names_a or n not in names_b:
                probs.append({"array": None, "problem": f"file {n} only in "
                              f"{'A' if n in names_a else 'B'}", "expected": False})
                continue
            for p in compare_npz(wa / "artifacts" / n, wb / "artifacts" / n, set(ignore),
                                 inputs=n in INPUT_FILES):
                probs.append({"file": n, **p})
        n_arrays = sum(len(np.load(wa / "artifacts" / n).files) for n in names_a & names_b
                       if inputs or n not in INPUT_FILES)
        rep["cases"][cid] = {"work_a": wa.name, "work_b": wb.name, "n_arrays": n_arrays,
                             "status": [sa, sb], "problems": probs,
                             "match": not any(not p["expected"] for p in probs)}
    rep["n_cases"] = len(rep["cases"])
    rep["n_match"] = sum(c["match"] for c in rep["cases"].values())
    rep["n_arrays"] = sum(c["n_arrays"] for c in rep["cases"].values())
    rep["ok"] = (rep["n_match"] == rep["n_cases"] and not rep["only_in_a"]
                 and not rep["only_in_b"])
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--inputs", action="store_true",
                    help="also compare the evaluator-written fit.npz and query.npz")
    ap.add_argument("--ignore-json-key", action="append", default=None,
                    help="JSON key ignored inside 0-d JSON string arrays (default: timings)")
    ap.add_argument("--ignore-metadata", action="store_true",
                    help="also ignore METADATA_KEYS (wall-clock times and the settings echo)")
    ap.add_argument("--json", type=Path, help="write the full report here")
    a = ap.parse_args(argv)
    ignore = ("timings",) if a.ignore_json_key is None else tuple(a.ignore_json_key)
    if a.ignore_metadata:
        ignore = tuple(sorted(set(ignore) | set(METADATA_KEYS)))
    rep = compare(a.run_a, a.run_b, ignore, a.inputs)
    for cid, c in rep["cases"].items():
        bad = [p for p in c["problems"] if not p["expected"]]
        note = [p for p in c["problems"] if p["expected"]]
        print(f"{'OK      ' if c['match'] else 'MISMATCH'} {cid} ({c['n_arrays']} arrays"
              + (f", {len(note)} expected difference(s)" if note else "") + ")")
        for p in bad:
            print(f"    {p.get('file', '')}:{p['array']}: {p['problem']}"
                  + "".join(f" {k}={p[k]}" for k in ("shape", "n_differ", "max_abs_diff",
                                                      "nan_pattern_equal") if k in p))
    for side in ("only_in_a", "only_in_b"):
        for cid in rep[side]:
            print(f"MISSING  {cid} ({side})")
    print(f"{rep['n_match']} of {rep['n_cases']} cases match ({rep['n_arrays']} arrays; ignored "
          f"JSON keys {rep['ignored_json_keys']}); only in A: {len(rep['only_in_a'])}, only in "
          f"B: {len(rep['only_in_b'])}")
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
