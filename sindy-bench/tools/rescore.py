"""Rescore saved SINDy-Bench v1 case artifacts with bench-v2 (and re-verify the v1 scores).

    OMP_NUM_THREADS=1 ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/rescore.py \
        --run results/runs/R...-m7-baseline-default-v1-candidate-426b --out OUT_DIR \
        [--system lorenz] [--limit N] [--shard i/n] [--summary-only]

Read-only on the run directory: never writes there. For every verified case record:
1. regenerates the evaluator state with the frozen v1 evaluator (`evaluate.prepare` on the
   recorded case, into a scratch directory): clean test targets, truth, training scale;
2. checks that the regenerated inputs equal the saved ones (spec data hash, fit.npz and
   query.npz array by array) - the adapter saw exactly these inputs;
3. scores the saved `work/<key>/artifacts/output.npz` with the v1 scorer and compares every key
   the scorer returns with the stored record (`v1_reproduced`: exact equality, NaN == NaN): the
   correctness test of the rescoring path. The only tolerated difference is the last bits of
   `coef_rel_error` / `coef_err_true_rel` for string-valued terms (summation in hash order; see
   HASH_ORDER_KEYS), reported as `v1_reproduced_modulo_hash_order`;
4. adds `metrics.bench_v2` (evaluate_v2.bench_v2_block: reference scale, R15 names).
Writes OUT_DIR/cases/<key>.json (the stored record + `metrics.bench_v2` + `rescore` provenance)
and OUT_DIR/summary.json. Failed / timeout / unsupported records are copied unchanged (nothing to
score; the analysis charges them). bench_analysis_v2.py reads OUT_DIR like a run directory.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "sindy-bench")]
from sindy_bench import evaluate, evaluate_v2  # noqa: E402

RESCORE_VERSION = "rescore-v2"
DEFAULT_CFG = {"version": "bench-v2", "rescored_from_v1": True}


def same(a, b) -> bool:
    """Exact recursive equality of JSON-like values; NaN equals NaN."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a)
                          and math.isnan(b))
    return a == b


def jsonable(x):
    """The value as the runner stores it (json.dumps(default=str) round trip)."""
    return json.loads(json.dumps(x, default=str))


def diff_keys(a: dict, b: dict, prefix="") -> list[str]:
    out = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(prefix + k)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out += diff_keys(a[k], b[k], prefix + k + ".")
        elif not same(a[k], b[k]):
            out.append(prefix + k)
    return out


# score-v1 `coef_rel_error` (metrics.support_metrics) and bench-v1 `coef_err_true_rel`
# (bench.support) sum squared differences in the iteration order of a Python set of (output, term)
# keys; for string-valued terms (pendulum Fourier terms, PDE ("pde", ...) terms, history term
# names) that order depends on PYTHONHASHSEED, which the runner process does not fix, so the last
# bits of the stored value depend on the runner's hash seed. Such a difference is
# reported separately and accepted only within HASH_ORDER_RTOL.
HASH_ORDER_KEYS = ("coef_rel_error", "coef_err_true_rel")
HASH_ORDER_RTOL = 1e-12


def _get(d: dict, dotted: str):
    for k in dotted.split("."):
        d = d[k]
    return d


def hash_order_only(a: dict, b: dict, keys: list[str]) -> bool:
    for k in keys:
        if not k.split(".")[-1] in HASH_ORDER_KEYS:
            return False
        try:
            x, y = _get(a, k), _get(b, k)
            xs, ys = (x, y) if isinstance(x, list) else ([x], [y])   # PDE per-member lists
            if len(xs) != len(ys):
                return False
            for u, v in zip(xs, ys):
                u, v = float(u), float(v)
                if not abs(u - v) <= HASH_ORDER_RTOL * max(abs(u), abs(v)):
                    return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def _npz_equal(p: Path, q: Path) -> bool:
    a, b = np.load(p, allow_pickle=False), np.load(q, allow_pickle=False)
    return set(a.files) == set(b.files) and all(
        a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and
        np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f") for k in a.files)


def rescore_record(rec: dict, run_dir: Path, scratch: Path) -> dict:
    """-> {record with metrics.bench_v2, rescore provenance}."""
    key, case = rec["task_key"], rec["case"]
    adir = run_dir / "work" / key / "artifacts"
    info: dict = {"version": RESCORE_VERSION, "source_run": run_dir.name, "task_key": key}
    out = json.loads(json.dumps(rec))
    if rec["status"] != "completed":
        info["scored"] = False
        info["reason"] = f"status {rec['status']}: nothing to score (charged by the analysis)"
        out["rescore"] = info
        return out
    missing = [f for f in ("output.npz", "spec.json", "fit.npz", "query.npz")
               if not (adir / f).exists()]
    if missing:
        info.update(scored=False, reason=f"missing artifacts {missing}")
        out["rescore"] = info
        return out
    v1c = evaluate_v2.v1_case(case)
    sdir = scratch / key
    prep = evaluate.prepare(v1c, sdir)
    saved_spec = json.loads((adir / "spec.json").read_text())
    info["data_hash_match"] = saved_spec.get("data_hash") == prep["spec"].get("data_hash")
    info["inputs_match"] = all(_npz_equal(sdir / f, adir / f) for f in ("fit.npz", "query.npz")
                               if (sdir / f).exists())
    prep["spec"]["output_path"] = str(adir / "output.npz")
    result = {"status": "completed"}
    v1 = jsonable(evaluate.score(prep, result))
    stored = rec.get("metrics") or {}
    stored_sub = {k: stored.get(k, "<absent>") for k in v1}
    info["v1_reproduced"] = same(v1, stored_sub)
    if not info["v1_reproduced"]:
        info["v1_diff_keys"] = diff_keys(v1, stored_sub)[:50]
        info["v1_reproduced_modulo_hash_order"] = hash_order_only(v1, stored_sub,
                                                                  info["v1_diff_keys"])
    prep = evaluate_v2.add_v2_state(prep, case, DEFAULT_CFG)
    b2 = evaluate_v2.bench_v2_block(prep, result, v1)
    if b2 is not None:
        out["metrics"]["bench_v2"] = jsonable(b2)
    info["scored"] = b2 is not None
    out["rescore"] = info
    for f in sdir.iterdir():
        f.unlink()
    sdir.rmdir()
    return out


def load_records(run_dir: Path) -> list[dict]:
    from harness import runs
    return runs.results(run_dir)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--system", action="append", default=[])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th record from offset i")
    ap.add_argument("--summary-only", action="store_true", help="do not write case files")
    a = ap.parse_args(argv)
    run_dir, out_dir = Path(a.run).resolve(), Path(a.out).resolve()
    if out_dir.is_relative_to(run_dir) or out_dir == run_dir:
        raise SystemExit("the output directory must be outside the run directory")
    recs = sorted(load_records(run_dir),
                  key=lambda r: (r["case"]["system"], r["case"]["seed"], r["case"]["case_id"]))
    if a.system:
        recs = [r for r in recs if r["case"]["system"] in a.system]
    i, n = (int(v) for v in a.shard.split("/"))
    recs = recs[i::n][:a.limit]
    (out_dir / "cases").mkdir(parents=True, exist_ok=True)
    stats = Counter()
    bad = []
    with tempfile.TemporaryDirectory(prefix="rescore-") as tmp:
        for r in recs:
            try:
                o = rescore_record(r, run_dir, Path(tmp))
            except Exception as exc:  # visible, never silent
                stats["error"] += 1
                bad.append({"case_id": r["case"]["case_id"], "error": f"{type(exc).__name__}: "
                            f"{exc}"})
                continue
            ri = o["rescore"]
            stats["records"] += 1
            stats[f"status_{r['status']}"] += 1
            for k in ("scored", "v1_reproduced", "v1_reproduced_modulo_hash_order",
                      "data_hash_match", "inputs_match"):
                if k in ri:
                    stats[f"{k}_{bool(ri[k])}"] += 1
            if (ri.get("v1_reproduced") is False and not
                    ri.get("v1_reproduced_modulo_hash_order")) or \
                    ri.get("inputs_match") is False or ri.get("data_hash_match") is False:
                bad.append({"case_id": r["case"]["case_id"], **ri})
            if not a.summary_only:
                (out_dir / "cases" / f"{r['task_key']}.json").write_text(
                    json.dumps(o, indent=1, default=str))
    summary = {"version": RESCORE_VERSION, "run": run_dir.name, "shard": a.shard,
               "systems": a.system or "all", "counts": dict(sorted(stats.items())),
               "problems": bad}
    (out_dir / f"summary.{i}of{n}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "problems"}, indent=1))
    print(f"problems: {len(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
