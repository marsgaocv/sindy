"""Comparator self-test (MASTER_PLAN §4.1 D): replay a run against itself and against a
deliberately perturbed copy, and check that the differential runner flags exactly the injected cases.

Usage: python comparator_selftest.py RUN_ID OUT_DIR
Copies RUN_ID's results into OUT_DIR/runs/ twice: an identical copy and a perturbed copy. It never
modifies results/runs/. Writes OUT_DIR/injections.json, the declared ground truth. Then run
  SINDY_RUNS_DIR=OUT_DIR/runs ./h diff <copy> <perturbed>
and compare the reported classes with injections.json (tests/differential/test_selftest_run.py does this).

Injections, applied to the first case of each listed system after sorting by case id:
  coef_scale   multiply the largest-magnitude coefficient by (1 + 1e-3)  -> coef_mismatch
  support_drop set the largest-magnitude coefficient to 0                -> support_mismatch
  forecast_nan put NaN in one forecast entry                             -> coef agree, forecast flagged
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _copy_run(src: Path, dst: Path):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("logs", "*.lock"))


def main(run_id: str, out: Path) -> dict:
    src = next(d for d in (ROOT / "results" / "runs").glob(f"{run_id}*") if d.is_dir())
    runs = out / "runs"
    if runs.exists():
        shutil.rmtree(runs)
    runs.mkdir(parents=True)
    base = runs / (src.name + "-COPY")
    pert = runs / (src.name + "-PERTURBED")
    _copy_run(src, base)
    _copy_run(src, pert)
    cases = sorted((json.loads(f.read_text()) for f in (pert / "cases").glob("*.json")),
                   key=lambda r: r["case"]["case_id"])
    done = [r for r in cases if r["status"] == "completed"]
    systems = sorted({r["case"]["system"] for r in done})
    plan = ["coef_scale", "support_drop", "forecast_nan"]
    inj = {}
    for kind, sysname in zip(plan, systems):
        r = next(r for r in done if r["case"]["system"] == sysname)
        f = pert / "work" / r["task_key"] / "artifacts" / "output.npz"
        d = dict(np.load(f, allow_pickle=False))
        c = d["coef"].copy()
        i, j = np.unravel_index(np.argmax(np.abs(c)), c.shape)
        if kind == "coef_scale":
            c[i, j] *= 1 + 1e-3
        elif kind == "support_drop":
            c[i, j] = 0.0
        else:
            fc = d["forecast"].copy()
            fc.flat[fc.size // 2] = np.nan
            d["forecast"] = fc
        d["coef"] = c
        np.savez(f, **d)
        inj[r["case"]["case_id"]] = {"kind": kind, "index": [int(i), int(j)]}
    (out / "injections.json").write_text(json.dumps(
        {"source_run": src.name, "copy": base.name, "perturbed": pert.name,
         "injections": inj}, indent=1))
    return inj


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1], Path(sys.argv[2])), indent=1))
