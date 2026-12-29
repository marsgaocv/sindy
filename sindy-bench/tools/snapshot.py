"""Development-trajectory snapshot (plan §10.1 "Snapshot", §9.4; user M3 requirement 5).

Appends one JSON record to results/trajectory/<milestone>.jsonl with:
  revision (commit, dirty flag), LOC/complexity per package module (code_counts rules),
  collected package tests and the FEATURE_MATRIX rows they cover (pytest marker `cap`),
  and a fixed micro-benchmark (fit/rollout time, peak RSS, coefficient and rollout error).
The benchmark runs in a fresh subprocess of the sindy-dev interpreter so RSS is per-snapshot.

Usage: python sindy-bench/tools/snapshot.py --milestone M3 --label "after optimizers"
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from code_counts import count  # noqa: E402

PY = os.environ.get("SINDY_DEV_PY", str(Path.home() / "anaconda3/envs/sindy-dev/bin/python"))

BENCH = r"""
import json, resource, time, sys
import numpy as np
from scipy.integrate import solve_ivp
out = {}
try:
    import sindy
except Exception as e:  # package not built yet
    print(json.dumps({"available": False, "reason": repr(e)})); sys.exit(0)
def lorenz(t, x): return [10*(x[1]-x[0]), x[0]*(28-x[2])-x[1], x[0]*x[1]-8/3*x[2]]
dt_ = 0.002; t = np.arange(0, 10, dt_)
X = solve_ivp(lorenz, (t[0], t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12).y.T
true = np.zeros((10, 3)); true[1, 0], true[2, 0] = -10, 10; true[1, 1], true[2, 1] = 28, -1
true[6, 1] = -1; true[3, 2] = -8/3; true[5, 2] = 1   # rows: 1 x y z x2 xy xz y2 yz z2
def run():
    return sindy.SINDy(library=sindy.Polynomial(2), optimizer=sindy.STLSQ(threshold=0.1),
                       differentiation=sindy.FiniteDifference()).fit(X, dt=dt_)
m = run(); ts = []
for _ in range(7):
    t0 = time.perf_counter(); run(); ts.append(time.perf_counter() - t0)
out["fit_lorenz_ms"] = 1e3 * sorted(ts)[3]
out["coef_max_abs_err_lorenz"] = float(np.max(np.abs(m.coefficients() - true)))
x0 = [8.0, 7.0, 27.0]; tt = np.arange(0, 1, dt_)
ref = solve_ivp(lorenz, (0, tt[-1]), x0, t_eval=tt, rtol=1e-12, atol=1e-12).y.T
t0 = time.perf_counter(); f = m.forecast(x0, t=tt); out["forecast_lorenz_1s_ms"] = 1e3*(time.perf_counter()-t0)
out["forecast_rms_err_1s"] = float(np.sqrt(np.mean((f.states - ref[1:])**2)))
out["forecast_ok"] = bool(f.status.ok)
out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
out["available"] = True
print(json.dumps(out))
"""


def _git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def tests_and_caps() -> dict:
    """Collect package tests (tests/sindy) and the `cap` marker IDs they carry."""
    tdir = ROOT / "tests" / "sindy"
    if not tdir.exists():
        return {"collected": 0, "caps": []}
    r = subprocess.run([PY, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                        str(tdir)], cwd=ROOT, capture_output=True, text=True)
    m = re.search(r"(\d+) tests? collected", r.stdout)
    collected = int(m.group(1)) if m else 0
    caps = set()
    for f in tdir.rglob("test_*.py"):
        for mm in re.finditer(r"(?:mark\.cap|@cap)\(([^)]*)\)", f.read_text()):
            caps.update(re.findall(r"['\"]([A-Z]+-[A-Z0-9]+)['\"]", mm.group(1)))
    return {"collected": collected, "caps": sorted(caps)}


def matrix_targets(milestone: str) -> list[str]:
    rows = [json.loads(line) for line in (ROOT / "research/upstream/capability_rows.jsonl").open()]
    tag = f"native-{milestone}"
    out = [r["id"] for r in rows if r.get("disposition") == tag]
    out += [r["id"] for r in rows if r.get("table") == "plan-requirement"
            and str(r.get("target", "")).startswith(tag)]
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--milestone", default="M3")
    ap.add_argument("--label", required=True)
    ap.add_argument("--no-bench", action="store_true")
    a = ap.parse_args()
    pkg = ROOT / "src" / "sindy"
    modules = {p.relative_to(pkg).as_posix(): count(p) for p in sorted(pkg.rglob("*.py"))}
    total = count(pkg) if modules else {}
    tc = tests_and_caps()
    targets = matrix_targets(a.milestone)
    covered = sorted(set(tc["caps"]) & set(targets))
    bench = {"skipped": True}
    if not a.no_bench:
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        r = subprocess.run([PY, "-c", BENCH], capture_output=True, text=True, env=env, cwd=ROOT)
        try:
            bench = json.loads(r.stdout.strip().splitlines()[-1])
        except Exception:  # noqa: BLE001
            bench = {"available": False, "stderr_tail": r.stderr[-800:]}
    rec = {
        "schema": "snapshot/v1", "milestone": a.milestone, "label": a.label,
        "ts": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD"), "dirty": bool(_git("status", "--porcelain", "src", "tests")),
        "package_total": total, "modules": modules,
        "tests_collected": tc["collected"], "caps_with_tests": tc["caps"],
        "matrix_targets": len(targets), "matrix_targets_covered": len(covered),
        "matrix_targets_uncovered": sorted(set(targets) - set(covered)),
        "bench": bench,
    }
    out = ROOT / "results" / "trajectory" / f"{a.milestone.lower()}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    print(json.dumps({k: rec[k] for k in ("label", "commit", "tests_collected",
                                          "matrix_targets_covered", "matrix_targets")}),
          json.dumps(total), json.dumps(bench))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
