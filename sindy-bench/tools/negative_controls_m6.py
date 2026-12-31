"""M6 negative controls: inject deliberate one-line defects into a temporary copy of src/sindy
and require the independent oracles (sindy-bench/oracles/m6_oracles.py) to detect each one.
The unmodified package must pass every oracle (specificity). Same method as
negative_controls_m5.py (M4 and M5 tools stay frozen).

Writes m6_negative_controls.json and .md to --out (default results/reports). Usage:
    python sindy-bench/tools/negative_controls_m6.py [--out DIR]
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = Path.home() / "anaconda3/envs/sindy-dev/bin/python"
ORACLES = ROOT / "sindy-bench/oracles/m6_oracles.py"

# name: (file, old, new, occurrence (0-based; the pattern must exist at least that often),
#        class, why)
DEFECTS = {
    # ---------------------------------------------------------------- forecasting
    "history-windows-cross-trajectories": (
        "forecasting.py",
        "ys, us, n_u, _, names, _ = self._prepare(y, dt, t, u, feature_names, control_names)",
        "ys, us, n_u, _, names, _ = self._prepare(np.vstack(y) if isinstance(y, list) else y, "
        "dt, t, u, feature_names, control_names)", 0, "forecasting",
        "HistoryModel concatenates a list of trajectories before building delay windows, so "
        "windows span the boundary"),
    "delay-window-lag-order": (
        # re-anchored at M8f (D-0044): lag_step adds the spacing `step`; same defect
        "forecasting.py", "return np.hstack([y[k - j * step] for j in range(lags)]), y[k + reach], k",
        "return np.hstack([y[k - (lags - 1 - j) * step] for j in range(lags)]), y[k + reach], k", 0,
        "forecasting",
        "delay_windows stores the lags oldest-first while forecast windows are newest-first"),
    "direct-target-off-by-one": (
        "forecasting.py", "zi, ti, _ = delay_windows(yi, self.lags, reach=h)",
        "zi, ti, _ = delay_windows(yi, self.lags, reach=h + 1)", 0, "forecasting",
        "DirectForecaster regresses horizon h on the target y[k+h+1]"),
    "forecast-includes-last-observation": (
        "forecasting.py", "out = BatchForecast(t, states[:, 1:, :d], st)",
        "out = BatchForecast(t, states[:, :-1, :d], st)", 0, "forecasting",
        "delay-model rollout returns the last observed sample as the first prediction"),
    "context-times-shifted": (
        "forecasting.py", "tf = t_last + scale * np.arange(1, horizon + 1, dtype=np.float64)",
        "tf = t_last + scale * np.arange(0, horizon, dtype=np.float64)", 0, "forecasting",
        "context forecast times start at t_last instead of t_last + dt"),
    "context-wrong-initial-state": (
        # re-anchored at M8b (D-0039): the v1 engine is now `_rollout`; same defect
        "forecasting.py", "uf])\n        out = model._rollout(c[-1], steps=horizon, u=cu)",
        "uf])\n        out = model._rollout(c[-2], steps=horizon, u=cu)", 0, "forecasting",
        "state context forecast integrates from the second-to-last context sample"),
    "linear-ar-window-reversed": (
        "baselines.py", "            z.append(zi)\n            tg.append(ti)",
        "            z.append(zi[:, ::-1])\n            tg.append(ti)", 0, "forecasting",
        "LinearAR fits on reversed window columns (forecast windows are newest-first)"),
    # ---------------------------------------------------------------- selection: leakage
    "leak-pool-thresholds-train-valid": (
        "select.py",
        "data, sp.folds[0].train, library=library, optimizer=optimizer,",
        "data, list(sp.folds[0].train) + [s for un in sp.folds[0].valid for s in un], "
        "library=library, optimizer=optimizer,", 0, "leakage",
        "candidate-pool threshold grid computed from train + validation rows"),
    "leak-segment-overrun": (
        "select.py", "x = self.xs[s.traj][s.start:s.stop]",
        "x = self.xs[s.traj][s.start:s.stop + 3]", 0, "leakage",
        "every segment slice reads 3 samples into the next block (the purge gap) before "
        "differentiation / smoothing"),
    "leak-purge-zero": (
        "select.py",
        "purge = max([reach(d, h_min) for d in probe] + [reach(reference, h_min)]) + 1 \\",
        "purge = 0 * max([reach(d, h_min) for d in probe] + [reach(reference, h_min)]) \\", 0,
        "leakage",
        "purge set to 0 although the pool holds filters with reach up to 16: training rows abut "
        "validation rows (near-duplicates), the block formerly purged is used for training"),
    "leak-valid-into-test": (
        "select.py", "end = n - n_te - (purge if n_te else 0)",
        "end = n - (purge if n_te else 0)", 0, "leakage",
        "validation block placed without subtracting the sealed tail: it overlaps the test "
        "samples"),
    "refit-reads-gap": (
        "select.py", "segs = list(last.train) + [s for un in last.valid for s in un]",
        "segs = _merge(list(last.train) + [s for un in last.valid for s in un], sp)", 0,
        "leakage", "refit=True refits on one contiguous segment, reading the purge gap"),
    # ---------------------------------------------------------------- selection: rules / criteria
    "tolerance-most-terms": (
        "select.py", 'return (table[i]["n_terms"], -sp if np.isfinite(sp) else 0.0, i)',
        'return (-table[i]["n_terms"], -sp if np.isfinite(sp) else 0.0, i)', 0, "selection",
        "tie-break picks the eligible candidate with the most active terms"),
    "tie-break-smallest-sparsity": (
        "select.py", 'return (table[i]["n_terms"], -sp if np.isfinite(sp) else 0.0, i)',
        'return (table[i]["n_terms"], sp if np.isfinite(sp) else 0.0, i)', 0, "selection",
        "second tie-break prefers the smallest threshold instead of the largest"),
    "one-se-without-sqrt-n": (
        "select.py", "se = float(np.std(units[best], ddof=1) / np.sqrt(n_units))",
        "se = float(np.std(units[best], ddof=1))", 0, "selection",
        "1-SE rule uses the standard deviation instead of the standard error"),
    "rollout-failure-charged-zero": (
        "select.py", "e = np.where(bad[:, hz], MAX_ERROR, np.minimum(e, MAX_ERROR))",
        "e = np.where(bad[:, hz], 0.0, np.minimum(e, MAX_ERROR))", 0, "selection",
        "failed (diverged) rollouts charged 0 instead of the cap 10"),
    "rollout-scale-validation": (
        "select.py", "fold_scales = [_scales(data, f.train, ref) for f in sp.folds]",
        "fold_scales = [_scales(data, [s for u in f.valid for s in u], ref) for f in sp.folds]",
        0, "selection", "criterion normalization by the validation instead of the training scale"),
    "refit-training-only": (
        "select.py", "segs = list(last.train) + [s for un in last.valid for s in un]",
        "segs = list(last.train)", 0, "selection",
        "refit=True refits on the training block only"),
}


def _env():
    return {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "PATH": "/usr/bin:/bin"}


def run_oracles(src: Path) -> dict:
    p = subprocess.run([str(PY), "-I", str(ORACLES), str(src)], capture_output=True, text=True,
                       env=_env(), timeout=900)
    if p.returncode:
        return {"_crash": {"ok": False, "value": None, "tol": 0.0, "what": "oracle run crashed",
                           "error": p.stderr[-2000:]}}
    r = json.loads(p.stdout)
    pkg = r.pop("_package")["what"]
    if not pkg.startswith(str(src)):               # guard: oracles must import the copy
        raise SystemExit(f"oracles imported {pkg}, expected a package under {src}")
    return r


def mutant(name: str) -> Path:
    f, old, new, occ = DEFECTS[name][:4]
    tmp = Path(tempfile.mkdtemp(prefix=f"sindy-nc6-{name}-"))
    shutil.copytree(ROOT / "src/sindy", tmp / "sindy", ignore=shutil.ignore_patterns("__pycache__"))
    p = tmp / "sindy" / f
    s = p.read_text()
    parts = s.split(old)
    if len(parts) - 1 <= occ:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit(f"{name}: pattern found {len(parts) - 1} times in {f}")
    p.write_text(old.join(parts[:occ + 1]) + new + old.join(parts[occ + 1:]))
    return tmp


def run_all(names=None) -> dict:
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "sindy-bench/oracles"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip())
    base = run_oracles(ROOT / "src")
    out = {"revision": rev, "dirty": dirty, "baseline": base, "defects": {}}
    for name in names or DEFECTS:
        tmp = mutant(name)
        try:
            r = run_oracles(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        failed = sorted(k for k, v in r.items() if not v["ok"])
        f, old, new, _, cls, why = DEFECTS[name]
        out["defects"][name] = {"patch": [f, old, new], "class": cls, "why": why,
                                "failed_oracles": failed, "detected": bool(failed), "results": r}
    out["specificity_ok"] = all(v["ok"] for v in base.values())
    out["all_detected"] = all(d["detected"] for d in out["defects"].values())
    out["sensitivity"] = [sum(d["detected"] for d in out["defects"].values()),
                          len(out["defects"])]
    return out


def markdown(out) -> list:
    base = out["baseline"]
    rev = out["revision"]
    n_det, n_all = out["sensitivity"]
    L = ["# M6 negative controls", "",
         f"Revision `{rev[:10]}`{' (dirty)' if out['dirty'] else ''}. Oracles: "
         "`sindy-bench/oracles/m6_oracles.py` (expected values derived in the oracle: "
         "closed-form oscillator solutions and the Cayley–Hamilton delay recursion, exact "
         "matrix powers, expm of augmented affine systems, own delay windows, own lstsq and "
         "ridge closed form, the documented split arithmetic and reach table, the documented "
         "selection rules recomputed from the report table, the rollout criterion recomputed "
         "with an own RK4; leakage checked by perturbing ranges computed in the oracle). Each "
         "defect is a one-line patch to a temporary copy of `src/sindy`; generator "
         "`sindy-bench/tools/negative_controls_m6.py`.", "",
         f"Specificity: {sum(v['ok'] for v in base.values())}/{len(base)} oracles pass on the "
         f"unmodified package — {'OK' if out['specificity_ok'] else 'FAILED'}.",
         f"Sensitivity: {n_det}/{n_all} defects detected"
         f" ({sum(d['class'] == 'leakage' and d['detected'] for d in out['defects'].values())}/"
         f"{sum(d['class'] == 'leakage' for d in out['defects'].values())} leakage defects).",
         "", "| oracle | baseline value | tol | checks |", "|---|---|---|---|"]
    L += [f"| `{k}` | {'error' if v['value'] is None else format(v['value'], '.3g')} | "
          f"{v['tol']:.0e} | {v['what']} |" for k, v in base.items()]
    L += ["", "| defect | class | file | what | detected | oracles failing |",
          "|---|---|---|---|---|---|"]
    for name, d in out["defects"].items():
        L.append(f"| `{name}` | {d['class']} | {d['patch'][0]} | {d['why']} | "
                 f"{'yes' if d['detected'] else '**NO**'} | "
                 f"{', '.join(d['failed_oracles']) or '—'} |")
    L += ["", "Notes.", "",
          "* A defect counts as detected when an oracle exceeds its tolerance or raises.",
          "* Leakage oracles perturb validation, purge-gap and sealed-test samples at index "
          "ranges computed from docs/guide/selection.md §1 (not read from the report), and "
          "require the pool, every training coefficient (`report.coefficients`) and, for gap / "
          "test, the whole report and final model to be bit-identical.",
          "* `leak-purge-zero`: the package splits the raw observations before any "
          "differentiation, so a zero purge does not by itself let a filter read across the "
          "boundary; the defect removes the gap (training rows abut validation rows). The "
          "filter-crossing case is `leak-segment-overrun` (slices extended into the next block "
          "before differentiation).",
          "* `sel_rollout_score` reproduces the package's origin placement exactly "
          "(rounded `linspace(0, n-1-hmax, min(20, n-hmax))` per unit, i.e. 'up to 20 evenly "
          "spaced origins' in the guide) and agrees to ~1e-12; tolerance 1e-9. Its pool contains "
          "a deliberately stiff fixture candidate (derivative targets ×1000) so that the "
          "failure charge is exercised.",
          "* `sel_one_se_rule`: on the first fixture tried (3 blocks, 2 % noise) SE and SD "
          "selected the same candidate and `one-se-without-sqrt-n` went undetected. The oracle "
          "was strengthened, not the defect weakened: it now also checks the recorded SE, bound "
          "and number of eligible candidates against its own computation, on a fixture (4 "
          "blocks, 5 % noise) where SE and SD select different candidates."]
    return L


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/reports"))
    ap.add_argument("--only", nargs="*", default=None, help="run only these defects")
    a = ap.parse_args()
    out = run_all(a.only)
    rep = Path(a.out)
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "m6_negative_controls.json").write_text(json.dumps(out, indent=1))
    L = markdown(out)
    (rep / "m6_negative_controls.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if out["specificity_ok"] and out["all_detected"] else 1)


if __name__ == "__main__":
    main()
