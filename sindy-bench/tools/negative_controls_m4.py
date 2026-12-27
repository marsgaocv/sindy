"""M4 negative controls (plan S5): inject deliberate defects into a temporary copy of
src/sindy and require the independent oracles (sindy-bench/oracles/m4_oracles.py) to detect
each one. The unmodified package must pass every oracle (specificity).

Writes m4_negative_controls.json and .md to --out (default results/reports). Usage:
    python sindy-bench/tools/negative_controls_m4.py [--out DIR]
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
ORACLES = ROOT / "sindy-bench/oracles/m4_oracles.py"

# name: (file, old, new, occurrence (0-based; the pattern must exist at least that often))
DEFECTS = {
    "coef-scale-1.01": ("model.py", "coef = np.array(coef, dtype=np.float64)",
                        "coef = 1.01 * np.array(coef, dtype=np.float64)", 0),
    "sign-flip": ("model.py", "coef = np.array(coef, dtype=np.float64)",
                  "coef = np.array(coef, dtype=np.float64); _i = np.argmax(np.abs(coef)); "
                  "coef.flat[_i] = -coef.flat[_i]", 0),
    "dropped-term": ("model.py", "coef = np.array(coef, dtype=np.float64)",
                     "coef = np.array(coef, dtype=np.float64); _nz = np.flatnonzero(coef); "
                     "coef.flat[_nz[np.argmin(np.abs(coef.flat[_nz]))]] = 0.0", 0),
    "wrong-dt-1.01": ("model.py", "times = _times(xs, dt, t, multi)",
                      "times = [1.01 * h for h in _times(xs, dt, t, multi)]", 0),
    "swapped-trajectories": ("model.py",
                             "self._fit_rows(thetas, targets, ws if sws is not None else None,",
                             "self._fit_rows(thetas[::-1], targets[::-1], "
                             "ws[::-1] if sws is not None else None,", 0),
    "leaked-boundaries": ("model.py",
                          "pairs = [self.differentiation.apply(xi, h) for xi, h in zip(xs, times)]",
                          "_d, _u = self.differentiation.apply(np.vstack(xs), times[0]); "
                          "_c = np.cumsum([len(v) for v in xs])[:-1]; "
                          "pairs = list(zip(np.split(_d, _c), np.split(_u, _c)))", 0),
    "control-lag-1": ("model.py", "z = xu if us is None else np.hstack([xu, us[i]])",
                      "z = xu if us is None else np.hstack([xu, np.roll(us[i], 1, axis=0)])", 0),
    "irregular-as-uniform": ("differentiation.py",
                             "w = fornberg_weights(tt[idx] - tt[rows][:, None], d)",
                             "w = fornberg_weights(np.broadcast_to(offs * np.mean(np.diff(tt)), "
                             "(rows.size, offs.size)), d)", 0),
    "discrete-target-shift": ("model.py", "src, tgt, rows = xi[:-1], xi[1:], slice(0, -1)",
                              "src, tgt, rows = xi[:-2], xi[2:], slice(0, -2)", 0),
    "batch-member-swap": ("simulate.py",
                          "return BatchForecast(t, x, _finish(x, t, 4 * (t.size - 1), msgs))",
                          "return BatchForecast(t, x[::-1], _finish(x, t, 4 * (t.size - 1), msgs))", 0),
    "weights-ignored": ("model.py", "ws.append(sws[i][keep])", "ws.append(np.ones_like(sws[i][keep]))", 0),
    # added after the independent review (M-1, M-2, M-5)
    "zoh-next-sample": ("simulate.py", "return float(np.nextafter(t1, -np.inf)) if left else t1",
                        "return t1", 0),
    "group-rule-max": ("optimizers.py",
                       "mag = np.sqrt(np.mean([(raws[k] / units[k]) ** 2 for k in active], axis=0))",
                       "mag = np.max(np.abs([raws[k] / units[k] for k in active]), axis=0)", 0),
    "group-rule-mean": ("optimizers.py",
                        "mag = np.sqrt(np.mean([(raws[k] / units[k]) ** 2 for k in active], axis=0))",
                        "mag = np.mean(np.abs([raws[k] / units[k] for k in active]), axis=0)", 0),
    "batch-nan-unmasked": ("model.py", "            if ok.all():\n                th = feats(z)",
                           "            if True:\n                th = feats(z)", 0),
}


def run_oracles(src: Path) -> dict:
    p = subprocess.run([str(PY), "-I", str(ORACLES), str(src)], capture_output=True, text=True,
                       env={"OMP_NUM_THREADS": "1",
                            "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                            "PATH": "/usr/bin:/bin"}, timeout=600)
    if p.returncode:
        return {"_crash": {"ok": False, "value": None, "tol": 0.0, "what": "oracle run crashed",
                           "error": p.stderr[-2000:]}}
    r = json.loads(p.stdout)
    pkg = r.pop("_package")["what"]
    if not pkg.startswith(str(src)):               # guard: oracles must import the copy
        raise SystemExit(f"oracles imported {pkg}, expected a package under {src}")
    return r


def mutant(name: str) -> Path:
    f, old, new, occ = DEFECTS[name]
    tmp = Path(tempfile.mkdtemp(prefix=f"sindy-nc-{name}-"))
    shutil.copytree(ROOT / "src/sindy", tmp / "sindy", ignore=shutil.ignore_patterns("__pycache__"))
    p = tmp / "sindy" / f
    s = p.read_text()
    parts = s.split(old)
    if len(parts) - 1 <= occ:
        raise SystemExit(f"{name}: pattern found {len(parts) - 1} times in {f}")
    p.write_text(old.join(parts[:occ + 1]) + new + old.join(parts[occ + 1:]))
    return tmp


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/reports"))
    rep_dir = Path(ap.parse_args().out)
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "sindy-bench/oracles"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip())
    base = run_oracles(ROOT / "src")
    out = {"revision": rev, "dirty": dirty, "baseline": base, "defects": {}}
    for name in DEFECTS:
        tmp = mutant(name)
        try:
            r = run_oracles(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        failed = sorted(k for k, v in r.items() if not v["ok"])
        out["defects"][name] = {"patch": DEFECTS[name][:3], "failed_oracles": failed,
                                "detected": bool(failed), "results": r}
    spec_ok = all(v["ok"] for v in base.values())
    out["specificity_ok"] = spec_ok
    out["all_detected"] = all(d["detected"] for d in out["defects"].values())
    rep = rep_dir
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "m4_negative_controls.json").write_text(json.dumps(out, indent=1))
    L = ["# M4 negative controls (S5)", "",
         f"Revision `{rev[:10]}`{' (dirty)' if dirty else ''}. Oracles: "
         "`sindy-bench/oracles/m4_oracles.py` (closed-form answers only). Each defect is a "
         "one-line patch to a temporary copy of `src/sindy`; generator "
         "`sindy-bench/tools/negative_controls_m4.py`.", "",
         f"Baseline (unmodified package): {sum(v['ok'] for v in base.values())}/{len(base)} "
         f"oracles pass — specificity {'OK' if spec_ok else 'FAILED'}.", "",
         "| oracle | baseline value | tol |", "|---|---|---|"]
    L += [f"| `{k}` | {'error' if v['value'] is None else format(v['value'], '.3g')} | {v['tol']:.0e} |" for k, v in base.items()]
    L += ["", "| defect | detected | oracles failing |", "|---|---|---|"]
    for name, d in out["defects"].items():
        L.append(f"| `{name}` | {'yes' if d['detected'] else '**NO**'} | "
                 f"{', '.join(d['failed_oracles']) or '—'} |")
    L += ["", f"All defects detected: {out['all_detected']}."]
    (rep / "m4_negative_controls.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if spec_ok and out["all_detected"] else 1)


if __name__ == "__main__":
    main()
