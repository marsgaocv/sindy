"""M5 negative controls: inject deliberate one-line defects into a temporary copy of src/sindy
and require the independent oracles (sindy-bench/oracles/m5_oracles.py) to detect each one.
The unmodified package must pass every oracle (specificity). Same method as
negative_controls_m4.py (which stays frozen); this tool also re-runs the M4 controls on the
current code and records their outcome (skip with --skip-m4).

Writes m5_negative_controls.json and .md to --out (default results/reports). Usage:
    python sindy-bench/tools/negative_controls_m5.py [--out DIR] [--skip-m4]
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
ORACLES = ROOT / "sindy-bench/oracles/m5_oracles.py"
M4_TOOL = ROOT / "sindy-bench/tools/negative_controls_m4.py"

# name: (file, old, new, occurrence (0-based; the pattern must exist at least that often), why)
DEFECTS = {
    # ---------------------------------------------------------------- spatial derivatives
    "pde-dx-scale": ("pde.py", "    return np.moveaxis(r.reshape((n,) + rest), 0, ax)",
                     "    return 1.01 * np.moveaxis(r.reshape((n,) + rest), 0, ax)", 0,
                     "non-periodic FD x1.01 (the upstream replay control the replay tests "
                     "missed)"),
    "pde-periodic-fd-scale": ("pde.py", "out += wo * np.roll(f, -o, axis=ax)",
                              "out += 1.01 * wo * np.roll(f, -o, axis=ax)", 0,
                              "periodic FD x1.01"),
    "pde-periodic-wrap-disabled": ("pde.py", "    if grid.periodic[k]:\n        if order % 2:",
                                   "    if False and grid.periodic[k]:\n        if order % 2:", 0,
                                   "periodic axes fall back to one-sided boundary stencils"),
    "pde-periodic-spacing-power": ("pde.py", "w = fornberg_weights(offs, d) / h ** d",
                                   "w = fornberg_weights(offs, d) / h", 0,
                                   "periodic stencil scaled by h instead of h^d"),
    "pde-spacing-ignored": ("pde.py",
                            'kw = {"dt": h} if h is not None else {"t": grid.coords[k]}',
                            'kw = {"dt": 1.0} if h is not None else {"t": grid.coords[k]}', 0,
                            "uniform non-periodic axis differentiated with unit spacing"),
    "pde-wrong-axis": ("pde.py",
                       "cache[key] = derivative_along(f, grid, k, a[k], self.method, self.order)",
                       "cache[key] = derivative_along(f, grid, grid.ndim - 1 - k, a[k], "
                       "self.method, self.order)", 0,
                       "library derivative taken along the mirrored axis"),
    "spectral-wavenumber-shift": ("pde.py", "wave = 2 * np.pi * np.fft.rfftfreq(n, d=h)",
                                  "wave = 2 * np.pi * (np.fft.rfftfreq(n, d=h) + 1.0 / (n * h))",
                                  0, "spectral wavenumbers off by one"),
    "spectral-nyquist-even": ("pde.py", "if d % 2 == 1 and n % 2 == 0:",
                              "if d % 2 == 0 and n % 2 == 0:", 0,
                              "Nyquist mode zeroed for even instead of odd derivatives"),
    "grid-uniform-spacing": ("pde.py",
                             "return cls(*[o[k] + h[k] * np.arange(shape[k]) for k in "
                             "range(len(shape))],",
                             "return cls(*[o[k] + np.arange(shape[k]) for k in "
                             "range(len(shape))],", 0,
                             "Grid.uniform ignores the spacing"),
    # ---------------------------------------------------------------- strong library / glue
    "pde-term-name-order": ("pde.py", 'out += [f"{f} {g}" for g in dn for f in fn]',
                            'out += [f"{f} {g}" for f in fn for g in dn]', 0,
                            "interaction names in a different order than the columns"),
    "pde-interaction-column-order": ("pde.py",
                                     "cols.append((dv[..., :, None] * fv[..., None, :])"
                                     ".reshape(lead + (-1,)))",
                                     "cols.append((dv[..., None, :] * fv[..., :, None])"
                                     ".reshape(lead + (-1,)))", 0,
                                     "interaction columns in a different order than the names"),
    "pde-fields-swapped": ("pde.py", "model._fit_rows(thetas, targets, None, n_state=d",
                           "model._fit_rows(thetas[::-1], targets[::-1], None, n_state=d", 0,
                           "field trajectories handed to the optimizer in reverse order"),
    # ---------------------------------------------------------------- weak form
    "weak-target-sign": ("weak.py", "y = np.stack([-integrate(u[..., c], 1, zero)",
                         "y = np.stack([integrate(u[..., c], 1, zero)", 0,
                         "weak target +∫u ∂_tφ instead of -∫u ∂_tφ"),
    "weak-ibp-sign": ("weak.py", "cols.append([((-1.0) ** sum(a), u[..., c], a)])",
                      "cols.append([(1.0, u[..., c], a)])", 0,
                      "integration by parts loses (-1)^|α|"),
    "weak-conservative-factor": ("weak.py",
                                 "cols.append([(-1.0 / (mono + 1), u[..., c] ** (mono + 1), a)])",
                                 "cols.append([(-1.0 / mono, u[..., c] ** (mono + 1), a)])", 0,
                                 "conservative form u^a u_x with factor 1/a instead of 1/(a+1)"),
    "weak-bump-chain-rule": ("weak.py",
                             "return trapezoid_weights(c) * bump(s, p, m) * (2.0 / (b - a)) ** m",
                             "return trapezoid_weights(c) * bump(s, p, m) * (2.0 / (b - a))", 0,
                             "test-function derivative chain rule factor not raised to m"),
    "weak-window-overrun": ("weak.py",
                            "starts = np.stack([rng.integers(0, n - wk + 1, size=self.n_windows)",
                            "starts = np.stack([rng.integers(0, n, size=self.n_windows)", 0,
                            "windows may start too late and run past the trajectory end"),
    "weak-windows-cross-trajectories": ("pde.py", "th, y, info = lib.weak_rows(f, tt, grid)",
                                        "th, y, info = lib.weak_rows(np.concatenate(fields), "
                                        "h * np.arange(sum(len(v) for v in fields)), grid)", 0,
                                        "weak windows drawn on the concatenated trajectories"),
    # ---------------------------------------------------------------- variants
    "csr3-drop-constraint-row": ("optimizers.py",
                                 "rows, rhs, r = _row_basis(cs, self.constraint_rhs)",
                                 "rows, rhs, r = _row_basis(cs[:-1], self.constraint_rhs[:-1])",
                                 0, "ConstrainedSR3 silently drops the last constraint"),
    "csr3-target-order": ("optimizers.py",
                          'return c if self.constraint_order == "feature" else '
                          'reorder_constraints(c, p, "feature")',
                          'return c if self.constraint_order == "feature" else '
                          'reorder_constraints(c, p, "target")', 0,
                          "target-order constraints permuted the wrong way"),
    "csr3-kkt-sign": ("optimizers.py",
                      'mu = self.v @ ((self.v.T @ (self.rhs - np.einsum("ipd,pd->i", self.a, z)))'
                      ' / self.lam)',
                      'mu = self.v @ ((self.v.T @ (self.rhs + np.einsum("ipd,pd->i", self.a, z)))'
                      ' / self.lam)', 0, "sign error in the KKT multiplier"),
    "weighted-prox-mean-weight": ("optimizers.py", "return self.lam * self.weights",
                                  "return self.lam * float(np.mean(self.weights))", 0,
                                  "weighted regularizer uses the mean weight"),
    "weighted-l0-threshold": ("optimizers.py",
                              "return x * (np.abs(x) > np.sqrt(2.0 * weight))",
                              "return x * (np.abs(x) > np.sqrt(weight))", 0,
                              "l0 prox threshold sqrt(w) instead of sqrt(2w)"),
    "sparse-ind-thresholds-all": ("optimizers.py", "keep[list(self.sparse_ind)] = False",
                                  "keep[:] = False", 0,
                                  "STLSQ sparse_ind thresholds every column"),
    "sparse-ind-ridge-all": ("optimizers.py",
                             "aug = np.sqrt(cfg.alpha) * np.eye(p)[list(cfg.sparse_ind)]",
                             "aug = np.sqrt(cfg.alpha) * np.eye(p)", 0,
                             "ridge also penalizes the always-kept columns"),
    "ensemble-pooled-rows": ("model.py", 'if hasattr(self.optimizer, "fit_blocks"):',
                             'if False and hasattr(self.optimizer, "fit_blocks"):', 0,
                             "shared-mode ensemble bags drawn from the pooled rows"),
    "ensemble-equal-allocation": ("ensemble.py",
                                  "exact = np.array(sizes, dtype=np.float64) * total / n",
                                  "exact = np.full(len(sizes), total / len(sizes))", 0,
                                  "bag rows split equally instead of proportionally"),
    "parameterized-drop-cross": ("libraries.py", "feature_library.on(range(n_states))))",
                                 "feature_library.on(range(n_states - 1))))", 0,
                                 "parameterized library drops the last state's cross terms"),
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
    f, old, new, occ, _ = DEFECTS[name]
    tmp = Path(tempfile.mkdtemp(prefix=f"sindy-nc5-{name}-"))
    shutil.copytree(ROOT / "src/sindy", tmp / "sindy", ignore=shutil.ignore_patterns("__pycache__"))
    p = tmp / "sindy" / f
    s = p.read_text()
    parts = s.split(old)
    if len(parts) - 1 <= occ:
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit(f"{name}: pattern found {len(parts) - 1} times in {f}")
    p.write_text(old.join(parts[:occ + 1]) + new + old.join(parts[occ + 1:]))
    return tmp


def run_m4() -> dict:
    """The frozen M4 controls on the current code (their own output in a temporary dir)."""
    with tempfile.TemporaryDirectory(prefix="sindy-nc4-") as d:
        p = subprocess.run([str(PY), str(M4_TOOL), "--out", d], capture_output=True, text=True,
                           timeout=1800)
        out = {"returncode": p.returncode}
        f = Path(d) / "m4_negative_controls.json"
        if f.exists():
            r = json.loads(f.read_text())
            out.update({"n_oracles": len(r["baseline"]),
                        "oracles_passing": sum(v["ok"] for v in r["baseline"].values()),
                        "n_defects": len(r["defects"]),
                        "defects_detected": sum(v["detected"] for v in r["defects"].values()),
                        "specificity_ok": r["specificity_ok"], "all_detected": r["all_detected"]})
        else:
            out["error"] = (p.stdout + p.stderr)[-3000:]
        return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/reports"))
    ap.add_argument("--skip-m4", action="store_true")
    a = ap.parse_args()
    rep = Path(a.out)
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
        out["defects"][name] = {"patch": DEFECTS[name][:3], "why": DEFECTS[name][4],
                                "failed_oracles": failed, "detected": bool(failed), "results": r}
    spec_ok = all(v["ok"] for v in base.values())
    out["specificity_ok"] = spec_ok
    out["all_detected"] = all(d["detected"] for d in out["defects"].values())
    out["m4_controls"] = None if a.skip_m4 else run_m4()
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "m5_negative_controls.json").write_text(json.dumps(out, indent=1))
    L = ["# M5 negative controls", "",
         f"Revision `{rev[:10]}`{' (dirty)' if dirty else ''}. Oracles: "
         "`sindy-bench/oracles/m5_oracles.py` (closed-form answers only: exact stencil symbols, "
         "polynomial exactness, band-limited spectra, analytic advection–diffusion solutions, "
         "Gauss–Legendre window integrals, lstsq / ridge / KKT solved independently, analytic "
         "prox operators, exact bag statistics). Each defect is a one-line patch to a temporary "
         "copy of `src/sindy`; generator `sindy-bench/tools/negative_controls_m5.py`.", "",
         f"Baseline (unmodified package): {sum(v['ok'] for v in base.values())}/{len(base)} "
         f"oracles pass — specificity {'OK' if spec_ok else 'FAILED'}.", "",
         "| oracle | baseline value | tol | checks |", "|---|---|---|---|"]
    L += [f"| `{k}` | {'error' if v['value'] is None else format(v['value'], '.3g')} | "
          f"{v['tol']:.0e} | {v['what']} |" for k, v in base.items()]
    L += ["", "| defect | file | what | detected | oracles failing |", "|---|---|---|---|---|"]
    for name, d in out["defects"].items():
        L.append(f"| `{name}` | {d['patch'][0]} | {d['why']} | "
                 f"{'yes' if d['detected'] else '**NO**'} | "
                 f"{', '.join(d['failed_oracles']) or '—'} |")
    L += ["", f"Defects detected: {sum(d['detected'] for d in out['defects'].values())}/"
          f"{len(out['defects'])}. All defects detected: {out['all_detected']}."]
    L += ["", "Notes.", "",
          "* `pde-dx-scale` is the upstream-replay control that the replayed upstream tests did "
          "not detect; here it fails every oracle that uses a non-periodic finite difference.",
          "* Weak-form tolerances: the package integrates with the composite trapezoid rule on "
          "the window points, whose error on ∫u ∂^m φ falls like h^(2(p-m)) (measured with p = 4 "
          "on 21-point windows: 2.7e-3 on the u_xx column, O(h⁴) under refinement). The weak "
          "oracles therefore use p = 8 on 41-point windows (quadrature error < 1e-7) and compare "
          "with Gauss–Legendre integrals of the analytic integrand. This is an accuracy property "
          "of the documented quadrature, not a defect.",
          "* A defect counts as detected when an oracle exceeds its tolerance or raises "
          "(`weak-window-overrun` raises IndexError when the package reports window extents "
          "past the end of the trajectory)."]
    m4 = out["m4_controls"]
    if m4 is not None:
        L += ["", "## M4 controls on the current code", ""]
        if "n_oracles" in m4:
            L.append(f"`negative_controls_m4.py` (frozen, unchanged): {m4['oracles_passing']}/"
                     f"{m4['n_oracles']} M4 oracles pass on the unmodified package; "
                     f"{m4['defects_detected']}/{m4['n_defects']} M4 defects applied and "
                     f"detected (exit code {m4['returncode']}).")
        else:
            L.append(f"`negative_controls_m4.py` failed: exit code {m4['returncode']}.")
    (rep / "m5_negative_controls.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    ok_m4 = m4 is None or (m4.get("specificity_ok") and m4.get("all_detected"))
    sys.exit(0 if spec_ok and out["all_detected"] and ok_m4 else 1)


if __name__ == "__main__":
    main()
