"""M8f Phase B study: tuning improvements (preregistration research/m8f/M8F_B_PROTOCOL.md).

Evaluation only: the production package is called through its public API (`sindy.fit`,
`sindy.select.Options`). The Q3 wide threshold grid and matched budget are injected by
temporarily replacing `sindy.select._grid` / `sindy.select.DEFAULT_BUDGET` around one public
`sindy.fit` call (restored in `finally`); nothing in src/sindy is edited.

  python research/m8f/m8f_b_study.py run --part q1|q2a|q2b --seeds 6301-6330 --out DIR [--workers 16]
  python research/m8f/m8f_b_study.py analyze --runs DIR [DIR ...] --out results/m8f/phaseB
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "sindy-bench"))

import sindy  # noqa: E402
import sindy.baselines  # noqa: E402
from sindy import select as sel  # noqa: E402
from sindy_bench import metrics, systems  # noqa: E402

PROTOCOL = ROOT / "research" / "m8f" / "M8F_B_PROTOCOL.md"
CAP = 10.0
VPT_THR = 0.5
N_ORIGINS = 8                     # per test trajectory
FIRST_ORIGIN = 32
SHORT, LONG = (10, 25, 50), (100, 250, 500)
WIDE_FLOOR = 1e-6
O = sindy.select.Options

PARTS = {
    "q1": {"systems": ["oscillator", "van_der_pol", "duffing", "lorenz", "hopf",
                       "cubic_oscillator"], "noise": [0.0, 0.01, 0.05, 0.10]},
    "q2a": {"systems": ["lorenz", "rossler", "oscillator", "van_der_pol", "duffing"],
            "noise": [0.0, 0.01, 0.05]},
    "q2b": {"systems": ["lorenz", "rossler", "van_der_pol", "lotka_volterra", "oscillator"],
            "noise": [0.0, 0.01, 0.05]},
}
CHAOTIC = {"lorenz", "rossler"}
N_STEPS = {"q2b": {"van_der_pol": 4000, "lotka_volterra": 4000, "oscillator": 3000}}


def horizon(system):
    return (2500, (1, 50, 500, 2500)) if system in CHAOTIC else (500, (1, 10, 100, 500))


# ----------------------------------------------------------------------------- evaluation
def origins(T, H):
    return np.unique(np.round(np.linspace(FIRST_ORIGIN, T - H - 1, N_ORIGINS)).astype(int))


def forecast_metrics(pred, ok, truth, scale, hz, dt):
    """pred, truth: (M, H, D) future samples; ok: (M,) solver/rollout status."""
    pred = np.array(pred, dtype=np.float64)
    with np.errstate(all="ignore"):
        e = np.sqrt(np.mean(((pred - truth) / scale) ** 2, axis=-1))       # (M, H)
    bad = np.logical_or.accumulate(~np.isfinite(e), axis=1)
    failed = bad.any(axis=1) | ~np.asarray(ok, bool)
    # a failed status with finite saved states is charged whole (cannot tell where it failed)
    bad = bad | (failed & ~bad.any(axis=1))[:, None]
    ec = np.where(bad, CAP, np.minimum(e, CAP))
    nr = {f"h{h}": float(ec[:, h - 1].mean()) for h in hz}
    over = ec > VPT_THR
    vpt = [float((np.argmax(r) + 1) * dt) if r.any() else float(ec.shape[1] * dt) for r in over]
    good = ~failed
    comp = float(np.mean([np.minimum(e[good], CAP)[:, h - 1].mean() for h in hz])) \
        if good.any() else float("nan")
    return {"score": float(np.mean(list(nr.values()))), **nr,
            "divergence": float(failed.mean()), "cap_rate": float((ec >= CAP).any(axis=1).mean()),
            "vpt": float(np.mean(vpt)), "score_completed": comp, "n_forecasts": int(len(ec))}


def failed_forecast(hz, n):
    return {"score": CAP, **{f"h{h}": CAP for h in hz}, "divergence": 1.0, "cap_rate": 1.0,
            "vpt": 0.0, "score_completed": float("nan"), "n_forecasts": n}


def state_forecast(model, d, hz, H, dt):
    x0s, truth = [], []
    for b in range(d["obs_test"].shape[0]):
        for o in origins(d["obs_test"].shape[1], H):
            x0s.append(d["obs_test"][b, o])
            truth.append(d["clean_test"][b, o + 1:o + H + 1])
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        sim = model.simulate(np.stack(x0s), steps=H, method="LSODA", rtol=1e-8, atol=1e-8)
    ok = [bool(s.ok) for s in sim.status]
    return forecast_metrics(np.asarray(sim.x)[:, 1:], ok, np.stack(truth), d["eval_scale"], hz,
                            dt)


def delay_forecast(fc, L, d, hz, H, dt):
    ys, cs = d["obs_test"][..., :1], d["clean_test"][..., :1]
    wins, truth = [], []
    for b in range(ys.shape[0]):
        for o in origins(ys.shape[1], H):
            wins.append(ys[b, o - L + 1:o + 1])
            truth.append(cs[b, o + 1:o + H + 1])
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        out = fc.forecast(np.stack(wins), steps=H)
        pred, ok = np.asarray(out.states), [bool(s.ok) for s in out.status]
    return forecast_metrics(pred, ok, np.stack(truth), d["eval_scale"][:1], hz, dt)


def support(model, truth):
    est = {}
    C = np.asarray(model.coefficients())
    for i, tm in enumerate(model.terms):
        for j in range(C.shape[1]):
            k = (j, tuple(int(v) for v in tm))
            est[k] = est.get(k, 0.0) + float(C[i, j])
    sm = metrics.support_metrics(est, truth)
    return {k: sm[k] for k in ("support_precision", "support_recall", "support_f1",
                               "exact_recovery", "coef_rel_error", "n_active")}


FAILED_SUPPORT = {"support_precision": 0.0, "support_recall": 0.0, "support_f1": 0.0,
                  "exact_recovery": 0.0, "coef_rel_error": float("nan"), "n_active": None}


# ----------------------------------------------------------------------------- arms
def _cfg(model):
    rep = model.selection
    if rep is None:
        return {"n_terms": int(model.complexity)}
    c = rep.pool[rep.chosen]
    lib, opt = c.get("library"), c.get("optimizer")
    out = {"n_terms": int(model.complexity), "n_candidates": len(rep.pool),
           "n_fits": int(rep.n_fits), "chosen": int(rep.chosen),
           "rule": rep.rule, "criterion": rep.criterion,
           "horizons_used": rep.settings.get("horizons_used", rep.settings.get("horizons")),
           "degree": (lib or {}).get("degree") if isinstance(lib, dict) else None,
           "sparsity": c.get("sparsity"), "lags": c.get("lags"),
           "n_warnings": len(rep.warnings), "n_checks": len(rep.checks),
           "refit_support_changed": (rep.refit or {}).get("support_changed")}
    if "differentiation" in c:
        out["differentiation"] = json.dumps(sel._jsonable(c["differentiation"]), sort_keys=True)
    return out


def timed(fn):
    t0, c0 = time.perf_counter(), time.process_time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = fn()
    return m, time.perf_counter() - t0, time.process_time() - c0


@contextmanager
def patched(grid_n=None, budget=None):
    """Study-only Q3 variants: wide data-scaled threshold grid (grid_n per (L, degree)) and/or
    the candidate budget. Restored on exit."""
    og, ob = sel._grid, sel.DEFAULT_BUDGET

    def wide(theta, y, optimizer, _n):
        xi = np.linalg.lstsq(theta, y, rcond=None)[0]
        mags = np.abs(xi[np.abs(xi) > 0])
        if mags.size == 0:
            return [sel._sparsity_param(optimizer)]
        hi = float(np.max(mags))
        lo = max(float(np.percentile(mags, 5)), 1e-4 * hi)
        lo = min(lo, WIDE_FLOOR * hi)
        return list(np.geomspace(lo, hi, grid_n)) if hi > lo else [hi]
    try:
        if grid_n is not None:
            sel._grid = wide
        if budget is not None:
            sel.DEFAULT_BUDGET = int(budget)
        yield
    finally:
        sel._grid, sel.DEFAULT_BUDGET = og, ob


def gen(part, system, seed, noise):
    ov = {"noise": noise, "n_test": 2}
    if system in N_STEPS.get(part, {}):
        ov["n_steps"] = N_STEPS[part][system]
    d = systems.generate(system, seed, ov)
    allc = np.concatenate([d[f"clean_{s}"].reshape(-1, d["clean_train"].shape[-1])
                           for s in ("train", "valid", "test")])
    d["eval_scale"] = np.maximum(allc.std(axis=0), 1e-8)
    return d


def run_arm(rec, name, fit, evaluate):
    try:
        m, w, c = timed(fit)
        r = {"ok": True, "wall_s": w, "cpu_s": c, **_cfg(m)}
        try:
            r.update(evaluate(m))
        except Exception as exc:                                       # noqa: BLE001
            r.update({"eval_error": f"{type(exc).__name__}: {exc}"})
            raise
    except Exception as exc:                                           # noqa: BLE001
        r = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500], **rec.get("_fail", {})}
        m = None
    rec["arms"][name] = r
    return m


def case_q1(system, seed, noise, check_boot=False):
    d = gen("q1", system, seed, noise)
    dt = float(d["params"]["dt"])
    H, hz = horizon(system)
    truth = systems.REGISTRY[system].truth
    x = d["obs_train"][0]
    rec = {"part": "q1", "system": system, "seed": seed, "noise": noise, "arms": {},
           "_fail": {**FAILED_SUPPORT, **failed_forecast(hz, 2 * N_ORIGINS)}}

    def ev(m):
        return {**support(m, truth), **state_forecast(m, d, hz, H, dt)}
    run_arm(rec, "D", lambda: sindy.fit(x, dt, autotune=True, tuning=O(n_bootstrap=0)), ev)
    run_arm(rec, "R", lambda: sindy.fit(x, dt, autotune=True,
                                        tuning=O(n_bootstrap=0, criterion="rollout")), ev)
    run_arm(rec, "U", lambda: sindy.fit(x, dt), ev)
    if check_boot:      # smoke only: n_bootstrap does not change the picks
        for crit in ("derivative", "rollout"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m8 = sindy.fit(x, dt, autotune=True, tuning=O(criterion=crit))
            rec.setdefault("boot_check", {})[crit] = int(m8.selection.chosen)
    return rec


def case_q2a(system, seed, noise, **_):
    d = gen("q2a", system, seed, noise)
    dt = float(d["params"]["dt"])
    H, hz = horizon(system)
    x, v = d["obs_train"][0], d["obs_valid"][0]
    rec = {"part": "q2a", "system": system, "seed": seed, "noise": noise, "arms": {},
           "_fail": failed_forecast(hz, 2 * N_ORIGINS)}

    def ev(m):
        return state_forecast(m, d, hz, H, dt)
    for name, h in (("Fs", None), ("Fl", LONG)):
        run_arm(rec, name, lambda h=h: sindy.fit(
            x, dt, autotune=True, objective="forecasting", validation=v,
            tuning=O(n_bootstrap=0, horizons=h)), ev)
    return rec


def case_q2b(system, seed, noise, **_):
    d = gen("q2b", system, seed, noise)
    dt = float(d["params"]["dt"])
    H, hz = horizon(system)
    y = d["obs_train"][0][:, :1]
    rec = {"part": "q2b", "system": system, "seed": seed, "noise": noise, "arms": {},
           "_fail": failed_forecast(hz, 2 * N_ORIGINS)}

    def ev(m):
        return delay_forecast(m, int(m.lags), d, hz, H, dt)
    deg123 = sindy.Polynomial(degree=[1, 2, 3])
    auto = sindy.STLSQ(threshold="auto")
    d0 = run_arm(rec, "D0", lambda: sindy.fit(y, dt, lags="auto", autotune=True), ev)
    run_arm(rec, "Hl", lambda: sindy.fit(y, dt, lags="auto", autotune=True,
                                         tuning=O(horizons=LONG)), ev)
    run_arm(rec, "Ls", lambda: sindy.fit(y, dt, lags="auto"), ev)
    run_arm(rec, "Ll", lambda: sindy.fit(y, dt, lags="auto", tuning=O(horizons=LONG)), ev)

    def wide(n, budget=None):
        def f():
            with patched(grid_n=n, budget=budget):
                return sindy.fit(y, dt, lags="auto", library=deg123, optimizer=auto)
        return f
    run_arm(rec, "Wf", wide(10), ev)
    nb = len(d0.selection.pool) if d0 is not None else 81
    run_arm(rec, "Wm", wide(7, nb), ev)
    ytr = d["obs_train"][0][:, :1]
    for name, fc, L in (("P0", sindy.baselines.Persistence(), 1),
                        ("AR", sindy.baselines.LinearAR(order=8), 8)):
        try:
            t0 = time.perf_counter()
            fc.fit(ytr, dt=dt)
            r = {"ok": True, "wall_s": time.perf_counter() - t0,
                 **delay_forecast(fc, L, d, hz, H, dt)}
        except Exception as exc:                                       # noqa: BLE001
            r = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500],
                 **failed_forecast(hz, 2 * N_ORIGINS)}
        rec["arms"][name] = r
    return rec


CASES = {"q1": case_q1, "q2a": case_q2a, "q2b": case_q2b}


def _work(args):
    part, system, seed, noise, check = args
    t0 = time.perf_counter()
    try:
        rec = CASES[part](system, seed, noise, check_boot=check)
    except Exception as exc:                                           # noqa: BLE001
        rec = {"part": part, "system": system, "seed": seed, "noise": noise, "arms": {},
               "case_error": f"{type(exc).__name__}: {exc}"[:500]}
    rec.pop("_fail", None)
    rec["case_wall_s"] = time.perf_counter() - t0
    return rec


def _seeds(s):
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def cmd_run(a):
    seeds = _seeds(a.seeds)
    if any(s >= 10000 for s in seeds):
        raise SystemExit("seeds >= 10000 are not development seeds")
    if not a.smoke and not all(6301 <= s <= 6330 for s in seeds):
        raise SystemExit("measured runs use the preregistered seeds 6301-6330 only")
    if a.smoke and any(6301 <= s <= 6330 for s in seeds):
        raise SystemExit("smoke runs must not touch the measured seeds")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = PARTS[a.part]
    systems_ = a.systems.split(",") if a.systems else spec["systems"]
    jobs = [(a.part, s, sd, nz, a.smoke) for s in systems_ for nz in spec["noise"]
            for sd in seeds]
    man = {"protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": _sha(PROTOCOL),
           "script_sha256": _sha(__file__), "commit": _git("rev-parse", "HEAD"),
           "dirty": bool(_git("status", "--porcelain")), "argv": sys.argv, "part": a.part,
           "seeds": seeds, "systems": systems_, "noise": spec["noise"], "smoke": a.smoke,
           "workers": a.workers, "n_cases": len(jobs), "python": platform.python_version(),
           "numpy": np.__version__, "host": platform.node(),
           "start": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": "running"}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    t0, c0 = time.perf_counter(), time.process_time()
    fn = out / f"cases_{a.part}.jsonl.gz"
    n = 0
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    with gzip.open(fn, "wt") as fh, ctx.Pool(a.workers, maxtasksperchild=20) as pool:
        for rec in pool.imap_unordered(_work, jobs):
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
            n += 1
            if n % 25 == 0 or n == len(jobs):
                print(f"{a.part}: {n}/{len(jobs)} cases, {time.perf_counter() - t0:.0f} s",
                      flush=True)
    man.update({"end": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": "complete",
                "wall_s": time.perf_counter() - t0,
                "sum_case_wall_s": None, "n_written": n,
                "parent_cpu_s": time.process_time() - c0})
    recs = [json.loads(line) for line in gzip.open(fn, "rt")]
    man["sum_case_wall_s"] = float(sum(r["case_wall_s"] for r in recs))
    man["n_case_errors"] = sum("case_error" in r for r in recs)
    man["outputs"] = {fn.name: _sha(fn)}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


# ----------------------------------------------------------------------------- analysis
BOOT, FLIPS, RNG_SEED = 2000, 10000, 20261230


def load(dirs):
    recs = []
    for d in dirs:
        for fn in sorted(Path(d).glob("cases_*.jsonl.gz")):
            recs += [json.loads(line) for line in gzip.open(fn, "rt")]
    return recs


def val(rec, arm, key):
    r = rec["arms"].get(arm)
    if r is None:
        return np.nan
    v = r.get(key)
    return np.nan if v is None else float(v)


def contrast(recs, a, b, key, keep, rel=False):
    """Equal-weight-per-system paired mean difference a - b with cell-stratified bootstrap CI
    over seeds and a sign-flip test."""
    rows = [r for r in recs if keep(r)]
    diff = np.array([val(r, a, key) - val(r, b, key) for r in rows])
    ref = np.array([val(r, b, key) for r in rows])
    if np.isnan(diff).any():
        raise ValueError(f"missing values in contrast {a}-{b} {key}")
    sysn = np.array([r["system"] for r in rows])
    cell = np.array([f"{r['system']}|{r['noise']}" for r in rows])
    us = sorted(set(sysn))
    w = np.zeros(len(rows))
    for s in us:
        w[sysn == s] = 1.0 / (len(us) * np.sum(sysn == s))

    def est(dv, rv):
        m = float(np.sum(w * dv))
        return m / float(np.sum(w * rv)) if rel else m
    e = est(diff, ref)
    rng = np.random.default_rng(RNG_SEED)
    idx_by_cell = [np.flatnonzero(cell == c) for c in sorted(set(cell))]
    boots = []
    for _ in range(BOOT):
        idx = np.concatenate([rng.choice(ix, ix.size) for ix in idx_by_cell])
        boots.append(est(diff[idx], ref[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    m0 = float(np.sum(w * diff))
    signs = rng.choice([-1.0, 1.0], size=(FLIPS, diff.size))
    null = (signs * diff) @ w
    p = float((np.sum(np.abs(null) >= abs(m0) - 1e-15) + 1) / (FLIPS + 1))
    return {"estimate": e, "ci": [float(lo), float(hi)], "p": p, "n": int(len(rows)),
            "mean_ref": float(np.sum(w * ref)), "mean_arm": float(np.sum(w * ref) + m0),
            "rel": rel}


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj.tolist()


def cell_table(recs, part, arms, keys):
    out = {}
    for r in recs:
        if r["part"] != part:
            continue
        c = out.setdefault(f"{r['system']}|{r['noise']}", {a: {k: [] for k in keys} for a in arms})
        for a in arms:
            for k in keys:
                c[a][k].append(val(r, a, k))
    return {c: {a: {k: (float(np.nanmean(v)) if np.isfinite(v).any() else None)
                    for k, v in d.items()} for a, d in arms_.items()}
            for c, arms_ in sorted(out.items())}


def by_system(recs, part, a, b, key, noises=None):
    out = {}
    for s in sorted({r["system"] for r in recs if r["part"] == part}):
        rows = [r for r in recs if r["part"] == part and r["system"] == s
                and (noises is None or r["noise"] in noises)]
        va, vb = [val(r, a, key) for r in rows], [val(r, b, key) for r in rows]
        out[s] = {"arm": float(np.nanmean(va)), "ref": float(np.nanmean(vb)),
                  "diff": float(np.nanmean(va) - np.nanmean(vb))}
    return out


def cmd_analyze(a):
    warnings.simplefilter("ignore", RuntimeWarning)
    recs = load(a.runs)
    errs = [r for r in recs if "case_error" in r]
    arm_fail = {}
    for r in recs:
        for k, v in r["arms"].items():
            if not v.get("ok", True):
                arm_fail.setdefault(f"{r['part']}:{k}", []).append(
                    f"{r['system']}|{r['noise']}|{r['seed']}: {v.get('error', '')[:120]}")
    q1 = lambda r: r["part"] == "q1"                                    # noqa: E731
    q2a = lambda r: r["part"] == "q2a"                                  # noqa: E731
    q2b = lambda r: r["part"] == "q2b"                                  # noqa: E731
    prim = {
        "C1": ("R", "D", "support_f1", lambda r: q1(r) and r["noise"] > 0),
        "C2": ("Fl", "Fs", "score", lambda r: q2a(r) and r["system"] in CHAOTIC),
        "C3": ("Fl", "Fs", "score", lambda r: q2a(r) and r["system"] not in CHAOTIC),
        "C4": ("Hl", "D0", "score", lambda r: q2b(r) and r["system"] in CHAOTIC),
        "C5": ("Hl", "D0", "score", lambda r: q2b(r) and r["system"] not in CHAOTIC),
        "C6": ("Wm", "D0", "score", q2b),
        "C7": ("Wf", "D0", "score", q2b),
    }
    res = {"primary": {}, "secondary": {}}
    present = {k: v for k, v in prim.items() if any(v[3](r) for r in recs)}
    for k, (x, y, key, keep) in present.items():
        res["primary"][k] = {"contrast": f"{key} {x} - {y}",
                             **contrast(recs, x, y, key, keep)}
        res["primary"][k]["relative"] = contrast(recs, x, y, key, keep, rel=True)
    adj = holm([res["primary"][k]["p"] for k in present])
    for k, p in zip(present, adj):
        res["primary"][k]["p_holm"] = p
    sec = res["secondary"]
    allc = lambda part: (lambda r: r["part"] == part)                   # noqa: E731
    if any(q1(r) for r in recs):
        for (x, y) in (("R", "U"), ("D", "U")):
            sec[f"q1 F1 {x}-{y} noisy"] = contrast(recs, x, y, "support_f1",
                                                   lambda r: q1(r) and r["noise"] > 0)
        for key in ("support_f1", "exact_recovery", "support_precision", "support_recall",
                    "coef_rel_error", "divergence", "score"):
            sec[f"q1 {key} R-D all"] = contrast(recs, "R", "D", key, allc("q1")) \
                if key != "coef_rel_error" else None
        sec["q1 F1 R-D clean"] = contrast(recs, "R", "D", "support_f1",
                                          lambda r: q1(r) and r["noise"] == 0)
        sec["q1 exact by system clean"] = by_system(recs, "q1", "R", "D", "exact_recovery",
                                                    [0.0])
        sec["q1 F1 by system noisy"] = by_system(recs, "q1", "R", "D", "support_f1",
                                                 [0.01, 0.05, 0.1])
        sec["q1 cells"] = cell_table(recs, "q1", ["D", "R", "U"],
                                     ["support_f1", "exact_recovery", "support_precision",
                                      "support_recall", "coef_rel_error", "n_terms",
                                      "divergence", "score", "wall_s"])
    if any(q2a(r) for r in recs):
        for key in ("divergence", "cap_rate", "vpt", "n_terms"):
            sec[f"q2a {key} Fl-Fs all"] = contrast(recs, "Fl", "Fs", key, allc("q2a"))
        sec["q2a score by system"] = by_system(recs, "q2a", "Fl", "Fs", "score")
        sec["q2a cells"] = cell_table(recs, "q2a", ["Fs", "Fl"],
                                      ["score", "divergence", "cap_rate", "vpt",
                                       "score_completed", "n_terms", "wall_s"])
    if any(q2b(r) for r in recs):
        for (x, y) in (("Hl", "D0"), ("Wm", "D0"), ("Wf", "D0")):
            for key in ("divergence", "cap_rate", "vpt", "n_terms"):
                sec[f"q2b {key} {x}-{y} all"] = contrast(recs, x, y, key, allc("q2b"))
        sec["q2b score Ll-Ls all"] = contrast(recs, "Ll", "Ls", "score", allc("q2b"))
        for x in ("Hl", "Wm", "Wf", "Ll"):
            ref = "Ls" if x == "Ll" else "D0"
            sec[f"q2b score by system {x}-{ref}"] = by_system(recs, "q2b", x, ref, "score")
        sec["q2b cells"] = cell_table(recs, "q2b", ["D0", "Hl", "Ls", "Ll", "Wf", "Wm",
                                                    "P0", "AR"],
                                      ["score", "divergence", "cap_rate", "vpt",
                                       "score_completed", "n_terms", "lags", "degree",
                                       "n_candidates", "wall_s"])
    # costs
    cost = {}
    for r in recs:
        for k, v in r["arms"].items():
            if "wall_s" in v:
                cost.setdefault(f"{r['part']}:{k}", []).append(
                    (v["wall_s"], v.get("cpu_s", np.nan), v.get("n_fits", np.nan),
                     v.get("n_candidates", np.nan)))
    res["cost"] = {k: {"median_wall_s": float(np.median([c[0] for c in v])),
                       "sum_wall_s": float(np.sum([c[0] for c in v])),
                       "median_cpu_s": float(np.nanmedian([c[1] for c in v])),
                       "median_fits": float(np.nanmedian([c[2] for c in v])),
                       "median_candidates": float(np.nanmedian([c[3] for c in v])),
                       "n": len(v)} for k, v in sorted(cost.items())}
    extra = {}
    for part, (x, y) in (("q2a", ("Fl", "Fs")), ("q2b", ("Hl", "D0"))):
        rows = [r for r in recs if r["part"] == part]
        if rows:
            ex = [val(r, x, "wall_s") - val(r, y, "wall_s") for r in rows]
            extra[f"{part} {x}-{y}"] = {"median_extra_s": float(np.nanmedian(ex)),
                                        "p90_extra_s": float(np.nanpercentile(ex, 90))}
    res["cost_extra"] = extra
    # distributions
    dist = {}
    for r in recs:
        for k, v in r["arms"].items():
            for f in ("lags", "degree", "horizons_used"):
                if v.get(f) is not None:
                    key = f"{r['part']}:{k}:{f}:{r['system']}"
                    s = json.dumps(v[f])
                    dist.setdefault(key, {}).setdefault(s, 0)
                    dist[key][s] += 1
    res["distributions"] = dist
    res["failures"] = {"case_errors": [f"{r['part']} {r['system']} {r['noise']} {r['seed']}: "
                                       f"{r['case_error']}" for r in errs],
                       "arm_failures": {k: {"n": len(v), "examples": v[:5]}
                                        for k, v in arm_fail.items()}}
    res["n_cases"] = {p: sum(r["part"] == p for r in recs) for p in PARTS}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in res["primary"].items():
        print(f"{k} {v['contrast']}: {v['estimate']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]"
              f" p={v['p']:.4g} holm={v['p_holm']:.4g} rel={v['relative']['estimate']:+.3f} "
              f"[{v['relative']['ci'][0]:+.3f}, {v['relative']['ci'][1]:+.3f}] n={v['n']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--part", choices=list(PARTS), required=True)
    r.add_argument("--seeds", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=16)
    r.add_argument("--systems", default=None)
    r.add_argument("--smoke", action="store_true")
    z = sub.add_parser("analyze")
    z.add_argument("--runs", nargs="+", required=True)
    z.add_argument("--out", required=True)
    a = ap.parse_args()
    if getattr(a, "workers", 1) > 16:
        raise SystemExit("at most 16 workers (shared host)")
    {"run": cmd_run, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
