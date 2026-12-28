"""M5a adapter: batched certified NumPy STLSQ vs the scalar M4 loop (protocol m5a-batched-v1,
preregistration research/m5/M5A_PROTOCOL.md).

One case = one cell of the protocol's `cells` table:
  timing     complete SINDy.fit(list, mode="independent") for one (class, B): an untimed
             equivalence pass (per-iteration traces, results, statuses, predictions), then 2
             warm-ups + 7 paired repeats in alternating order, optimizer-only timing (informative)
             and peak memory of each path in a fresh child process;
  adv_blocks the D-0011 adversarial block suite (research/m4/d0011_verify.py specs), grouped by
             (N, P, columns, α), batched block solver vs _solve_block per block;
  adv_fits   complete STLSQ fits on the same suite and the e2e_cases() fits, batched over cases
             of equal shape and optimizer;
  tb         threshold-boundary fits (a ridge coefficient within ±3 ulps of the threshold);
  variants   optimizer variants and shared_support for every class at B = 32;
  perm       permutation equivariance for every class at B = 128.
The loop path is `optimizers._BATCHED = False` (the M4 code: one STLSQ.fit per trajectory); the
batched path is `_BATCHED = True`. Both run in this process on identical in-memory data.
The case generators and comparators are reused by tests/sindy/test_m5a_batched.py.
"""
from __future__ import annotations

import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "src", ROOT / "prototypes" / "backend_pilot"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sindy  # noqa: E402
from sindy import optimizers as O  # noqa: E402

EPS = float(np.finfo(np.float64).eps)
CLASSES = ("wc", "ns", "rd", "mx")


# =========================================================================== data
def lorenz(B, T, dt, seed):
    from data import make                                     # prototypes/backend_pilot (S3 data)
    return np.array(make("lorenz", B, T, 3, dt, seed)[1])


def batch(cls, B, T=1000, dt=0.002, seed=0, log_delta=(-7, -2)):
    """(B, T, 3) trajectories of a case class (protocol §4) and the member kinds."""
    X = lorenz(B, T, dt, seed)
    rng = np.random.default_rng([seed, B, 77])
    kinds = [cls] * B if cls != "mx" else [("wc", "ns", "rd")[m % 3] for m in range(B)]
    ns = [m for m, k in enumerate(kinds) if k == "ns"]
    for d, m in zip(10.0 ** np.linspace(*log_delta, len(ns)), ns):
        X[m, :, 1] = X[m, :, 0] + d * rng.standard_normal(T)
    for r, m in enumerate([m for m, k in enumerate(kinds) if k == "rd"]):
        if r % 2 == 0:
            X[m, :, 1] = X[m, :, 0]
        else:
            X[m, :, 2] = 2.0 * X[m, :, 0]
    if cls == "mx":
        perm = rng.permutation(B)
        X, kinds = X[perm], [kinds[i] for i in perm]
    return X, kinds


def model(opt, degree=2, fd_order=2):
    return sindy.SINDy(sindy.Polynomial(degree), opt, sindy.FiniteDifference(order=fd_order))


def design(X, dt, degree=2, fd_order=2):
    """(Θ list, target list) exactly as SINDy.fit forms them (FD: (derivative, states))."""
    lib, fd = sindy.Polynomial(degree), sindy.FiniteDifference(order=fd_order)
    pairs = [fd.apply(x, dt) for x in X]
    return [lib.transform(u) for _, u in pairs], [d for d, _ in pairs]


def tb_case(B=64, tau=0.1, offsets=(-3, -2, -1, 0, 1, 2, 3), min_abs=1e-3, alpha=0.05, T=1000,
            dt=0.002, seed=5, select="smallest"):
    """Threshold-boundary designs: member m has one first-iteration ridge coefficient moved to
    |ξ| = τ + o_m ulps by scaling its target column (search over the scale; the closest value
    found is used and its offset recorded). select: "smallest" = the smallest |ξ| >= min_abs
    (m5a-batched-v1), "largest" = the largest |ξ| of the target with the largest |ξ|
    (m5a-tb-v1: a well-determined coefficient, so ulp offsets are reachable)."""
    ths, ys = design(lorenz(B, T, dt, seed), dt)
    full = np.ones((ths[0].shape[1], ys[0].shape[1]), dtype=bool)

    def raw(th, y):
        return O._solve_grouped(th, y, full, alpha, O._gram(th, y))[0]
    achieved = []
    for m, (th, y) in enumerate(zip(ths, ys)):
        o = offsets[m % len(offsets)]
        target = tau
        for _ in range(abs(o)):
            target = np.nextafter(target, np.inf if o > 0 else -np.inf)
        r = np.abs(raw(th, y))
        j, i = np.unravel_index(np.argmin(np.where(r >= min_abs, r, np.inf)) if select == "smallest"
                                else np.argmax(r), r.shape)
        def at(s):
            y2 = y.copy()
            y2[:, i] *= s
            return abs(raw(th, y2)[j, i]), y2
        s, best = tau / r[j, i], None
        for step in range(1200):                 # multiplicative steps, then single-ulp steps
            v, y2 = at(s)
            if best is None or abs(v - target) < abs(best[0] - target):
                best = (v, y2)
            if v == target:
                break
            s = s * (target / v) if step < 30 else np.nextafter(s, np.inf if v < target else -np.inf)
        v, ys[m] = best
        achieved.append({"member": m, "term": int(j), "target": int(i), "offset_requested": o,
                         "ulps_from_tau": int(round((v - tau) / np.spacing(tau)))})
    return ths, ys, achieved


# =========================================================================== running both paths
def _run(flag, fn):
    """fn() with optimizers._BATCHED = flag; returns (out, trace, warnings, stacked calls)."""
    calls = []
    orig = O._solve_stacked

    def spy(*a, **k):
        calls.append(len(a[4]))
        return orig(*a, **k)
    old = O._BATCHED, O._TRACE, O._solve_stacked
    O._BATCHED, O._TRACE, O._solve_stacked = flag, [], spy
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = fn()
        return out, O._TRACE, [str(x.message) for x in w], calls
    finally:
        O._BATCHED, O._TRACE, O._solve_stacked = old


def _members(trace, renumber):
    """Records in per-member order. renumber: the loop ran one fit per member (member field 0),
    each starting with its 'init' solve (initial_guess=None, the only case used here)."""
    if renumber:
        out, m = [], -1
        for r in trace:
            m += r[0] == "init"
            out.append((r[0], m) + tuple(r[2:]))
        return out
    return sorted(trace, key=lambda r: r[1])


def _eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind != "f" or b.dtype.kind != "f":
        return a.shape == b.shape and bool(np.all(a == b))
    return np.array_equal(a, b, equal_nan=True)              # bitwise up to NaN == NaN


FIELDS = ("phase", "member", "support", "coef", "rank", "n_columns", "cond", "solve_method")


def diff_traces(ta, tb, limit=5):
    """Mismatches between two per-member traces (records as in optimizers._solve via _TRACE)."""
    if len(ta) != len(tb):
        return [{"what": "trace_length", "loop": len(ta), "batched": len(tb)}]
    out = []
    for ra, rb in zip(ta, tb):
        bad = [f for f, a, b in zip(FIELDS, ra, rb) if not _eq(a, b)]
        if bad:
            rec = {"what": "trace", "phase": str(ra[0]), "member": int(ra[1]), "fields": bad}
            if "coef" in bad and np.shape(ra[3]) == np.shape(rb[3]):
                rec["max_abs_coef_diff"] = float(np.max(np.abs(ra[3] - rb[3])))
            out.append(rec)
            if len(out) >= limit:
                break
    return out


def status_json(st):
    return json.dumps(st.as_dict(), sort_keys=True, default=float)


def diff_results(ra, rb, limit=5):
    """Mismatches between two lists of optimizer Results."""
    out = []
    for k, (a, b) in enumerate(zip(ra, rb)):
        bad = [n for n, x, y in (("coef", a.coef, b.coef), ("support", a.support, b.support))
               if not np.array_equal(x, y)]
        if status_json(a.status) != status_json(b.status):
            bad.append("status")
        if bad:
            out.append({"what": "result", "member": k, "fields": bad})
            if len(out) >= limit:
                break
    if len(ra) != len(rb):
        out.append({"what": "n_results", "loop": len(ra), "batched": len(rb)})
    return out


def compare_fit(opt, X, dt, mode="independent", sample_weight=None):
    """Complete SINDy.fit, loop vs batched: traces, coefficients, supports, statuses (incl. the
    group diagnostics), warnings and derivative predictions. Returns (summary, mismatches)."""
    def go():
        return model(opt).fit(list(X), dt=dt, mode=mode, sample_weight=sample_weight)
    (ma, ta, wa, ca), (mb, tb, wb, cb) = _run(False, go), _run(True, go)
    mis = diff_traces(_members(ta, mode == "independent"), _members(tb, False))
    for n, a, b in (("coefficients", ma.coefficients, mb.coefficients),
                    ("support", ma.support, mb.support)):
        if not np.array_equal(a, b):
            mis.append({"what": n})
    if json.dumps(ma.status.as_dict(), sort_keys=True, default=float) != \
            json.dumps(mb.status.as_dict(), sort_keys=True, default=float):
        mis.append({"what": "fit_status"})
    if wa != wb:
        mis.append({"what": "warnings", "loop": len(wa), "batched": len(wb)})
    pa, pb = ma.predict_derivative(list(X)), mb.predict_derivative(list(X))
    if not all(np.array_equal(a, b) for a, b in zip(pa, pb)):
        mis.append({"what": "predictions"})
    methods = sorted({m for r in tb for m in r[7] if m})
    summ = {"members": len(X), "trace_records": len(tb), "stacked_calls_batched": len(cb),
            "stacked_calls_loop": len(ca), "methods": methods,
            "n_svd_records": sum("svd" in r[7] for r in tb),
            "n_chol_records": sum("gram-cholesky" in r[7] for r in tb),
            "states": sorted({s.state for s in mb.status.solvers}),
            "rank_deficient_members": sum(s.rank_deficient for s in mb.status.solvers)}
    return summ, mis


def compare_opt(opt, ths, ys, ws=None):
    """Optimizer level: [opt.fit(Θ_b, Y_b)] vs opt._fit_batch(Θs, Ys) with traces."""
    def loop():
        return [opt.fit(t, y) if ws is None else opt.fit(t, y, sample_weight=w)
                for t, y, w in zip(ths, ys, ws or [None] * len(ths))]
    (ra, ta, wa, _), (rb, tb, wb, cb) = _run(False, loop), _run(True, lambda: opt._fit_batch(ths, ys, ws))
    assert opt.initial_guess is None
    mis = diff_traces(_members(ta, True), _members(tb, False))
    mis += diff_results(ra, rb)
    summ = {"members": len(ths), "trace_records": len(tb), "stacked_calls": len(cb),
            "n_svd_records": sum("svd" in r[7] for r in tb),
            "n_chol_records": sum("gram-cholesky" in r[7] for r in tb)}
    return summ, mis


# =========================================================================== D-0011 suite
def d0011():
    spec = importlib.util.spec_from_file_location("d0011_verify", ROOT / "research/m4/d0011_verify.py")
    mod = importlib.util.module_from_spec(spec)
    argv, sys.argv = sys.argv, [sys.argv[0]]                  # QUICK = False
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
    return mod


def block_groups(specs, mod):
    """Adversarial blocks grouped by (N, P, columns, α): [(alpha, cols, [(θ, y2)], [spec])]."""
    groups = {}
    for sp in specs:
        th, y, alpha, cols = mod.make_case(sp)
        cols = np.ones(th.shape[1], bool) if cols is None else np.asarray(cols, bool)
        key = (th.shape, cols.tobytes(), float(alpha))
        groups.setdefault(key, (float(alpha), cols, [], []))
        groups[key][2].append((np.asarray(th, float), np.asarray(y, float).reshape(-1, 1)))
        groups[key][3].append(sp)
    return list(groups.values())


def compare_blocks(groups, solver=None):
    """Batched block solver vs _solve_block on every block. Returns (stats, mismatches)."""
    solver = solver or O._solve_stacked
    st = {"blocks": 0, "groups": len(groups), "chol": 0, "svd": 0, "bitwise": 0}
    mis = []
    for alpha, cols, items, sps in groups:
        xs, ys = [t for t, _ in items], [y for _, y in items]
        grams = [O._gram(t, y) for t, y in items]
        out = solver(xs, ys, grams, np.stack([g for g, _ in grams]), list(range(len(xs))),
                     [cols[:, None]] * len(xs), alpha)
        for k, (o, sp) in enumerate(zip(out, sps)):
            x, r, c, m = O._solve_block(xs[k], ys[k], grams[k], cols, [0], alpha)
            st["blocks"] += 1
            st["chol" if m == "gram-cholesky" else "svd"] += 1
            bad = [n for n, a, b in (("x", x[:, 0], o[0][cols, 0]), ("rank", r, o[1][0]),
                                     ("cond", c, o[3][0]), ("path", m, o[4][0]))
                   if not _eq(a, b)]
            if bad:
                mis.append({"spec": list(sp), "fields": bad, "path_loop": m, "path_batched": o[4][0]})
            else:
                st["bitwise"] += 1
    return st, mis


def families(specs):
    fam = {}
    for sp in specs:
        fam.setdefault(sp[0], []).append(sp)
    return fam


def adv_fit_groups(mod, specs, with_e2e):
    """Complete-fit groups: (label, opt, [Θ], [Y]) with equal shapes inside a group."""
    out = {}
    for sp in specs:
        th, y, alpha, cols = mod.make_case(sp)
        th = np.asarray(th, float) if cols is None else np.asarray(th, float)[:, np.asarray(cols, bool)]
        for name, opt in (("thr0.5", O.STLSQ(threshold=0.5, alpha=float(alpha))),
                          ("thr0.05_nounbias", O.STLSQ(threshold=0.05, alpha=float(alpha), unbias=False))):
            key = (f"{sp[0]}:{name}", th.shape, float(alpha))
            out.setdefault(key, [opt, [], []])
            out[key][1].append(th)
            out[key][2].append(np.asarray(y, float).reshape(-1, 1))
    for name, seed, th, y, opt in (mod.e2e_cases() if with_e2e else []):
        key = (f"{name}:{json.dumps(opt.params(), sort_keys=True)}", th.shape, 0.0)
        out.setdefault(key, [opt, [], []])
        out[key][1].append(np.asarray(th, float))
        out[key][2].append(np.asarray(y, float).reshape(th.shape[0], -1))
    return [(k[0], *v) for k, v in out.items()]


# =========================================================================== timing / memory
def paired(fa, fb, warm, reps):
    """Alternating paired timing: repeat i runs (a, b) for even i, (b, a) for odd i."""
    for _ in range(warm):
        fa()
        fb()
    ta, tb = [], []
    for i in range(reps):
        for f, acc in ((fa, ta), (fb, tb)) if i % 2 == 0 else ((fb, tb), (fa, ta)):
            t0 = time.perf_counter()
            f()
            acc.append(time.perf_counter() - t0)
    ta, tb = np.array(ta), np.array(tb)
    ratio = ta / tb

    def q(v):
        p = np.percentile(v, [25, 50, 75])
        return {"median": float(p[1]), "iqr": float(p[2] - p[0]), "min": float(v.min()),
                "max": float(v.max())}
    return {"loop_s": q(ta), "batched_s": q(tb), "pair_ratio": q(ratio),
            "ratio_of_medians": float(np.median(ta) / np.median(tb)),
            "loop_all_s": ta.tolist(), "batched_all_s": tb.tolist()}


_CHILD = r"""
import json, resource, sys, tracemalloc
sys.path.insert(0, {adapter_dir!r})
import m5a_batched as A
from sindy import optimizers as O
p = json.loads(sys.argv[1])
X, _ = A.batch(p["cls"], p["B"], p["T"], p["dt"], p["seed"], tuple(p["ns_log10_delta"]))
opt = O.STLSQ(**p["optimizer"])
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
O._BATCHED = p["flag"]
tracemalloc.start()
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    A.model(opt).fit(list(X), dt=p["dt"], mode="independent")
cur, peak = tracemalloc.get_traced_memory()
print(json.dumps({{"rss_before_kb": rss0,
                  "rss_peak_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "tracemalloc_peak_b": peak}}))
"""


def child_memory(p, flag):
    code = _CHILD.format(adapter_dir=str(Path(__file__).resolve().parent))
    out = subprocess.run([sys.executable, "-c", code, json.dumps({**p, "flag": flag})],
                         capture_output=True, text=True, check=True)
    r = json.loads(out.stdout.strip().splitlines()[-1])
    r["rss_increase_kb"] = r["rss_peak_kb"] - r["rss_before_kb"]
    return r


# =========================================================================== cells
def cell_timing(p, cell, seed):
    B, cls, dt = cell["B"], cell["cls"], p["dt"]
    X, kinds = batch(cls, B, p["T"], dt, seed, tuple(p["ns_log10_delta"]))
    opt = O.STLSQ(**p["optimizer"])
    summ, mis = compare_fit(opt, X, dt)

    def fit(flag):
        def f():
            O._BATCHED = flag
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model(opt).fit(list(X), dt=dt, mode="independent")
        return f
    try:
        e2e = paired(fit(False), fit(True), p["warmups"], p["repeats"])
        ths, ys = design(X, dt)

        def opt_loop():
            O._BATCHED = False
            return [opt.fit(t, y) for t, y in zip(ths, ys)]

        def opt_batch():
            O._BATCHED = True
            return opt._fit_batch(ths, ys)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt_only = paired(opt_loop, opt_batch, p["warmups"], p["repeats"])
    finally:
        O._BATCHED = False
    mp = {"cls": cls, "B": B, "T": p["T"], "dt": dt, "seed": seed,
          "ns_log10_delta": p["ns_log10_delta"], "optimizer": p["optimizer"]}
    mem = {"loop": child_memory(mp, False), "batched": child_memory(mp, True)}
    metrics = {"mismatches": len(mis), "speedup_median_pair": e2e["pair_ratio"]["median"],
               "speedup_min_pair": e2e["pair_ratio"]["min"],
               "speedup_ratio_of_medians": e2e["ratio_of_medians"],
               "opt_speedup_median_pair": opt_only["pair_ratio"]["median"],
               "rss_increase_ratio": mem["batched"]["rss_increase_kb"] / max(mem["loop"]["rss_increase_kb"], 1)}
    return {"metrics": metrics, "extra": {"equivalence": summ, "mismatch_detail": mis,
                                          "kinds": {k: kinds.count(k) for k in set(kinds)},
                                          "e2e": e2e, "optimizer_only": opt_only, "memory": mem}}


def cell_adv_blocks(p, cell, seed):
    mod = d0011()
    per, mis = {}, []
    for fam, sps in families(mod.specs()).items():             # one family in memory at a time
        per[fam], m = compare_blocks(block_groups(sps, mod))
        mis += m
    tot = {k: sum(v[k] for v in per.values()) for k in ("blocks", "chol", "svd", "bitwise")}
    return {"metrics": {"mismatches": len(mis), "blocks": tot["blocks"]},
            "extra": {"total": tot, "per_family": per, "mismatch_detail": mis[:50]}}


def cell_adv_fits(p, cell, seed):
    mod = d0011()
    per, mis_all, n = {}, [], 0
    fams = list(families(mod.specs()).items()) + [("E", [])]
    for label, opt, ths, ys in (g for fam, sps in fams
                                for g in adv_fit_groups(mod, sps, fam == "E")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summ, mis = compare_opt(opt, ths, ys)
        fam = label.split(":")[0]
        d = per.setdefault(fam, {"fits": 0, "groups": 0, "mismatches": 0, "svd_records": 0,
                                 "chol_records": 0, "stacked_groups": 0})
        d["fits"] += len(ths)
        d["groups"] += 1
        d["mismatches"] += len(mis)
        d["svd_records"] += summ["n_svd_records"]
        d["chol_records"] += summ["n_chol_records"]
        d["stacked_groups"] += summ["stacked_calls"] > 0
        n += len(ths)
        mis_all += [{"group": label, **m} for m in mis]
    return {"metrics": {"mismatches": len(mis_all), "fits": n},
            "extra": {"per_family": per, "mismatch_detail": mis_all[:50]}}


def cell_tb(p, cell, seed):
    t = p["tb"]
    ths, ys, ach = tb_case(t["members"], t["tau"], tuple(t["ulp_offsets"]), t["min_abs"],
                           p["optimizer"]["alpha"], p["T"], p["dt"], select=t.get("select", "smallest"))
    res, mis = {}, []
    for unbias in (True, False):
        opt = O.STLSQ(threshold=t["tau"], alpha=p["optimizer"]["alpha"], unbias=unbias)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summ, m = compare_opt(opt, ths, ys)
        res[f"unbias={unbias}"] = summ
        mis += m
    hist = {}
    for a in ach:
        hist[str(a["ulps_from_tau"])] = hist.get(str(a["ulps_from_tau"]), 0) + 1
    return {"metrics": {"mismatches": len(mis), "members": len(ths),
                        "exactly_at_tau": hist.get("0", 0),
                        "within_3_ulps": sum(abs(a["ulps_from_tau"]) <= 3 for a in ach)},
            "extra": {"summary": res, "achieved_ulps_hist": hist, "achieved": ach,
                      "mismatch_detail": mis}}


def variants(p):
    base = dict(p["optimizer"])
    return {"default": (base, "independent", False),
            "normalize": ({**base, "normalize_columns": True}, "independent", False),
            "normalize_physical": ({**base, "normalize_columns": True,
                                    "threshold_units": "physical"}, "independent", False),
            "unbias_false": ({**base, "unbias": False}, "independent", False),
            "alpha0": ({**base, "alpha": 0.0}, "independent", False),
            "threshold0": ({**base, "threshold": 0.0}, "independent", False),
            "max_iter2": ({**base, "max_iter": 2}, "independent", False),
            "sample_weight": (base, "independent", True),
            "shared_support": (base, "shared_support", False),
            "shared_support_physical": ({**base, "normalize_columns": True,
                                         "threshold_units": "physical"}, "shared_support", False)}


def cell_variants(p, cell, seed):
    out, mis_all = {}, []
    for cls in CLASSES:
        X, _ = batch(cls, p["variants_B"], p["T"], p["dt"], seed + 1, tuple(p["ns_log10_delta"]))
        rng = np.random.default_rng([seed, 9])
        sw = [rng.uniform(0.5, 2.0, X.shape[1]) for _ in X]
        for name, (kw, mode, weighted) in variants(p).items():
            summ, mis = compare_fit(O.STLSQ(**kw), X, p["dt"], mode, sw if weighted else None)
            out[f"{cls}/{name}"] = {**summ, "mismatches": len(mis)}
            mis_all += [{"cell": f"{cls}/{name}", **m} for m in mis]
    return {"metrics": {"mismatches": len(mis_all), "combinations": len(out)},
            "extra": {"per_combination": out, "mismatch_detail": mis_all[:50]}}


def cell_perm(p, cell, seed):
    out, mis = {}, []
    opt = O.STLSQ(**p["optimizer"])
    for cls in CLASSES:
        X, _ = batch(cls, p["perm_B"], p["T"], p["dt"], seed + 2, tuple(p["ns_log10_delta"]))
        perm = np.random.default_rng([seed, 3]).permutation(len(X))
        ths, ys = design(X, p["dt"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            (rb, *_), (rp, *_) = (_run(True, lambda: opt._fit_batch(ths, ys)),
                                  _run(True, lambda: opt._fit_batch([ths[i] for i in perm],
                                                                    [ys[i] for i in perm])))
            rl = _run(False, lambda: [opt.fit(t, y) for t, y in zip(ths, ys)])[0]
        m = diff_results([rb[i] for i in perm], rp) + diff_results(rl, rb)
        out[cls] = {"members": len(X), "mismatches": len(m)}
        mis += [{"cls": cls, **x} for x in m]
    return {"metrics": {"mismatches": len(mis)}, "extra": {"per_class": out, "mismatch_detail": mis}}


CELLS = {"timing": cell_timing, "adv_blocks": cell_adv_blocks, "adv_fits": cell_adv_fits,
         "tb": cell_tb, "variants": cell_variants, "perm": cell_perm}


def run_case(inp):
    case = inp["case"]
    p = case["params"]
    cell = p["cells"][case["grid"]["cell"]]
    t0 = time.perf_counter()
    res = CELLS[cell["kind"]](p, cell, case["seed"])
    res.setdefault("timings", {})["cell_s"] = time.perf_counter() - t0
    res["extra"]["cell"] = {"name": case["grid"]["cell"], **cell}
    res["extra"]["code"] = {"_BATCHED_default": O._BATCHED,
                            "threads": {k: os.environ.get(k) for k in
                                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "MKL_NUM_THREADS")},
                            "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    return res


if __name__ == "__main__":
    from harness.worker_io import main
    main(run_case, modules=["sindy", "numpy", "scipy"])
