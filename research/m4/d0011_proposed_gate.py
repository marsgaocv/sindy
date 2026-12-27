"""m4-d0011 follow-up: a proposed margin for the Gram/Cholesky gate (NOT applied to src/).

Proposal (smallest change to `_solve_block`): decide the two gate comparisons on eigenvalue
intervals lam ± E instead of the point estimates, with an a-priori error radius
    E = γ_N·tr(G_S) + 8(k+2)·eps·λ̂_max,   γ_N = N·eps/(1 − N·eps),
i.e. Cholesky only if  lo = λ̂_min − E > 0,  lo ≥ RANK_CERT·(λ̂_max + E)  and
(λ̂_max + E + α) ≤ GRAM_COND_MAX·(lo + α).  Reported rank/cond are unchanged (from λ̂ of the
unregularized G_S on the Cholesky path, from the SVD of Θ_S otherwise).  The eigvalsh term is
8(k+2)·eps instead of the criterion's assumed 4k·eps because run 1 measured eigenvalue errors up
to 17.8·eps·λ̂_max at k = 3..5 (1.22× the 4k·eps radius).

This script monkeypatches `sindy.optimizers._solve_block` in its own process only and
  1. re-runs every block family of d0011_verify.py and judges it with the same criterion
     (D2 evaluated against both the criterion's E and the proposal's E);
  2. re-runs the end-to-end STLSQ set;
  3. measures on the a003 benchmark grid (+ the p13 Lorenz grid) how often Cholesky is still used
     and the STLSQ fit time, current gate vs proposed gate vs SVD-only.
Run: /home/mars/anaconda3/envs/sindy-dev/bin/python research/m4/d0011_proposed_gate.py
Writes results/reports/m4_d0011_proposed_gate.json.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d0011_verify as V  # noqa: E402  (pins BLAS threads to 1, imports sindy from src/)
import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

O, EPS = V.O, V.EPS
CURRENT = O._solve_block


def radius_new(g, n, lam):
    k = g.shape[0]
    gam = n * EPS / (1 - n * EPS)
    return gam * float(np.trace(g)) + 8 * (k + 2) * EPS * float(abs(lam[-1]))


def solve_block_margin(theta, y, gram, cols, idx, alpha):
    """Proposed `_solve_block`: the certified gate decided on lam ± E."""
    n, k = theta.shape[0], int(cols.sum())
    if gram is not None and n >= k and n * EPS < 0.5:
        g = gram[0][np.ix_(cols, cols)]
        lam = np.linalg.eigvalsh(g)
        e = radius_new(g, n, lam)
        lo, hi = lam[0] - e, lam[-1] + e
        if lo > 0 and lo >= O.RANK_CERT * hi and (hi + alpha) <= O.GRAM_COND_MAX * (lo + alpha):
            from scipy.linalg import cho_factor, cho_solve
            c = cho_factor(g + alpha * np.eye(k), lower=True, check_finite=False)
            x = cho_solve(c, gram[1][np.ix_(cols, idx)], check_finite=False)
            return x, k, float(np.sqrt(lam[-1] / lam[0])), "gram-cholesky"
    x, r, c = O.lstsq_svd(theta[:, cols], y[:, idx], alpha)
    return x, r, c, "svd"


def run_spec_new(spec):
    t0 = time.perf_counter()
    try:
        th, y, alpha, cols = V.make_case(spec)
        rec = V.eval_block(th, y, alpha, cols, solve_block=solve_block_margin)
        rec["violations"], rec["excused"] = V.judge(rec)
        c = np.ones(th.shape[1], bool) if cols is None else cols
        g = O._gram(th, y[:, None])[0][np.ix_(c, c)]
        lam = np.linalg.eigvalsh(g)
        en = radius_new(g, th.shape[0], lam)
        rec["E_new_over_lammax"] = float(en / lam[-1]) if lam[-1] > 0 else None
        rec["in_U_new"] = V.in_uncertain(lam, en, alpha)
        if rec["path"] == "gram-cholesky" and rec["in_U_new"]:
            rec["violations"].append("D2_newE")
        if "lam_exact_min" in rec and en > 0:
            rec["lam_err_over_E_new"] = max(abs(lam[0] - rec["lam_exact_min"]),
                                            abs(lam[-1] - rec["lam_exact_max"])) / en
        _, _, _, m_cur = CURRENT(th, y[:, None], O._gram(th, y[:, None]), c, [0], alpha)
        rec["path_current_gate"] = m_cur
    except Exception as e:  # noqa: BLE001
        rec = {"error": f"{type(e).__name__}: {e}"}
    rec.update({"family": spec[0], "kind": spec[1], "params": spec[2],
                "seconds": time.perf_counter() - t0})
    return rec


def med(f, reps=7):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), out


def count_paths(theta, y, opt, sb):
    meth = {"gram-cholesky": 0, "svd": 0}
    O._solve_block = sb
    orig = O._solve_block

    def spy(*a, **k):
        r = orig(*a, **k)
        meth[r[3]] += 1
        return r
    O._solve_block = spy
    try:
        res = opt.fit(theta, y)
    finally:
        O._solve_block = CURRENT
    return meth, res


def bench_grid():
    rows = []
    rng = np.random.default_rng(1)                   # a003 grid, same generator order
    grid = []
    for n in (1_000, 10_000, 100_000):
        for d, deg in ((3, 2), (3, 4), (6, 3)):
            x = rng.standard_normal((n, d))
            theta = V.sindy.Polynomial(deg).transform(x)
            xi = np.where(rng.random((theta.shape[1], d)) < 0.2, rng.standard_normal((theta.shape[1], d)), 0)
            y = theta @ xi + 1e-3 * rng.standard_normal((n, d))
            grid.append((f"a003_N{n}_D{d}_deg{deg}", theta, y))

    def lorenz(t, s):
        return [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]]
    r2 = np.random.default_rng(0)
    for n in (2000, 20000):                          # p13 grid
        t = np.arange(n) * 0.002
        X = solve_ivp(lorenz, (0, t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-10, atol=1e-10).y.T
        X = X + 0.01 * r2.standard_normal(X.shape)
        y = V.sindy.finite_difference(X, 0.002)
        for deg in (2, 3, 4):
            grid.append((f"p13_lorenz_N{n}_deg{deg}", V.sindy.Polynomial(deg).transform(X), y))
    opt = O.STLSQ(threshold=0.1, alpha=0.05)
    for name, theta, y in grid:
        m_cur, r_cur = count_paths(theta, y, opt, CURRENT)
        m_new, r_new = count_paths(theta, y, opt, solve_block_margin)
        O._solve_block = CURRENT
        t_cur, _ = med(lambda: opt.fit(theta, y))
        O._solve_block = solve_block_margin
        try:
            t_new, _ = med(lambda: opt.fit(theta, y))
        finally:
            O._solve_block = CURRENT
        g = O._gram
        O._gram = lambda t, yy: None
        try:
            t_svd, r_svd = med(lambda: opt.fit(theta, y))
        finally:
            O._gram = g
        rows.append({"grid": name, "N": theta.shape[0], "P": theta.shape[1],
                     "chol_blocks_current": m_cur["gram-cholesky"], "svd_blocks_current": m_cur["svd"],
                     "chol_blocks_proposed": m_new["gram-cholesky"], "svd_blocks_proposed": m_new["svd"],
                     "fit_ms_current": 1e3 * t_cur, "fit_ms_proposed": 1e3 * t_new, "fit_ms_svd_only": 1e3 * t_svd,
                     "proposed_over_current": t_new / t_cur,
                     "support_equal_proposed_current": bool(np.array_equal(r_cur.support, r_new.support)),
                     "support_equal_proposed_svd": bool(np.array_equal(r_new.support, r_svd.support)),
                     "max_rel_coef_diff_proposed_vs_current": float(np.max(np.abs(r_new.coef - r_cur.coef)) / np.max(np.abs(r_cur.coef)))})
        print(json.dumps(rows[-1]), file=sys.stderr)
    return rows


def main():
    t0 = time.time()
    S = V.specs()
    with Pool(48) as pool:
        recs = list(pool.imap_unordered(run_spec_new, S, chunksize=4))
    recs.sort(key=lambda r: (r["family"], r["kind"], json.dumps(r["params"], sort_keys=True)))
    print(f"blocks done {time.time() - t0:.0f}s", file=sys.stderr)
    fam = {}
    for r in recs:
        f = fam.setdefault(r["family"], {"n": 0, "errors": 0, "chol": 0, "chol_current_gate": 0,
                                         "violations": {}, "max_e_chol": 0.0, "max_lam_err_over_E_new": 0.0})
        f["n"] += 1
        if "error" in r:
            f["errors"] += 1
            continue
        f["chol"] += r["path"] == "gram-cholesky"
        f["chol_current_gate"] += r["path_current_gate"] == "gram-cholesky"
        for c in r["violations"]:
            f["violations"][c] = f["violations"].get(c, 0) + 1
        if r.get("e_chol") is not None:
            f["max_e_chol"] = max(f["max_e_chol"], r["e_chol"])
        if r.get("lam_err_over_E_new") is not None:
            f["max_lam_err_over_E_new"] = max(f["max_lam_err_over_E_new"], r["lam_err_over_E_new"])
    O._solve_block = solve_block_margin
    try:
        e2e = [V.analyse_e2e(*c) for c in V.e2e_cases()]
    finally:
        O._solve_block = CURRENT
    print(f"e2e done {time.time() - t0:.0f}s", file=sys.stderr)
    bench = bench_grid()
    summary = {"families": fam,
               "violations_total": {c: sum(f["violations"].get(c, 0) for f in fam.values())
                                    for c in sorted({c for f in fam.values() for c in f["violations"]})},
               "errors_total": sum(f["errors"] for f in fam.values()),
               "chol_total_proposed": sum(f["chol"] for f in fam.values()),
               "chol_total_current": sum(f["chol_current_gate"] for f in fam.values()),
               "max_lam_err_over_E_new": max(f["max_lam_err_over_E_new"] for f in fam.values()),
               "e2e": {"n": len(e2e), "support_unequal": sum(not e["support_equal"] for e in e2e),
                       "unexplained": sum((not e["support_equal"]) and not e.get("explained") for e in e2e),
                       "chol_blocks_in_U": sum(e["chol_blocks_in_U"] for e in e2e),
                       "exact_block_violations": sum(len(e["exact_block_violations"]) for e in e2e),
                       "chol_blocks_total": sum(e["n_chol_blocks"] for e in e2e)},
               "bench": {"chol_fraction_current": sum(b["chol_blocks_current"] for b in bench) /
                         sum(b["chol_blocks_current"] + b["svd_blocks_current"] for b in bench),
                         "chol_fraction_proposed": sum(b["chol_blocks_proposed"] for b in bench) /
                         sum(b["chol_blocks_proposed"] + b["svd_blocks_proposed"] for b in bench),
                         "max_proposed_over_current": max(b["proposed_over_current"] for b in bench),
                         "median_proposed_over_current": float(np.median([b["proposed_over_current"] for b in bench])),
                         "all_supports_equal": all(b["support_equal_proposed_current"] and b["support_equal_proposed_svd"] for b in bench)}}
    out = {"experiment": "m4-d0011-proposed-gate", "commit": V.git_commit(), "seconds": time.time() - t0,
           "blas_threads": V.os.environ.get("OPENBLAS_NUM_THREADS"),
           "proposal": "E = gamma_N*tr(G_S) + 8(k+2)*eps*lam_max; Cholesky iff lam_min-E>0, "
                       "lam_min-E >= RANK_CERT*(lam_max+E), lam_max+E+alpha <= GRAM_COND_MAX*(lam_min-E+alpha)",
           "summary": summary, "bench": bench, "blocks": recs, "e2e": e2e}
    p = V.ROOT / "results" / "reports" / "m4_d0011_proposed_gate.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
