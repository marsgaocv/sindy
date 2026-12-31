"""M8f Phase D: fixed vs automatically selected weak-form ridge alpha with a truth-free threshold
procedure (protocol research/m8f/M8F_D_PROTOCOL.md).

Study code only: nothing here changes `sindy` behaviour. Systems, generators, noise model,
feature-scale cells, libraries and the metric function are imported read-only from the frozen
Phase C study script (research/m8f/m8f_c_study.py). Weak rows come from the public
`WeakPDELibrary.weak_rows`; every fit is the public `sindy.STLSQ(...).fit(Θ, Y)`.

Truth-free selection (identical in every arm; ground truth is used only by `metrics`):
  fit block   = first n_fit - GAP time steps (200 windows),
  gap         = GAP steps, unused,
  val block   = time steps n_fit.. end (100 windows),
  tau grid    = M * 10**(-k/4), k = 0..32, M = max |least-squares coefficient| on the fit block,
  score       = ||Y_v - Θ_v Ξ||_F^2 / ||Y_v||_F^2 on the val block,
  rule        = among candidates with score <= s_min * (1 + RHO) + EPS: fewest nonzero terms,
                then lowest score, then larger tau, then larger alpha,
  refit       = STLSQ(tau*, alpha*) on the stacked fit-block and val-block rows.
Arms differ only in the alpha candidates: F {0.05}, A ALPHA_GRID, E {1e-5}, Z {0}.

Usage:
  python research/m8f/m8f_d_study.py run   --seeds 6501-6530 --workers 8 --out DIR
  python research/m8f/m8f_d_study.py smoke --seeds 9907-9909 --workers 3 --out DIR
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import gzip
import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
import traceback
import warnings
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "sindy-bench"), str(ROOT / "research" / "m8f")]

import numpy as np  # noqa: E402

import sindy  # noqa: E402
import m8f_c_study as C  # noqa: E402  (frozen Phase C: generators, grid, libraries, metrics)
from sindy_bench import systems as S  # noqa: E402

NOISES = C.NOISES
SCALES = C.SCALES
SYSTEMS = C.SYSTEMS
SYSTEM_IDX = C.SYSTEM_IDX
GAP = {"burgers": 5, "heat": 5, "ks": 5, "lambda_omega": 4}       # time steps left unused
N_TAU = 33                                                          # 8 decades, 4 per decade
TAU_STEP = 0.25                                                     # log10 step
ALPHA_GRID = (0.05, 1e-2, 1e-3, 1e-4, 1e-5, 0.0)                    # arm A candidates
ARMS = {"F_fixed0.05": (0.05,), "A_auto": ALPHA_GRID, "E_fixed1e-5": (1e-5,),
        "Z_fixed0": (0.0,)}
RHO = 0.05                                                          # relative tolerance
EPS = 1e-8                                                          # absolute tolerance
STLSQ_KW = dict(max_iter=20, unbias=True)


def tau_grid(th_f, y_f):
    xi = np.linalg.lstsq(th_f, y_f, rcond=None)[0]
    m = float(np.max(np.abs(xi)))
    if not np.isfinite(m) or m <= 0:
        raise FloatingPointError("degenerate least-squares coefficients on the fit block")
    return m * 10.0 ** (-TAU_STEP * np.arange(N_TAU)), m


def fit_rows(tau, alpha, th, y):
    res = sindy.STLSQ(threshold=float(tau), alpha=float(alpha), **STLSQ_KW).fit(th, y)
    return np.asarray(res.coef)


def candidates(th_f, y_f, th_v, y_v, taus):
    """Score every (alpha, tau) in ALPHA_GRID x taus on the validation block.
    Returns {(ai, ti): (score, n_terms, fit_seconds)}."""
    ny = float(np.sum(y_v ** 2))
    out = {}
    for ai, alpha in enumerate(ALPHA_GRID):
        for ti, tau in enumerate(taus):
            t0 = time.perf_counter()
            try:
                cf = fit_rows(tau, alpha, th_f, y_f)
                ok = np.all(np.isfinite(cf))
            except Exception:                                  # noqa: BLE001
                ok = False
            if ok:
                sc = float(np.sum((y_v - th_v @ cf) ** 2)) / ny
                nt = int(np.count_nonzero(cf))
            else:
                sc, nt = np.inf, 10 ** 9
            out[(ai, ti)] = (sc, nt, time.perf_counter() - t0)
    return out


def select(cands, alphas, taus):
    """Apply the preregistered rule to the candidates whose alpha is in `alphas`."""
    keep = {k: v for k, v in cands.items() if ALPHA_GRID[k[0]] in alphas}
    smin = min(v[0] for v in keep.values())
    if not np.isfinite(smin):
        raise FloatingPointError("no finite validation score")
    ok = [k for k, v in keep.items() if v[0] <= smin * (1 + RHO) + EPS]
    # fewest terms, then lowest score, then larger tau (smaller ti), then larger alpha
    best = min(ok, key=lambda k: (keep[k][1], keep[k][0], k[1], -ALPHA_GRID[k[0]]))
    return best, smin, len(keep), sum(v[2] for v in keep.values())


def run_job(job):
    system, seed = job
    spec = SYSTEMS[system]
    rows = []
    t0 = time.perf_counter()
    try:
        u_clean, t_clean, coords = spec["gen"](seed)
    except Exception as exc:                                   # noqa: BLE001
        return [dict(system=system, seed=seed, status="generator_failed", error=repr(exc))]
    t_gen = time.perf_counter() - t0
    sd = S.channel_scale(u_clean[None])
    lib_f, _ = C.libraries(spec["lib"], 200)
    lib_v, _ = C.libraries(spec["lib"], 100)
    nf, gap = spec["n_fit"], GAP[system]
    names = None
    for ni, noise in enumerate(NOISES):
        rng = np.random.default_rng([seed, ni, SYSTEM_IDX[system], 7])   # Phase C noise stream
        u_obs0 = S.observe(u_clean, noise, rng, sd)
        for scale, a, s in SCALES:
            u = s * u_obs0
            t = a * t_clean
            grid = sindy.Grid(*[a * c for c in coords], periodic=True)
            truth = C.scaled_truth(spec["truth"], a, s)        # evaluator only
            tau_oracle = 0.5 * min(abs(c) for eq in truth for c in eq.values())
            base = dict(system=system, seed=seed, noise=noise, scale=scale, a=a, s=s,
                        tau_oracle=tau_oracle)
            tw = time.perf_counter()
            try:
                th_f, y_f, _ = lib_f.weak_rows(u[:nf - gap], t[:nf - gap], grid)
                th_v, y_v, _ = lib_v.weak_rows(u[nf:], t[nf:], grid)
                th_r, y_r = np.vstack([th_f, th_v]), np.vstack([y_f, y_v])
                if names is None:
                    names = lib_f.names(spec["names"], grid.names)
                tg = time.perf_counter()
                taus, m_ls = tau_grid(th_f, y_f)
                t_grid = time.perf_counter() - tg
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cands = candidates(th_f, y_f, th_v, y_v, taus)
            except Exception as exc:                           # noqa: BLE001
                for arm in ARMS:
                    rows.append({**base, "arm": arm, "status": "failed", "stage": "rows",
                                 "error": repr(exc), **C.failed_metrics(truth)})
                continue
            t_rows = tg - tw
            for arm, alphas in ARMS.items():
                ta = time.perf_counter()
                row = {**base, "arm": arm, "t_rows_s": t_rows, "ls_max": m_ls}
                try:
                    (ai, ti), smin, n_cand, t_cand = select(cands, alphas, taus)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        coef = fit_rows(taus[ti], ALPHA_GRID[ai], th_r, y_r)
                    if not np.all(np.isfinite(coef)):
                        raise FloatingPointError("non-finite coefficients")
                    row.update(status="ok", alpha=ALPHA_GRID[ai], tau=float(taus[ti]), tau_k=ti,
                               val_score=cands[(ai, ti)][0], val_score_min=smin,
                               n_candidates=n_cand, support=C.support_key(coef),
                               **C.metrics(coef, names, truth))
                    row["coef"] = coef.tolist()
                    row["t_sel_s"] = t_grid + t_cand + (time.perf_counter() - ta)
                except Exception as exc:                       # noqa: BLE001
                    row.update(status="failed", stage="select", error=repr(exc),
                               **C.failed_metrics(truth))
                    row["t_sel_s"] = time.perf_counter() - ta
                rows.append(row)
    for r in rows:
        r["t_gen_s"] = t_gen
        r["t_job_s"] = time.perf_counter() - t0
        r["names"] = None
    if rows and names is not None:
        rows[0]["names"] = names
    return rows


def parse_seeds(txt):
    lo, hi = (int(v) for v in txt.split("-"))
    return list(range(lo, hi + 1))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "smoke"])
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    if args.mode == "run" and not all(6501 <= sd <= 6530 for sd in seeds):
        sys.exit("measured runs use development seeds 6501-6530 only")
    if args.mode == "smoke" and not all(9907 <= sd <= 9909 for sd in seeds):
        sys.exit("smoke runs use throwaway seeds 9907-9909 only")
    if args.workers > 8:
        sys.exit("at most 8 workers")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    systems = args.systems.split(",")
    jobs = [(sy, sd) for sy in systems for sd in seeds]
    jobs.sort(key=lambda j: j[0] != "lambda_omega")            # largest jobs first
    git = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()
    proto = ROOT / "research/m8f/M8F_D_PROTOCOL.md"
    manifest = dict(study="m8f-d", mode=args.mode, seeds=seeds, systems=systems,
                    workers=args.workers, git_commit=git("rev-parse", "HEAD"),
                    git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                    protocol_sha256=sha256(proto) if proto.exists() else None,
                    script_sha256=sha256(Path(__file__)),
                    phase_c_script_sha256=sha256(ROOT / "research/m8f/m8f_c_study.py"),
                    host=platform.node(), python=sys.version.split()[0], numpy=np.__version__,
                    start=time.strftime("%Y-%m-%dT%H:%M:%S%z"), noises=NOISES, scales=SCALES,
                    alpha_grid=ALPHA_GRID, arms={k: list(v) for k, v in ARMS.items()},
                    n_tau=N_TAU, tau_step=TAU_STEP, rho=RHO, eps=EPS, gap=GAP)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    t0 = time.time()
    n = 0
    with gzip.open(out / "cases.jsonl.gz", "wt") as fh, Pool(args.workers) as pool:
        for rows in pool.imap_unordered(run_job, jobs):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            n += 1
            print(f"[{time.time() - t0:7.1f}s] {n}/{len(jobs)} {rows[0]['system']} "
                  f"{rows[0]['seed']} ({len(rows)} rows)", flush=True)
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    manifest.update(end=time.strftime("%Y-%m-%dT%H:%M:%S%z"), wall_s=time.time() - t0,
                    cpu_user_s_children=ru.ru_utime, cpu_sys_s_children=ru.ru_stime,
                    cases_sha256=sha256(out / "cases.jsonl.gz"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
