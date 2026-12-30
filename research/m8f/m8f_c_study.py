"""M8f Phase C: weak-form PDE ridge scaling study (protocol research/m8f/M8F_C_PROTOCOL.md).

Study code only: nothing here changes `sindy` behaviour. Every candidate scaling rule is
implemented by passing explicit settings (alpha, normalize_columns, threshold_units) to the
public STLSQ optimizer. Weak-form rows come from the public `WeakPDELibrary.weak_rows`; the
optimizer is then called on those rows directly (identical to `sindy.fit` in shared mode with
one trajectory; checked per case on arm A, see `identity`). Strong-form reference arms use
`sindy.fit`.

Usage:
  python research/m8f/m8f_c_study.py run   --seeds 6401-6430 --workers 16 --out DIR
  python research/m8f/m8f_c_study.py smoke --seeds 9904-9906 --workers 3  --out DIR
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
import subprocess
import sys
import time
import traceback
import warnings
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "sindy-bench")]

import numpy as np  # noqa: E402

import sindy  # noqa: E402
from sindy import pde as _pde  # noqa: E402  (read-only use of the U2 diagnostic)
from sindy_bench import systems as S  # noqa: E402  (read-only use of registry generators)

NOISES = (0.0, 0.001, 0.01, 0.05)
# feature-scale cells: (name, a, s): x -> a x, t -> a t, u -> s u
SCALES = (("base", 1.0, 1.0), ("amp0.1", 1.0, 0.1), ("amp10", 1.0, 10.0),
          ("units0.1", 0.1, 1.0), ("units10", 10.0, 1.0))
G_GRID = (0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # arm D, x median ||θ_j||²
TIE = 1e-6
SYSTEM_IDX = {"burgers": 0, "heat": 1, "ks": 2, "lambda_omega": 3}


# ----------------------------------------------------------------------------- systems
def gen_burgers(seed):
    sysm = S.REGISTRY["burgers_pde"]
    d = sysm.generate(dict(sysm.defaults), seed)
    return d["x_train"][0], d["t"], [d["grid_0"]]


def gen_lambda_omega(seed):
    sysm = S.REGISTRY["lambda_omega"]
    d = sysm.generate(dict(sysm.defaults), seed)
    return d["x_train"][0], d["t"], [d["grid_0"], d["grid_1"]]


def gen_heat(seed, D=0.1, nx=128, dt=0.05, n_steps=101, kmax=4):
    """Exact Fourier solution of u_t = D u_xx on periodic [0, 2π)."""
    rng = np.random.default_rng([seed, 0, 0, 11])
    x = 2 * np.pi * np.arange(nx) / nx
    t = dt * np.arange(n_steps)
    u = np.zeros((n_steps, nx))
    for k in range(1, kmax + 1):
        a, b = rng.standard_normal(2) / k
        u += np.exp(-D * k * k * t)[:, None] * (a * np.cos(k * x) + b * np.sin(k * x))[None, :]
    return u[..., None], t, [x]


def gen_ks(seed, L=32 * np.pi, n=256, h=0.05, dt=0.5, n_steps=101, t_burn=40.0, kmax=4):
    """Kuramoto-Sivashinsky u_t = -u u_x - u_xx - u_xxxx on periodic [0, L), pseudo-spectral,
    2/3 dealiased, ETDRK4 (registry `etdrk4_coefficients`), random smooth IC, burn-in."""
    rng = np.random.default_rng([seed, 0, 0, 12])
    x = L * np.arange(n) / n
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    lin = k ** 2 - k ** 4
    e, e2, q, f1, f2, f3 = S.etdrk4_coefficients(lin, h)
    mask = np.abs(k) < (2 / 3) * k.max()
    g = -0.5j * k

    def nl(vh):
        return g * np.fft.rfft(np.fft.irfft(vh, n=n) ** 2) * mask

    u0 = np.zeros(n)
    for m in range(1, kmax + 1):
        a, b = rng.standard_normal(2)
        u0 += a * np.cos(2 * np.pi * m * x / L * 4) / m + b * np.sin(2 * np.pi * m * x / L * 4) / m
    vh = np.fft.rfft(u0)
    sub = int(round(dt / h))
    nb = int(round(t_burn / h))
    out = []
    for step in range(nb + sub * (n_steps - 1) + 1):
        if step >= nb and (step - nb) % sub == 0:
            out.append(np.fft.irfft(vh, n=n))
        if step == nb + sub * (n_steps - 1):
            break
        nv = nl(vh)
        a_ = e2 * vh + q * nv
        na = nl(a_)
        b_ = e2 * vh + q * na
        nb_ = nl(b_)
        c_ = e2 * a_ + q * (2 * nb_ - nv)
        nc = nl(c_)
        vh = e * vh + f1 * nv + 2 * f2 * (na + nb_) + f3 * nc
    u = np.stack(out)
    if not np.all(np.isfinite(u)):
        raise RuntimeError("KS integration blew up")
    return u[..., None], dt * np.arange(n_steps), [x]


# truth: equation -> {term name: (coefficient, q, k)}; q = degree in the fields, k = derivative
# order. Under x -> a x, t -> a t, u -> s u a coefficient becomes c * a^(k-1) * s^(1-q).
LO_U = {"u": (1.0, 1, 0), "u^3": (-1.0, 3, 0), "u v^2": (-1.0, 3, 0), "u^2 v": (1.0, 3, 0),
        "v^3": (1.0, 3, 0), "u_xx": (0.1, 1, 2), "u_yy": (0.1, 1, 2)}
LO_V = {"v": (1.0, 1, 0), "v^3": (-1.0, 3, 0), "u^2 v": (-1.0, 3, 0), "u^3": (-1.0, 3, 0),
        "u v^2": (-1.0, 3, 0), "v_xx": (0.1, 1, 2), "v_yy": (0.1, 1, 2)}
SYSTEMS = {
    "burgers": dict(gen=gen_burgers, names=["u"], truth=[{"u u_x": (-1.0, 2, 1),
                                                           "u_xx": (0.1, 1, 2)}],
                    lib=dict(poly=3, bias=False, order=2, inter=True, window=(31, 51)),
                    n_fit=61),
    "heat": dict(gen=gen_heat, names=["u"], truth=[{"u_xx": (0.1, 1, 2)}],
                 lib=dict(poly=3, bias=False, order=2, inter=True, window=(31, 25)), n_fit=61),
    "ks": dict(gen=gen_ks, names=["u"], truth=[{"u u_x": (-1.0, 2, 1), "u_xx": (-1.0, 1, 2),
                                                 "u_xxxx": (-1.0, 1, 4)}],
               lib=dict(poly=2, bias=False, order=4, inter=True, window=(21, 41)), n_fit=61),
    "lambda_omega": dict(gen=gen_lambda_omega, names=["u", "v"], truth=[LO_U, LO_V],
                         lib=dict(poly=3, bias=True, order=2, inter=False, window=(21, 17, 17)),
                         n_fit=49),
}


def libraries(spec, n_windows):
    fl = sindy.Polynomial(spec["poly"], include_bias=False)
    weak = sindy.WeakPDELibrary(fl, derivative_order=spec["order"], include_bias=spec["bias"],
                                include_interaction=spec["inter"], n_windows=n_windows,
                                window=spec["window"], seed=0)
    strong = sindy.PDELibrary(fl, derivative_order=spec["order"], include_bias=spec["bias"],
                              include_interaction=spec["inter"])
    return weak, strong


def scaled_truth(truth, a, s):
    return [{n: c * a ** (k - 1) * s ** (1 - q) for n, (c, q, k) in eq.items()} for eq in truth]


# ----------------------------------------------------------------------------- arms
def sqnorm_median(th):
    return float(np.median(np.einsum("ij,ij->j", th, th)))


def weak_arms(med):
    """(name, STLSQ kwargs without threshold) for the fixed weak arms; med = median ||θ_j||²."""
    return [
        ("A_default", dict(alpha=0.05)),
        ("B1_rel0.05", dict(alpha=0.05 * med)),
        ("B2_rel1e-3", dict(alpha=1e-3 * med)),
        ("C1_norm_phys", dict(alpha=0.05, normalize_columns=True, threshold_units="physical")),
        ("C1b_norm_phys_1e-3", dict(alpha=1e-3, normalize_columns=True,
                                    threshold_units="physical")),
        ("C2_norm_normalized", dict(alpha=0.05, normalize_columns=True,
                                    threshold_units="normalized")),
        ("E_fixed1e-5", dict(alpha=1e-5)),
        ("F_alpha0", dict(alpha=0.0)),
    ]


STRONG_ARMS = ("A_default", "C1_norm_phys", "E_fixed1e-5", "F_alpha0")


def metrics(coef, names, truth):
    """coef (P, D) in library order; truth list per equation of {name: coefficient}."""
    tp = fp = fn = 0
    errs = []
    for j, eq in enumerate(truth):
        est = {n: float(c) for n, c in zip(names, coef[:, j]) if c != 0}
        sup = set(est)
        tp += len(sup & set(eq))
        fp += len(sup - set(eq))
        fn += len(set(eq) - sup)
        errs += [abs(est.get(n, 0.0) - c) / abs(c) for n, c in eq.items()]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(exact=int(fp == 0 and fn == 0), tp=tp, fp=fp, fn=fn, precision=prec, recall=rec,
                f1=f1, coef_err_mean=float(np.mean(errs)), coef_err_max=float(np.max(errs)),
                n_terms=tp + fp)


def failed_metrics(truth):
    n = sum(len(eq) for eq in truth)
    return dict(exact=0, tp=0, fp=0, fn=n, precision=0.0, recall=0.0, f1=0.0, coef_err_mean=1.0,
                coef_err_max=1.0, n_terms=0)


def warn_flag(opt, th, y):
    r = _pde._ridge_ratios(opt, [th], [y])
    return None if r is None else int(np.any(np.isfinite(r) & (r > _pde.RIDGE_RATIO)))


def fit_rows(kw, tau, th, y):
    opt = sindy.STLSQ(threshold=tau, **kw)
    res = opt.fit(th, y)
    return opt, np.asarray(res.coef)


def support_key(coef):
    return "".join("1" if c != 0 else "0" for c in (coef != 0).ravel(order="F"))


# ----------------------------------------------------------------------------- one job
def run_job(job):
    system, seed, identity = job
    spec = SYSTEMS[system]
    rows = []
    t0 = time.perf_counter()
    try:
        u_clean, t_clean, coords = spec["gen"](seed)
    except Exception as exc:                                   # noqa: BLE001
        return [dict(system=system, seed=seed, status="generator_failed", error=repr(exc))]
    t_gen = time.perf_counter() - t0
    sd = S.channel_scale(u_clean[None])
    weak_full, strong_lib = libraries(spec["lib"], 200)
    weak_fitblk, _ = libraries(spec["lib"], 200)
    weak_valblk, _ = libraries(spec["lib"], 100)
    names = None
    nf = spec["n_fit"]
    for ni, noise in enumerate(NOISES):
        rng = np.random.default_rng([seed, ni, SYSTEM_IDX[system], 7])
        u_obs0 = S.observe(u_clean, noise, rng, sd)            # same noise for every scale cell
        for scale, a, s in SCALES:
            u = s * u_obs0
            t = a * t_clean
            grid = sindy.Grid(*[a * c for c in coords], periodic=True)
            truth = scaled_truth(spec["truth"], a, s)
            tau = 0.5 * min(abs(c) for eq in truth for c in eq.values())
            base = dict(system=system, seed=seed, noise=noise, scale=scale, a=a, s=s, tau=tau)
            # --- weak rows (full field, fit block, validation block)
            tw = time.perf_counter()
            try:
                th, y, _ = weak_full.weak_rows(u, t, grid)
                th_f, y_f, _ = weak_fitblk.weak_rows(u[:nf], t[:nf], grid)
                th_v, y_v, _ = weak_valblk.weak_rows(u[nf:], t[nf:], grid)
            except Exception as exc:                           # noqa: BLE001
                for arm, _kw in weak_arms(1.0) + [("D_valsel", None)]:
                    rows.append({**base, "form": "weak", "arm": arm, "status": "failed",
                                 "error": repr(exc), **failed_metrics(truth)})
                continue
            t_rows = time.perf_counter() - tw
            if names is None:
                names = weak_full.names(spec["names"], grid.names)
            med = sqnorm_median(th)
            for arm, kw in weak_arms(med):
                ta = time.perf_counter()
                row = {**base, "form": "weak", "arm": arm, "alpha": kw["alpha"],
                       "t_rows_s": t_rows}
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        opt, coef = fit_rows(kw, tau, th, y)
                    if not np.all(np.isfinite(coef)):
                        raise FloatingPointError("non-finite coefficients")
                    row.update(status="ok", support=support_key(coef),
                               warn=warn_flag(opt, th, y), **metrics(coef, names, truth))
                    row["coef"] = coef.tolist()
                except Exception as exc:                       # noqa: BLE001
                    row.update(status="failed", error=repr(exc), **failed_metrics(truth))
                row["t_fit_s"] = time.perf_counter() - ta
                rows.append(row)
                if identity and arm == "A_default" and scale == "base":
                    # sindy.fit on the same field must give the same coefficients
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        m = sindy.fit(u, t, grid=grid, library=weak_full,
                                      feature_names=spec["names"],
                                      optimizer=sindy.STLSQ(threshold=tau, **kw))
                    rows[-1]["identity_maxdiff"] = float(np.max(np.abs(
                        np.asarray(m.coefficients()) - coef)))
            # --- arm D: validation-selected alpha on the held-out time block (no truth use)
            ta = time.perf_counter()
            row = {**base, "form": "weak", "arm": "D_valsel", "t_rows_s": t_rows}
            try:
                med_f = sqnorm_median(th_f)
                ny = float(np.sum(y_v ** 2))
                scores = []
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for g in G_GRID:
                        _, cf = fit_rows(dict(alpha=g * med_f), tau, th_f, y_f)
                        scores.append(float(np.sum((y_v - th_v @ cf) ** 2)) / ny
                                      if np.all(np.isfinite(cf)) else np.inf)
                    best = min(scores)
                    if not np.isfinite(best):
                        raise FloatingPointError("no finite validation score")
                    gi = max(i for i, sc in enumerate(scores) if sc <= best * (1 + TIE) + 1e-300)
                    opt, coef = fit_rows(dict(alpha=G_GRID[gi] * med), tau, th, y)
                if not np.all(np.isfinite(coef)):
                    raise FloatingPointError("non-finite coefficients")
                row.update(status="ok", alpha=G_GRID[gi] * med, g_selected=G_GRID[gi],
                           val_scores=scores, support=support_key(coef),
                           warn=warn_flag(opt, th, y), **metrics(coef, names, truth))
                row["coef"] = coef.tolist()
            except Exception as exc:                           # noqa: BLE001
                row.update(status="failed", error=repr(exc), **failed_metrics(truth))
            row["t_fit_s"] = time.perf_counter() - ta
            rows.append(row)
            # --- strong-form reference arms (sindy.fit, FD2 in time and space)
            for arm, kw in weak_arms(med):
                if arm not in STRONG_ARMS:
                    continue
                ta = time.perf_counter()
                row = {**base, "form": "strong", "arm": arm, "alpha": kw["alpha"]}
                try:
                    with warnings.catch_warnings(record=True) as w:
                        warnings.simplefilter("always")
                        m = sindy.fit(u, t, grid=grid, library=strong_lib,
                                      feature_names=spec["names"],
                                      optimizer=sindy.STLSQ(threshold=tau, **kw))
                    coef = np.asarray(m.coefficients())
                    if not np.all(np.isfinite(coef)):
                        raise FloatingPointError("non-finite coefficients")
                    row.update(status="ok", support=support_key(coef),
                               warn=int(any("ridge penalty" in str(x.message) for x in w)),
                               **metrics(coef, list(m.term_names), truth))
                    row["coef"] = coef.tolist()
                except Exception as exc:                       # noqa: BLE001
                    row.update(status="failed", error=repr(exc), **failed_metrics(truth))
                row["t_fit_s"] = time.perf_counter() - ta
                rows.append(row)
    for r in rows:
        r["t_gen_s"] = t_gen
        r["t_job_s"] = time.perf_counter() - t0
        r["names"] = None
    if rows and names is not None:
        rows[0]["names"] = names
    return rows


# ----------------------------------------------------------------------------- driver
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
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    if args.mode == "run" and not all(6401 <= sd <= 6430 for sd in seeds):
        sys.exit("measured runs use development seeds 6401-6430 only")
    if args.mode == "smoke" and not all(9904 <= sd <= 9906 for sd in seeds):
        sys.exit("smoke runs use throwaway seeds 9904-9906 only")
    if args.workers > 16:
        sys.exit("at most 16 workers on the shared host")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    systems = args.systems.split(",")
    jobs = [(sy, sd, True) for sy in systems for sd in seeds]
    # largest jobs first
    jobs.sort(key=lambda j: j[0] != "lambda_omega")
    git = lambda *c: subprocess.run(["git", *c], cwd=ROOT, capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()
    proto = ROOT / "research/m8f/M8F_C_PROTOCOL.md"
    manifest = dict(study="m8f-c", mode=args.mode, seeds=seeds, systems=systems,
                    workers=args.workers, git_commit=git("rev-parse", "HEAD"),
                    git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                    protocol_sha256=sha256(proto) if proto.exists() else None,
                    script_sha256=sha256(Path(__file__)), host=platform.node(),
                    python=sys.version.split()[0], numpy=np.__version__,
                    start=time.strftime("%Y-%m-%dT%H:%M:%S%z"), noises=NOISES,
                    scales=SCALES, g_grid=G_GRID)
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
    manifest.update(end=time.strftime("%Y-%m-%dT%H:%M:%S%z"), wall_s=time.time() - t0,
                    cases_sha256=sha256(out / "cases.jsonl.gz"))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
