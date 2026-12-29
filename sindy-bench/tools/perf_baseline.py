"""Performance and memory baseline under the MASTER_PLAN §8.4 timing protocol (M7 workstream 4).

Protocol, as implemented here:
* **Isolation.** Every (case, method) runs in its own fresh worker process with the method's
  interpreter: `sindy` in the sindy-dev env (PYTHONPATH=<repo>/src), PySINDy 2.1.0 in the
  sindy-ref env. Inputs are generated once by the controller and loaded from the same .npz by
  both workers, so both sides see bit-identical data.
* **Pinned threads.** OMP/OPENBLAS/MKL/NUMEXPR/VECLIB thread variables are set in the worker
  environment (default 1); optional CPU affinity (`--cpus 3,4`) is applied in the worker with
  sched_setaffinity. The package itself never sets threads (contract C9).
* **Logged environment.** Host, CPU model, logical CPUs, load average before/after every case,
  git commit and dirty flag; per worker: interpreter, NumPy/SciPy/package versions and files,
  BLAS build info, the effective thread variables and CPU affinity. Device: CPU only (no
  accelerator path exists; nothing to synchronize).
* **Warm-up and repeats.** In each worker: setup (untimed), then 2 warm-up calls (the first is
  reported as the cold call), then 7 measured repeats (configurable). Each repeat is one call of
  the operation timed with perf_counter_ns.
* **Alternating order.** Both workers of a case stay alive and the controller sends "run" commands
  alternately (repeat r: sindy then PySINDy for even r, the reverse for odd r), so slow drift of
  the host affects both methods alike. Only one worker computes at any moment.
* **Statistics.** Per method median, mean, min, max, quartiles, IQR, relative IQR and MAD; per
  case the ratio of medians (sindy / PySINDy) and the median and quartiles of the paired
  per-repeat ratios. Flags: `unstable` (relative IQR > --max-rel-iqr for either method, or the
  1-min load average above --max-load or changing by > 25 % during the case),
  `within_noise` (the paired-ratio quartile range contains 1), `quality_mismatch` (the two
  results do not reach matched quality, see below). Times of unstable cases must not be used
  for claims.
* **Matched precision and quality.** float64 on both sides, the same library, optimizer
  settings, finite-difference order and integrator tolerances; each worker returns a quality
  figure for its own result (relative derivative error against the exact derivative, relative
  regression residual, rollout RMSE against the true trajectory, or a representation-free
  coefficient error for the PDE case). A comparison is quality-matched when both figures are
  below the case tolerance or within a factor 2 of each other.
* **Peak memory.** Peak resident set size (ru_maxrss) of each worker after the measured calls,
  and the RSS after setup, so the increase caused by the operation is visible. Device memory:
  not applicable (CPU only).

Operation set: library build, derivative, solve (sparse regression on a given design matrix),
fit, single prediction, complete rollout, tuning (a matched threshold grid with validation
scoring on both sides; plus sindy's native `tune=True`, sindy only), and scaling sweeps over
state dimension (Lorenz-96), feature count (polynomial degree), trajectory length, number of
independent systems (sindy mode="independent" vs a PySINDy loop), and a 1-D PDE grid.

Repeated-baseline mode (`--repeat-baseline N --gap-seconds S`) runs the whole profile N times in
separate windows and writes `noise.json`: for every case and method the between-run spread of
the medians and of the paired ratio, and the 95 % prediction half-width for a new run's median,
which is the measurement-noise input to the RSI-I non-inferiority margins.

    python sindy-bench/tools/perf_baseline.py --profile smoke --repeats 1 --out /tmp/perf_smoke
    python sindy-bench/tools/perf_baseline.py --profile standard --out results/perf/<stamp>
    python sindy-bench/tools/perf_baseline.py --profile standard --repeat-baseline 5 \
        --gap-seconds 600 --out results/perf/<stamp>-noise

Do not run timings while other experiments load the host: check `uptime`; the run records the
load and flags it, but contaminated timings cannot be repaired afterwards.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
INTERP = {"sindy": os.environ.get("SINDY_DEV_PY", str(HOME / "anaconda3/envs/sindy-dev/bin/python")),
          "pysindy": os.environ.get("SINDY_REF_PY", str(HOME / "anaconda3/envs/sindy-ref/bin/python"))}
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
TUNE_GRID = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)

# ------------------------------------------------------------------ profiles (declared cases)
# Each case: name, op, data spec, operation parameters, methods, quality tolerance.
def _cases(profile):
    s = profile == "smoke"
    T = 300 if s else 5000
    base = {"system": "lorenz", "T": T, "dt": 0.002}
    c = []

    def add(name, op, data, methods=("sindy", "pysindy"), tol=1e-3, **p):
        c.append({"name": name, "op": op, "data": data, "methods": list(methods), "tol": tol,
                  "degree": p.pop("degree", 2), "threshold": p.pop("threshold", 0.1), **p})

    add("library_build", "library_build", base)
    add("derivative", "derivative", base)
    add("solve", "solve", base)
    add("fit", "fit", base)
    add("predict_one", "predict_one", base)
    add("rollout", "rollout", base, n_roll=50 if s else 1000, tol=5e-2)
    add("tuning_grid", "tuning_grid", base)
    add("tuning_native", "tuning_native", base, methods=("sindy",))
    for D in ((6,) if s else (6, 12, 24, 48)):
        add(f"sweep_state_dim_D{D}", "fit", {"system": "lorenz96", "D": D, "T": 200 if s else 2000,
                                             "dt": 0.002})
    for deg in ((3,) if s else (2, 3, 4, 5)):
        add(f"sweep_features_deg{deg}", "fit", base, degree=deg)
    for n in ((200,) if s else (1000, 4000, 16000, 64000)):
        add(f"sweep_length_T{n}", "fit", {**base, "T": n})
    for b in ((2,) if s else (1, 4, 16, 64)):
        add(f"sweep_systems_B{b}", "systems", {**base, "T": 200 if s else 1000, "B": b})
    for nx in ((32,) if s else (64, 128, 256, 512)):
        add(f"pde_grid_X{nx}", "pde_fit", {"system": "heat", "X": nx, "T": 50 if s else 200,
                                          "dt": 0.01, "nu": 0.1}, tol=2e-2, threshold=0.05)
    return c


# ------------------------------------------------------------------ data (controller side)
def _lorenz(t, x):
    return np.array([10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]])


def _l96(t, x, F=8.0):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F


def make_data(spec, path):
    from scipy.integrate import solve_ivp
    rng = np.random.default_rng(12345)
    out = {"dt": spec["dt"]}
    if spec["system"] in ("lorenz", "lorenz96"):
        f = _lorenz if spec["system"] == "lorenz" else _l96
        D = 3 if spec["system"] == "lorenz" else spec["D"]
        n_traj = spec.get("B", 1)
        T, h = spec["T"], spec["dt"]
        Xs = []
        for b in range(max(n_traj, 1) + 1):          # one extra trajectory for validation
            x0 = (np.array([-8.0, 8.0, 27.0]) + rng.normal(0, 1, 3) if D == 3
                  else 8.0 + rng.normal(0, 0.5, D))
            burn = solve_ivp(f, (0, 1.0), x0, method="DOP853", rtol=1e-10, atol=1e-10).y[:, -1]
            t = np.arange(T) * h
            X = solve_ivp(f, (0, t[-1]), burn, t_eval=t, method="DOP853", rtol=1e-12,
                          atol=1e-12).y.T
            Xs.append(X)
        X = Xs[0]
        out.update(X=X, Xdot=np.array([f(0, x) for x in X]), Xv=Xs[-1],
                   Xs=np.stack(Xs[:n_traj]), Xsdot=np.stack([[f(0, x) for x in Xi]
                                                            for Xi in Xs[:n_traj]]))
        n_roll = spec.get("n_roll", 50)
        tr = np.arange(n_roll + 1) * h
        out["t_roll"] = tr
        out["X_roll_true"] = solve_ivp(f, (0, tr[-1]), X[0], t_eval=tr, method="DOP853",
                                       rtol=1e-12, atol=1e-12).y.T
    elif spec["system"] == "heat":
        nx, T, h, nu = spec["X"], spec["T"], spec["dt"], spec["nu"]
        x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
        t = np.arange(T) * h
        U = np.zeros((T, nx))
        for k, a, ph in ((1, 1.0, 0.3), (2, 0.5, 1.1), (3, 0.25, 2.0)):
            U += a * np.exp(-nu * k * k * t)[:, None] * np.sin(k * x[None, :] + ph)
        out.update(U=U[:, :, None], x=x, nu=nu)
    np.savez(path, **out)


def _rollout_spec(case):
    d = dict(case["data"])
    if case["op"] == "rollout":
        d["n_roll"] = case["n_roll"]
    return d


# ------------------------------------------------------------------ worker
def _blas_info(np_mod):
    try:
        cfg = np_mod.show_config(mode="dicts")
        return cfg.get("Build Dependencies", {}).get("blas")
    except Exception as e:  # pragma: no cover
        return repr(e)


def worker():
    import gc
    cfg = json.loads(sys.stdin.readline())
    if cfg.get("cpus"):
        os.sched_setaffinity(0, set(cfg["cpus"]))
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    method, case = cfg["method"], cfg["case"]
    d = dict(np.load(cfg["data"]))
    import scipy
    info = {"python": sys.version.split()[0], "executable": sys.executable,
            "numpy": np.__version__, "scipy": scipy.__version__, "blas": _blas_info(np),
            "threads": {k: os.environ.get(k) for k in THREAD_VARS},
            "affinity": sorted(os.sched_getaffinity(0)), "pid": os.getpid()}
    run, quality = (_ours if method == "sindy" else _ref)(case, d, info)
    rss_setup = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    warm = []
    res = None
    for _ in range(cfg["warmups"]):
        t0 = time.perf_counter_ns(); res = run(); warm.append((time.perf_counter_ns() - t0) / 1e9)
    print(json.dumps({"ready": True, "warmup_s": warm, "info": info}), flush=True)
    times = []
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "run":
            gc.collect()
            t0 = time.perf_counter_ns(); res = run(); s = (time.perf_counter_ns() - t0) / 1e9
            times.append(s)
            print(json.dumps({"t": s}), flush=True)
        elif cmd == "quit":
            break
    q = quality(res)
    print(json.dumps({"quality": q, "times": times, "rss_start_kb": rss0,
                      "rss_after_setup_kb": rss_setup,
                      "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),
          flush=True)


def _rel(a, b, trim=2):
    a, b = np.asarray(a)[trim:len(a) - trim], np.asarray(b)[trim:len(b) - trim]
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _pde_coef_error(coef, nu):
    """Representation-free: the true model has one nonzero coefficient (nu on u_xx)."""
    a = np.sort(np.abs(np.asarray(coef, dtype=float).ravel()))[::-1]
    return float(max(abs(a[0] - nu), a[1:].sum()) / nu)


def _ours(case, d, info):
    sys.path.insert(0, str(ROOT / "src"))
    import sindy
    info["package"] = {"name": "sindy", "version": sindy.__version__, "file": sindy.__file__}
    X, h, op = d.get("X"), float(d["dt"]), case["op"]

    def lib():
        return sindy.Polynomial(case["degree"])

    def opt(th=None):
        return sindy.STLSQ(threshold=case["threshold"] if th is None else th, alpha=0.05)

    def model(th=None):
        return sindy.SINDy(lib(), opt(th), sindy.FiniteDifference(order=2))

    if op == "library_build":
        return (lambda: lib().transform(X)), (lambda r: {"n_features": int(r.shape[1])})
    if op == "derivative":
        fd = sindy.FiniteDifference(order=2)
        return (lambda: fd(X, h)), (lambda r: {"rel_err": _rel(r, d["Xdot"])})
    if op == "solve":
        th = lib().transform(X)
        return (lambda: opt().fit(th, d["Xdot"])), (
            lambda r: {"rel_residual": _rel(th @ r.coef, d["Xdot"], 0)})
    if op == "fit":
        return (lambda: model().fit(X, dt=h)), (
            lambda r: {"rel_err": _rel(r.predict_derivative(X), d["Xdot"])})
    if op == "predict_one":
        m = model().fit(X, dt=h)
        x1 = X[:1]
        return (lambda: m.predict_derivative(x1)), (
            lambda r: {"rel_err": _rel(r, d["Xdot"][:1], 0)})
    if op == "rollout":
        m = model().fit(X, dt=h)
        t = d["t_roll"]
        true = d["X_roll_true"][1:]
        return (lambda: m.forecast(X[0], t=t, rtol=1e-10, atol=1e-10)), (
            lambda r: {"nrmse": float(np.sqrt(np.mean((r.states - true) ** 2)) / X.std()),
                       "ok": bool(r.status.ok)})
    if op == "systems":
        Xs = list(d["Xs"])
        return (lambda: model().fit(Xs, dt=h, mode="independent")), (
            lambda r: {"rel_err": float(np.mean([
                _rel(r.predict_derivative(Xi, trajectory=i), d["Xsdot"][i])
                for i, Xi in enumerate(Xs)]))})
    if op == "tuning_grid":
        Xv = d["Xv"]

        def grid():
            scores = [(model(th).fit(X, dt=h).score(Xv, dt=h), th) for th in TUNE_GRID]
            best = max(scores)
            return best
        return grid, (lambda r: {"best_threshold": r[1], "best_score": float(r[0])})
    if op == "tuning_native":
        Xv = d["Xv"]
        return (lambda: sindy.fit(X, dt=h, tune=True, validation=Xv)), (
            lambda r: {"rel_err": _rel(r.predict_derivative(X), d["Xdot"])})
    if op == "pde_fit":
        U, grid = d["U"], sindy.Grid(d["x"], periodic=True)

        def fit():
            return sindy.SINDy(sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 2,
                                                include_bias=True), opt(),
                               sindy.FiniteDifference(order=2)).fit(U, dt=h, grid=grid)
        return fit, (lambda r: {"coef_err": _pde_coef_error(r.coefficients(), float(d["nu"]))})
    raise ValueError(f"unknown op {op}")


def _ref(case, d, info):
    import warnings
    warnings.filterwarnings("ignore")
    import pysindy as ps
    info["package"] = {"name": "pysindy", "version": ps.__version__, "file": ps.__file__}
    X, h, op = d.get("X"), float(d["dt"]), case["op"]

    def lib():
        return ps.PolynomialLibrary(degree=case["degree"])

    def opt(th=None):
        return ps.STLSQ(threshold=case["threshold"] if th is None else th, alpha=0.05)

    def model(th=None):
        return ps.SINDy(optimizer=opt(th), feature_library=lib(),
                        differentiation_method=ps.FiniteDifference(order=2))

    if op == "library_build":
        return (lambda: lib().fit_transform(X)), (lambda r: {"n_features": int(r.shape[1])})
    if op == "derivative":
        fd = ps.FiniteDifference(order=2)
        return (lambda: fd(X, t=h)), (lambda r: {"rel_err": _rel(r, d["Xdot"])})
    if op == "solve":
        th = np.asarray(lib().fit_transform(X))
        return (lambda: opt().fit(th, d["Xdot"])), (
            lambda r: {"rel_residual": _rel(th @ r.coef_.T, d["Xdot"], 0)})
    if op == "fit":
        return (lambda: model().fit(X, t=h)), (
            lambda r: {"rel_err": _rel(r.predict(X), d["Xdot"])})
    if op == "predict_one":
        m = model().fit(X, t=h)
        x1 = X[:1]
        return (lambda: m.predict(x1)), (lambda r: {"rel_err": _rel(r, d["Xdot"][:1], 0)})
    if op == "rollout":
        m = model().fit(X, t=h)
        t = d["t_roll"]
        true = d["X_roll_true"][1:]
        kws = {"method": "LSODA", "rtol": 1e-10, "atol": 1e-10}
        return (lambda: m.simulate(X[0], t, integrator_kws=kws)), (
            lambda r: {"nrmse": float(np.sqrt(np.mean((r[1:] - true) ** 2)) / X.std()),
                       "ok": bool(len(r) == len(t))})
    if op == "systems":
        Xs = list(d["Xs"])
        return (lambda: [model().fit(Xi, t=h) for Xi in Xs]), (
            lambda r: {"rel_err": float(np.mean([_rel(m.predict(Xi), d["Xsdot"][i])
                                                 for i, (m, Xi) in enumerate(zip(r, Xs))]))})
    if op == "tuning_grid":
        Xv = d["Xv"]

        def grid():
            scores = [(model(th).fit(X, t=h).score(Xv, t=h), th) for th in TUNE_GRID]
            return max(scores)
        return grid, (lambda r: {"best_threshold": r[1], "best_score": float(r[0])})
    if op == "pde_fit":
        U = np.ascontiguousarray(np.swapaxes(d["U"], 0, 1))          # (X, T, 1)
        x = d["x"]

        def fit():
            plib = ps.PDELibrary(function_library=ps.PolynomialLibrary(degree=2,
                                                                       include_bias=False),
                                 derivative_order=2, spatial_grid=x, include_bias=True,
                                 differentiation_method=ps.FiniteDifference,
                                 diff_kwargs={"order": 2, "periodic": True})
            return ps.SINDy(feature_library=plib, optimizer=opt(),
                            differentiation_method=ps.FiniteDifference(order=2, axis=-2)
                            ).fit(U, t=h)
        return fit, (lambda r: {"coef_err": _pde_coef_error(r.coefficients(), float(d["nu"]))})
    raise ValueError(f"op {op} has no PySINDy counterpart")


# ------------------------------------------------------------------ controller
def _host():
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"hostname": platform.node(), "platform": platform.platform(), "cpu": cpu,
            "logical_cpus": os.cpu_count(), "loadavg": os.getloadavg(),
            "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "src")),
            "time": dt.datetime.now().astimezone().isoformat(timespec="seconds")}


def _start(method, case, data, args):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",) + THREAD_VARS}
    env.update({k: str(args.threads) for k in THREAD_VARS})
    env["PYTHONHASHSEED"] = "0"
    p = subprocess.Popen([INTERP[method], str(Path(__file__).resolve()), "--worker"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, env=env, cwd=str(ROOT))
    p.stdin.write(json.dumps({"method": method, "case": case, "data": str(data),
                              "warmups": args.warmups, "cpus": args.cpu_list}) + "\n")
    p.stdin.flush()
    return p


def _read(p, timeout):
    import select
    r, _, _ = select.select([p.stdout], [], [], timeout)
    if not r:
        raise TimeoutError(f"worker {p.pid} silent for {timeout} s")
    line = p.stdout.readline()
    if not line:
        raise RuntimeError(f"worker {p.pid} exited: {p.stderr.read()[-2000:]}")
    return json.loads(line)


def stats(ts):
    a = np.asarray(ts, dtype=float)
    if not len(a):
        return None
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {"n": int(len(a)), "median_s": float(med), "mean_s": float(a.mean()),
            "min_s": float(a.min()), "max_s": float(a.max()), "q1_s": float(q1), "q3_s": float(q3),
            "iqr_s": float(q3 - q1), "rel_iqr": float((q3 - q1) / med) if med > 0 else None,
            "mad_s": float(np.median(np.abs(a - med)))}


def _quality_matched(qa, qb, tol):
    num = [k for k in qa if isinstance(qa[k], float) and isinstance(qb.get(k), float)
           and k not in ("best_score",)]
    if not num:
        return all(qa.get(k) == qb.get(k) for k in qa)
    for k in num:
        a, b = qa[k], qb[k]
        if not ((a <= tol and b <= tol) or (min(a, b) > 0 and max(a, b) / min(a, b) <= 2)):
            return False
    if "best_threshold" in qa and qa.get("best_threshold") != qb.get("best_threshold"):
        return False
    return True


def run_case(case, workdir, args):
    data = workdir / f"{case['name']}.npz"
    if not data.exists():
        make_data(_rollout_spec(case), data)
    load0 = os.getloadavg()
    t_start = time.time()
    procs, out = {}, {"case": case, "methods": {}}
    try:
        for m in case["methods"]:
            procs[m] = _start(m, case, data, args)
        for m, p in procs.items():
            msg = _read(p, args.timeout)
            out["methods"][m] = {"warmup_s": msg["warmup_s"],
                                 "cold_s": msg["warmup_s"][0] if msg["warmup_s"] else None,
                                 "info": msg["info"], "times_s": []}
        order = list(procs)
        for r in range(args.repeats):
            seq = order if r % 2 == 0 else order[::-1]
            for m in seq:
                procs[m].stdin.write("run\n"); procs[m].stdin.flush()
                out["methods"][m]["times_s"].append(_read(procs[m], args.timeout)["t"])
        for m, p in procs.items():
            p.stdin.write("quit\n"); p.stdin.flush()
            fin = _read(p, args.timeout)
            out["methods"][m].update({k: fin[k] for k in ("quality", "rss_start_kb",
                                                          "rss_after_setup_kb", "peak_rss_kb")})
            out["methods"][m]["stats"] = stats(out["methods"][m]["times_s"])
            p.wait(timeout=30)
    except Exception as e:  # recorded, never dropped (failure-aware reporting)
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.kill()
    load1 = os.getloadavg()
    out["wall_s"] = time.time() - t_start
    out["loadavg_before"], out["loadavg_after"] = load0, load1
    flags = []
    if "error" not in out:
        rel = [v["stats"]["rel_iqr"] for v in out["methods"].values()
               if v["stats"] and v["stats"]["rel_iqr"] is not None]
        if any(x > args.max_rel_iqr for x in rel):
            flags.append("unstable:rel_iqr")
        if max(load0[0], load1[0]) > args.max_load:
            flags.append("unstable:host_load")
        if load0[0] > 0 and abs(load1[0] - load0[0]) / load0[0] > 0.25:
            flags.append("unstable:load_changed")
        if args.repeats < 5:
            flags.append("unstable:too_few_repeats")
        if len(out["methods"]) == 2 and "sindy" in out["methods"]:
            a, b = out["methods"]["sindy"], out["methods"]["pysindy"]
            pr = [x / y for x, y in zip(a["times_s"], b["times_s"]) if y > 0]
            if pr:
                q1, med, q3 = np.percentile(pr, [25, 50, 75])
                out["comparison"] = {
                    "ratio_of_medians_sindy_over_pysindy":
                        a["stats"]["median_s"] / b["stats"]["median_s"],
                    "paired_ratio_median": float(med), "paired_ratio_q1": float(q1),
                    "paired_ratio_q3": float(q3),
                    "peak_rss_ratio": a["peak_rss_kb"] / b["peak_rss_kb"],
                    "quality_matched": _quality_matched(a["quality"], b["quality"], case["tol"])}
                if q1 <= 1 <= q3:
                    flags.append("within_noise")
                if not out["comparison"]["quality_matched"]:
                    flags.append("quality_mismatch")
    out["flags"] = flags
    return out


def run_profile(args, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = out_dir / "data"
    workdir.mkdir(exist_ok=True)
    cases = [c for c in _cases(args.profile) if not args.only or c["name"] in args.only]
    for c in cases:
        c["methods"] = [m for m in c["methods"] if m in args.methods]
    res = {"schema": "perf-baseline/v1", "protocol": {
        "warmups": args.warmups, "repeats": args.repeats, "threads": args.threads,
        "cpus": args.cpu_list, "alternating_order": True, "max_rel_iqr": args.max_rel_iqr,
        "max_load": args.max_load, "profile": args.profile, "timer": "perf_counter_ns",
        "isolation": "one fresh worker process per (case, method)"},
        "host": _host(), "cases": []}
    for c in cases:
        r = run_case(c, workdir, args)
        res["cases"].append(r)
        print(f"{c['name']:28s} " + " ".join(
            f"{m}={v['stats']['median_s'] * 1e3:.3f}ms" for m, v in r["methods"].items()
            if v.get("stats")) + (f" ERROR {r['error']}" if "error" in r else "")
            + (f" flags={r['flags']}" if r["flags"] else ""), flush=True)
    res["host_end"] = _host()
    return res


def noise_summary(runs):
    """Between-run measurement noise for every case/method and paired ratio."""
    from statistics import mean, stdev
    n = len(runs)
    tq = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
          10: 2.262}.get(n, 1.96)                          # t_{0.975, n-1}
    out = {}
    names = [c["case"]["name"] for c in runs[0]["cases"]]
    for i, name in enumerate(names):
        entry = {}
        for m in runs[0]["cases"][i]["methods"]:
            meds = [r["cases"][i]["methods"][m]["stats"]["median_s"] for r in runs
                    if r["cases"][i]["methods"].get(m, {}).get("stats")]
            if len(meds) >= 2:
                logs = [math.log(x) for x in meds]
                sd = stdev(logs)
                entry[m] = {"run_medians_s": meds, "cv_of_medians": stdev(meds) / mean(meds),
                            "sd_log_median": sd,
                            "pred95_rel_halfwidth": math.exp(tq * sd * math.sqrt(1 + 1 / len(meds)))
                            - 1}
        ratios = [r["cases"][i].get("comparison", {}).get("ratio_of_medians_sindy_over_pysindy")
                  for r in runs]
        ratios = [x for x in ratios if x]
        if len(ratios) >= 2:
            sd = stdev([math.log(x) for x in ratios])
            entry["ratio"] = {"run_ratios": ratios, "sd_log_ratio": sd,
                              "pred95_rel_halfwidth": math.exp(tq * sd * math.sqrt(
                                  1 + 1 / len(ratios))) - 1}
        out[name] = entry
    return {"schema": "perf-noise/v1", "n_runs": n, "t_quantile": tq,
            "definition": "pred95_rel_halfwidth = exp(t_{0.975,n-1} * sd(log run medians) * "
                          "sqrt(1 + 1/n)) - 1: relative half-width of a 95 % prediction interval "
                          "for the median of one new run; a candidate for the RSI-I "
                          "non-inferiority margin of that case", "cases": out}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--profile", choices=["smoke", "standard"], default="smoke")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--warmups", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--cpus", default="", help="comma-separated CPU ids for the workers")
    ap.add_argument("--methods", nargs="+", default=["sindy", "pysindy"])
    ap.add_argument("--only", nargs="*", help="case names to run")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--max-rel-iqr", type=float, default=0.10)
    ap.add_argument("--max-load", type=float, default=0.25 * (os.cpu_count() or 1))
    ap.add_argument("--repeat-baseline", type=int, default=0)
    ap.add_argument("--gap-seconds", type=float, default=0)
    args = ap.parse_args(argv)
    if args.worker:
        worker()
        return 0
    if args.out is None:
        ap.error("--out is required")
    args.cpu_list = [int(c) for c in args.cpus.split(",") if c.strip()]
    if args.repeat_baseline:
        runs = []
        for k in range(args.repeat_baseline):
            if k and args.gap_seconds:
                time.sleep(args.gap_seconds)
            r = run_profile(args, args.out / f"run_{k:02d}")
            (args.out / f"run_{k:02d}" / "perf.json").write_text(json.dumps(r, indent=1) + "\n")
            runs.append(r)
        (args.out / "noise.json").write_text(json.dumps(noise_summary(runs), indent=1) + "\n")
        print(f"wrote {args.out / 'noise.json'}")
        return 0
    r = run_profile(args, args.out)
    (args.out / "perf.json").write_text(json.dumps(r, indent=1) + "\n")
    print(f"wrote {args.out / 'perf.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
