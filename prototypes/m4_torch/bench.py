"""S3 (M4 plan): is an optional Torch path worth it for the M4 batched workloads?

Compares, on identical float64 data, the PRODUCTION NumPy/SciPy path (src/sindy) with the M2
Torch prototype kernels (prototypes/backend_pilot/torch_proto.py) on Torch CPU and CUDA:
  W1  batched independent fit: B Lorenz trajectories -> FD(2) + Polynomial(2) + STLSQ per
      trajectory (production: SINDy(...).fit(list, mode="independent"))
  W2  batched fixed-step RK4 forecast of M initial states (production: forecast(X0, t,
      method="rk4") -> simulate.rk4_batch)
Torch timings include host->device transfer of the inputs and device->host of the outputs
(the production API takes and returns NumPy arrays). Equivalence vs production is recorded
for every cell (support equality and max coefficient difference; max state difference).
Experimental only: nothing here is imported by src/sindy (C9: Torch stays optional and is
adopted only with a measured gain and an equivalence test).

Run (sindy-pilot env, which has torch + numpy + scipy):
  CUDA_VISIBLE_DEVICES=<idle GPU in 3-6> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ~/anaconda3/envs/sindy-pilot/bin/python prototypes/m4_torch/bench.py --out results/reports/m4_torch_bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "prototypes/backend_pilot"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import sindy  # noqa: E402
import torch_proto as TP  # noqa: E402
import np_proto as NP  # noqa: E402
from np_proto import poly_terms  # noqa: E402
from data import make  # noqa: E402

THR, ALPHA, DT = 0.1, 0.05, 0.002


def med(fn, sync=None, warm=1, reps=5):
    for _ in range(warm):
        fn()
        if sync:
            sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        if sync:
            sync()
        ts.append(time.perf_counter() - t0)
    q = np.percentile(ts, [25, 50, 75])
    return out, float(q[1]), float(q[2] - q[0])


def prod_terms_order(model, terms):
    """index map from prototype term order to production term order (exponent tuples)."""
    pos = {tuple(int(v) for v in t): i for i, t in enumerate(model.terms)}
    return [pos[tuple(int(v) for v in e)] for e in terms]


def w1(B, T, dev):
    t, X = make("lorenz", B, T, 3, DT, seed=0)          # (B, T, 3)
    X = np.ascontiguousarray(X, dtype=np.float64)
    lib = sindy.Polynomial(2)
    opt = sindy.STLSQ(threshold=THR, alpha=ALPHA, max_iter=20)

    def prod():
        return sindy.SINDy(lib, opt, sindy.FiniteDifference(order=2)).fit(
            list(X), dt=DT, mode="independent")
    m, t_np, iqr_np = med(prod, reps=3 if B >= 512 else 5)
    coef_np = np.asarray(m.coefficients)                  # (B, P, D) production order
    terms, parent, var = poly_terms(3, 2)
    order = prod_terms_order(m, terms)
    res = {"workload": "W1 independent fit", "B": B, "T": T, "P": len(terms),
           "numpy_s": t_np, "numpy_iqr_s": iqr_np}

    def npk():                                   # M2 batched NumPy kernel (same formulas as Torch)
        Th = NP.poly_features(X, parent, var)
        return NP.stlsq(Th, NP.fd1(X, DT, axis=1), THR, ALPHA, 20)[0]
    xi, t_k, iqr_k = med(npk, reps=3 if B >= 512 else 5)
    xi_p = np.zeros_like(coef_np); xi_p[:, order, :] = xi
    res.update(npkernel_s=t_k, npkernel_iqr_s=iqr_k, npkernel_speedup=t_np / t_k,
               npkernel_support_equal=bool(np.array_equal(xi_p != 0, coef_np != 0)),
               npkernel_max_coef_diff=float(np.max(np.abs(xi_p - coef_np))))
    for d in dev:
        device = torch.device(d)
        sync = torch.cuda.synchronize if device.type == "cuda" else None

        def tor():
            Xt = torch.from_numpy(X).to(device)
            dX = TP.fd1(Xt, DT, axis=1)
            Th = TP.poly_features(Xt, parent, var)
            Xi, _, _ = TP.stlsq(Th, dX, THR, ALPHA, 20)
            return Xi.cpu().numpy()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        xi, t_t, iqr_t = med(tor, sync, reps=3 if B >= 512 else 5)
        xi_p = np.zeros_like(coef_np)
        xi_p[:, order, :] = xi
        res[f"torch_{d}_s"], res[f"torch_{d}_iqr_s"] = t_t, iqr_t
        res[f"torch_{d}_speedup"] = t_np / t_t
        res[f"torch_{d}_support_equal"] = bool(np.array_equal(xi_p != 0, coef_np != 0))
        res[f"torch_{d}_max_coef_diff"] = float(np.max(np.abs(xi_p - coef_np)))
        if device.type == "cuda":
            res["cuda_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    return res


def w2(M, steps, dev):
    t, X = make("lorenz", 1, 4000, 3, DT, seed=0)
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=THR, alpha=ALPHA)).fit(X[0], dt=DT)
    rng = np.random.default_rng(1)
    X0 = X[0, rng.integers(0, 4000, M)] + 0.1 * rng.standard_normal((M, 3))
    tt = np.arange(steps + 1) * DT

    def prod():
        return m.forecast(X0, t=tt, method="rk4", include_initial=True)
    f, t_np, iqr_np = med(prod, reps=3 if M * steps > 2e6 else 5)
    terms, parent, var = poly_terms(3, 2)
    order = prod_terms_order(m, terms)
    Xi = np.asarray(m.coefficients)[order]                  # prototype order (P, D)
    res = {"workload": "W2 batched rk4 forecast", "M": M, "steps": steps,
           "numpy_s": t_np, "numpy_iqr_s": iqr_np, "numpy_ok": bool(f.ok) if hasattr(f, "ok") else None}
    st, t_k, iqr_k = med(lambda: NP.rk4_rollout(X0, np.broadcast_to(Xi, (M,) + Xi.shape), parent,
                                                 var, DT, steps), reps=3 if M * steps > 2e6 else 5)
    res.update(npkernel_s=t_k, npkernel_iqr_s=iqr_k, npkernel_speedup=t_np / t_k,
               npkernel_max_state_diff=float(np.nanmax(np.abs(st - f.states))))
    for d in dev:
        device = torch.device(d)
        sync = torch.cuda.synchronize if device.type == "cuda" else None

        def tor():
            x0 = torch.from_numpy(X0).to(device)
            xi = torch.from_numpy(Xi).to(device)
            return TP.rk4_rollout(x0, xi.expand(M, -1, -1), parent, var, DT, steps).cpu().numpy()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        st, t_t, iqr_t = med(tor, sync, reps=3 if M * steps > 2e6 else 5)
        res[f"torch_{d}_s"], res[f"torch_{d}_iqr_s"] = t_t, iqr_t
        res[f"torch_{d}_speedup"] = t_np / t_t
        diff = np.abs(st - f.states)
        res[f"torch_{d}_max_state_diff_first100"] = float(np.nanmax(diff[:, :101]))
        res[f"torch_{d}_max_state_diff"] = float(np.nanmax(diff))
        if device.type == "cuda":
            res["cuda_peak_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(1)
    dev = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "prototypes/m4_torch"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    prov = {"revision": rev, "dirty": dirty, "python": platform.python_version(),
            "numpy": np.__version__, "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "omp": os.environ.get("OMP_NUM_THREADS"), "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "dtype": "float64", "host": platform.node()}
    w1_cells = [(16, 1000), (128, 1000)] if a.quick else [(16, 1000), (128, 1000), (1024, 1000), (128, 10000)]
    w2_cells = [(16, 1000), (1024, 1000)] if a.quick else [(16, 1000), (128, 1000), (1024, 1000), (8192, 1000), (65536, 200)]
    rows = []
    for B, T in w1_cells:
        rows.append(w1(B, T, dev)); print(json.dumps(rows[-1]), flush=True)
    for M, s in w2_cells:
        rows.append(w2(M, s, dev)); print(json.dumps(rows[-1]), flush=True)
    prov["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    Path(a.out).write_text(json.dumps({"provenance": prov, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
