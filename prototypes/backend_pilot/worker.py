"""Harness adapter for the backend pilot (adapters proto_numpy / proto_torch).

Two paths:
* bench path (input has `spec`): full fit -> canonical output.npz, scored by sindy-bench and
  differentially compared against the reference adapter.
* pilot path (case.system == "pilot"): microbenchmarks of plan §5 operations with matched
  formulas, 2 warmups + 7 timed repeats, device synchronisation, transfer-inclusive and
  device-resident timings, peak host/device memory, and error vs the scalar-loop reference.
"""
from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

T_START = time.perf_counter()
import numpy as np  # noqa: E402

T_NUMPY = time.perf_counter() - T_START
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from harness.worker_io import main  # noqa: E402

import data  # noqa: E402
import loop_ref  # noqa: E402
import np_proto  # noqa: E402

BACKEND = None
for i, a in enumerate(sys.argv):
    if a == "--backend":
        BACKEND = sys.argv[i + 1]
T_TORCH = None
if BACKEND == "torch":
    t0 = time.perf_counter()
    import torch  # noqa: E402

    import torch_proto  # noqa: E402
    T_TORCH = time.perf_counter() - t0

PDE_TERMS = [["pde", 0, 0], ["pde", 1, 0], ["pde", 2, 0], ["pde", 0, 1], ["pde", 0, 2],
             ["pde", 1, 1], ["pde", 2, 1], ["pde", 1, 2], ["pde", 2, 2]]


# ----------------------------------------------------------------------------- backend shim
class NumpyBackend:
    name = "numpy"

    def __init__(self, device, dtype):
        if device != "cpu":
            raise NotImplementedError("numpy backend is CPU only")
        self.dtype = np.float32 if dtype == "float32" else np.float64
        self.m = np_proto

    def to(self, a):
        return np.ascontiguousarray(a, dtype=self.dtype)

    def back(self, a):
        return np.asarray(a, dtype=np.float64)

    def sync(self):
        pass

    def mem_reset(self):
        pass

    def mem_peak(self):
        return "unavailable"


class TorchBackend:
    name = "torch"

    def __init__(self, device, dtype):
        if device == "cuda" and not torch.cuda.is_available():
            raise NotImplementedError("CUDA requested but unavailable")
        self.device = torch.device(device)
        self.dtype = torch.float32 if dtype == "float32" else torch.float64
        self.m = torch_proto
        t0 = time.perf_counter()
        torch.zeros(1, device=self.device)
        self.sync()
        self.init_s = time.perf_counter() - t0

    def to(self, a):
        return torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device)

    def back(self, a):
        return a.detach().to("cpu", torch.float64).numpy()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def mem_reset(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def mem_peak(self):
        if self.device.type == "cuda":
            return int(torch.cuda.max_memory_allocated())
        return "unavailable"


def make_backend(device, dtype):
    return TorchBackend(device, dtype) if BACKEND == "torch" else NumpyBackend(device, dtype)


def timeit(fn, bk, warmups=2, repeats=7):
    for _ in range(warmups):
        fn()
        bk.sync()
    ts = []
    out = None
    for _ in range(repeats):
        bk.sync()
        t0 = time.perf_counter()
        out = fn()
        bk.sync()
        ts.append(time.perf_counter() - t0)
    q = np.percentile(ts, [25, 50, 75])
    return out, {"median": float(q[1]), "iqr": float(q[2] - q[0]), "all": ts}


def maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ----------------------------------------------------------------------------- bench path
def run_bench(inp):
    spec = inp["spec"]
    m = spec["method"]
    bk = make_backend("cpu" if inp["case"].get("params", {}).get("device") is None
                      else inp["case"]["params"]["device"], spec["dtype"])
    if m["optimizer"]["type"] != "stlsq" or m.get("differentiation", {}).get("order", 2) != 2:
        raise NotImplementedError("pilot supports STLSQ + 2nd-order FD only")
    fit = np.load(spec["fit_path"])
    query = np.load(spec["query_path"])
    t = fit["t"]
    h = float(t[1] - t[0])
    thr, alpha, iters = m["optimizer"]["threshold"], m["optimizer"].get("alpha", 0.05), \
        m["optimizer"].get("max_iter", 20)
    timing = spec.get("timing") or {}
    W, R = int(timing.get("warmups", 0)), int(timing.get("repeats", 1))
    X = bk.to(fit["x_train"])
    if spec["kind"] == "ode":
        E, parent, var = np_proto.poly_terms(spec["dim"], m["library"]["degree"],
                                             m["library"].get("include_bias", True))

        def fitfn():
            th = bk.m.poly_features(X, parent, var)
            dX = bk.m.fd1(X, h, axis=-2)
            Theta = th.reshape(1, -1, th.shape[-1])     # shared model: pool trajectories
            Y = dX.reshape(1, -1, dX.shape[-1])
            return bk.m.stlsq(Theta, Y, thr, alpha, iters)[0][0]
        terms = E.tolist()
    else:
        def fitfn():
            th = bk.m.burgers_library(X, float(fit["x_grid"][1] - fit["x_grid"][0]))
            ut = bk.m.fd1(X, h, axis=-3)
            return bk.m.stlsq(th.reshape(1, -1, 9), ut.reshape(1, -1, 1), thr, alpha, iters)[0][0]
        terms = PDE_TERMS
    Xi, tf = timeit(fitfn, bk, W, R)
    out = {"coef": bk.back(Xi), "terms_json": np.array(json.dumps(terms))}
    xq = bk.to(query["x_query"])
    if spec["kind"] == "ode":
        out["deriv_pred"] = bk.back(bk.m.poly_features(xq, parent, var) @ Xi)
        tfc = query["t_forecast"]
        t0 = time.perf_counter()
        fc = bk.m.rk4_rollout(bk.to(query["x0"]), Xi, parent, var, float(tfc[1] - tfc[0]),
                              len(tfc) - 1)
        bk.sync()
        sim_s = time.perf_counter() - t0
        out["forecast"] = bk.back(fc)
    else:
        th = bk.m.burgers_library(xq, float(fit["x_grid"][1] - fit["x_grid"][0]))
        out["deriv_pred"] = bk.back(th @ Xi).reshape(query["x_query"].shape)
        sim_s = None
    np.savez(spec["output_path"], **out)
    timings = {"fit_s_median": tf["median"], "fit_s_iqr": tf["iqr"], "fit_s_all": tf["all"]}
    if sim_s is not None:
        timings["simulate_s"] = sim_s
    return {"metrics": {}, "timings": timings,
            "extra": {"backend": bk.name, "integrator": "RK4 fixed step (dt = forecast spacing)"}}


# ----------------------------------------------------------------------------- pilot path
def run_pilot(inp):
    c = inp["case"]
    p = c["params"]["cells"][c["grid"]["cell"]]
    device = c["params"].get("device", "cpu")
    threads = int(c["params"].get("threads", 1))
    if BACKEND == "torch":
        torch.set_num_threads(threads)
    bk = make_backend(device, c["dtype"])
    rss0 = maxrss_mb()
    wl = p["workload"]
    metrics, timings, extra = {}, {"import_numpy_s": T_NUMPY}, {"backend": bk.name,
                                                                "device": device}
    if T_TORCH is not None:
        timings["import_torch_s"] = T_TORCH
        timings["device_init_s"] = bk.init_s
        extra["torch_threads"] = torch.get_num_threads()
    if wl in ("fit", "features"):
        B, T, D, deg = p["B"], p["T"], p["D"], p["degree"]
        E, parent, var = np_proto.poly_terms(D, deg, True)
        P = len(E)
        metrics.update(P=P, N=T, B=B, D=D, underdetermined=float(P > T))
        est_bytes = B * T * P * 8 + B * D * P * P * 8
        extra["estimated_peak_bytes_float64"] = est_bytes
        if est_bytes > p.get("max_bytes", 40e9):
            raise NotImplementedError(f"estimated {est_bytes/1e9:.1f} GB exceeds cell cap")
        t_np, Xnp = data.make(p["system"], B, T, D, p["dt"], c["seed"])
        h = float(t_np[1] - t_np[0])
        bk.mem_reset()
        t0 = time.perf_counter()
        X = bk.to(Xnp)
        bk.sync()
        timings["transfer_in_s"] = time.perf_counter() - t0
        th, tt = timeit(lambda: bk.m.poly_features(X, parent, var), bk)
        timings["features_s"] = tt["median"]
        timings["features_iqr_s"] = tt["iqr"]
        if wl == "fit":
            dX, td = timeit(lambda: bk.m.fd1(X, h, axis=-2), bk)
            timings["fd_s"] = td["median"]
            thr, alpha = p["threshold"], p.get("alpha", 0.05)

            def fit_all():
                return bk.m.stlsq(bk.m.poly_features(X, parent, var), bk.m.fd1(X, h, axis=-2),
                                  thr, alpha, 20)
            (Xi, iters, _), tfit = timeit(fit_all, bk)
            timings["fit_s"] = tfit["median"]
            timings["fit_iqr_s"] = tfit["iqr"]
            timings["fit_all_s"] = tfit["all"]
            t0 = time.perf_counter()
            Xi_h = bk.back(Xi)
            timings["transfer_out_s"] = time.perf_counter() - t0
            timings["fit_transfer_inclusive_s"] = (timings["transfer_in_s"] + timings["fit_s"]
                                                   + timings["transfer_out_s"])
            metrics["stlsq_iters"] = int(iters)
            # correctness vs scalar-loop float64 reference on a subset of trajectories
            nref = min(B, int(p.get("ref_subset", 16)))
            t0 = time.perf_counter()
            Xi_ref = loop_ref.fit_independent(Xnp[:nref], h, E, thr, alpha, 20)
            timings["loop_ref_s_per_traj"] = (time.perf_counter() - t0) / nref
            dif = np.abs(Xi_h[:nref] - Xi_ref)
            sup_c, sup_r = np.abs(Xi_h[:nref]) > 0, np.abs(Xi_ref) > 0
            metrics.update(ref_subset=nref, coef_max_abs_diff_vs_loop=float(dif.max()),
                           coef_max_rel_diff_vs_loop=float((dif / np.maximum(np.abs(Xi_ref),
                                                                           1e-12)).max()),
                           support_agree_frac_vs_loop=float((sup_c == sup_r).mean()),
                           support_exact_traj_frac_vs_loop=float(
                               (sup_c == sup_r).all(axis=(1, 2)).mean()))
            Path(inp["artifact_dir"]).mkdir(parents=True, exist_ok=True)
            np.savez(Path(inp["artifact_dir"]) / "xi.npz", Xi=Xi_h)
            # batched predict
            _, tp = timeit(lambda: bk.m.poly_features(X, parent, var) @ Xi, bk)
            timings["predict_s"] = tp["median"]
    elif wl == "rollout":
        B, D, deg, steps = p["B"], p["D"], p["degree"], p["steps"]
        E, parent, var = np_proto.poly_terms(D, deg, True)
        rng = np.random.default_rng(c["seed"])
        if p["system"] == "lorenz":   # exact Lorenz coefficients in this basis
            Xi_np = np.zeros((len(E), 3))
            idx = {tuple(e): i for i, e in enumerate(E.tolist())}
            for (d, e), v in {(0, (1, 0, 0)): -10, (0, (0, 1, 0)): 10, (1, (1, 0, 0)): 28,
                              (1, (0, 1, 0)): -1, (1, (1, 0, 1)): -1, (2, (1, 1, 0)): 1,
                              (2, (0, 0, 1)): -8 / 3}.items():
                Xi_np[idx[e], d] = v
            x0 = np.stack([rng.uniform(-15, 15, B), rng.uniform(-15, 15, B),
                           rng.uniform(10, 40, B)], 1)
        else:
            raise NotImplementedError(p["system"])
        dt = p["dt"]
        x0b, Xib = bk.to(x0), bk.to(Xi_np)
        bk.mem_reset()
        y, tr = timeit(lambda: bk.m.rk4_rollout(x0b, Xib, parent, var, dt, steps), bk)
        timings["rollout_s"] = tr["median"]
        timings["rollout_iqr_s"] = tr["iqr"]
        yh = bk.back(y)
        y_np = np_proto.rk4_rollout(x0, Xi_np, parent, var, dt, steps)   # matched integrator
        metrics["rollout_max_abs_diff_vs_np64_rk4"] = float(np.abs(yh - y_np).max())
        from scipy.integrate import solve_ivp
        sol = solve_ivp(lambda _t, x: data.lorenz_rhs(x), (0, steps * dt), x0[0],
                        t_eval=np.arange(steps + 1) * dt, method="DOP853", rtol=1e-12, atol=1e-12)
        metrics["rk4_integration_err_vs_dop853"] = float(np.abs(y_np[0] - sol.y.T).max())
        metrics.update(B=B, steps=steps)
    elif wl == "pde":
        nx, nt = p["nx"], p["nt"]
        sys.path.insert(0, str(HERE.parents[1] / "sindy-bench"))
        from sindy_bench import systems
        d = systems.generate("burgers_small", c["seed"],
                             {"nx": nx, "nx_fine": max(512, nx), "n_steps": nt,
                              "dt": 10.0 / (nt - 1), "n_train": 1, "n_valid": 1, "n_test": 2})
        U = d["clean_train"]                                  # (1, T, X, 1)
        hx = float(d["x_grid"][1] - d["x_grid"][0])
        ht = float(d["t"][1] - d["t"][0])
        bk.mem_reset()
        t0 = time.perf_counter()
        Ub = bk.to(U)
        bk.sync()
        timings["transfer_in_s"] = time.perf_counter() - t0
        thr = p["threshold"]

        def fit_pde():
            th = bk.m.burgers_library(Ub, hx)
            ut = bk.m.fd1(Ub, ht, axis=-3)
            return bk.m.stlsq(th.reshape(1, -1, 9), ut.reshape(1, -1, 1), thr, 1e-5, 20)[0][0]
        Xi, tf = timeit(fit_pde, bk)
        timings["fit_s"] = tf["median"]
        timings["fit_iqr_s"] = tf["iqr"]
        xi = bk.back(Xi)[:, 0]
        metrics.update(nx=nx, nt=nt, n_rows=nx * nt, coef_u_ux=float(xi[5]),
                       coef_uxx=float(xi[4]),
                       n_active=int((np.abs(xi) > 0).sum()),
                       exact_recovery=float(set(np.nonzero(xi)[0]) == {4, 5}))
    else:
        raise NotImplementedError(wl)
    metrics["peak_rss_mb"] = maxrss_mb()
    metrics["rss_increase_mb"] = maxrss_mb() - rss0
    peak = bk.mem_peak()
    if peak != "unavailable":
        metrics["peak_device_bytes"] = peak
    else:
        extra["peak_device_bytes"] = "unavailable (CPU)"
    return {"metrics": metrics, "timings": timings, "extra": extra}


def run_case(inp):
    if inp["case"]["system"] == "pilot":
        return run_pilot(inp)
    return run_bench(inp)


if __name__ == "__main__":
    main(run_case, modules=["numpy", "scipy", "torch"])
