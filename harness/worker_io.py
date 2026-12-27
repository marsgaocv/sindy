"""Stdlib-only helpers shared by worker scripts in every environment (ref, pilot, dev).

Workers must not import the rest of the harness (other envs lack its dependencies).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from typing import Any, Callable


def atomic_write_json(path: str, obj: Any) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=_default)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _default(o: Any) -> Any:
    try:
        import numpy as np  # noqa: PLC0415
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def provenance(modules: list[str]) -> dict[str, Any]:
    """Prove which modules (file + version) this process actually imported."""
    out: dict[str, Any] = {"python": sys.version.split()[0], "executable": sys.executable,
                           "platform": platform.platform(), "pid": os.getpid(),
                           "threads_env": {k: os.environ.get(k) for k in
                                           ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                            "OPENBLAS_NUM_THREADS")},
                           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                           "modules": {}}
    for name in modules:
        mod = sys.modules.get(name)
        if mod is None:
            continue
        out["modules"][name] = {"version": getattr(mod, "__version__", "unavailable"),
                                "file": getattr(mod, "__file__", "unavailable")}
    return out


def main(run_case: Callable[[dict], dict], modules: list[str]) -> None:
    """Standard worker entry: read case input, call run_case, write a case_result/v1."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--backend", default=None)
    args = ap.parse_args()
    with open(args.input) as fh:
        inp = json.load(fh)
    if args.backend:
        inp["backend"] = args.backend
    t0 = time.perf_counter()
    try:
        res = run_case(inp)
        status = res.pop("status", "completed")
        failure = res.pop("failure_reason", None)
    except NotImplementedError as exc:
        res, status, failure = {}, "unsupported", f"NotImplementedError: {exc}"
    except Exception as exc:  # recorded, never swallowed silently
        res, status, failure = {}, "failed", f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    out = {"schema": "case_result/v1", "task_key": inp["task_key"], "status": status,
           "failure_reason": failure, "metrics": res.get("metrics", {}),
           "timings": {**res.get("timings", {}), "worker_total_s": time.perf_counter() - t0},
           "artifacts": res.get("artifacts", {}), "extra": res.get("extra", {}),
           "provenance": provenance(modules)}
    atomic_write_json(args.output, out)
    sys.exit(0 if status in ("completed", "unsupported") else 1)
