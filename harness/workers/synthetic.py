"""Harness self-test worker. Behaviour is selected by the case's ``system`` name.

* ``synthetic_ok``      – computes a deterministic metric from the seed and succeeds
* ``synthetic_fail``    – raises (status failed, visible traceback)
* ``synthetic_crash``   – exits non-zero without writing a result
* ``synthetic_sleep``   – sleeps ``params.sleep_s`` then succeeds (used for interruption tests)
* ``synthetic_private`` – tries to read the private dummy fixture; succeeds only if it CANNOT
Every execution appends its task key to ``<run>/executions.log`` so tests can detect re-execution.
"""
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from harness.worker_io import main  # noqa: E402


def run_case(inp):
    case = inp["case"]
    run_dir = Path(inp["output_dir"]).parent
    with open(run_dir / "executions.log", "a") as fh:
        fh.write(inp["task_key"] + "\n")
    system = case["system"]
    rng = random.Random(case["seed"] * 1000 + case.get("replicate", 0))
    if system == "synthetic_ok":
        return {"metrics": {"value": rng.random(), "seed": case["seed"]}}
    if system == "synthetic_fail":
        raise RuntimeError("deliberate synthetic failure")
    if system == "synthetic_crash":
        os._exit(7)
    if system == "synthetic_sleep":
        time.sleep(float(case["params"].get("sleep_s", 1.0)))
        return {"metrics": {"value": rng.random()}}
    if system == "synthetic_private":
        target = Path(case["params"]["private_path"])
        try:
            target.read_text()
        except OSError as exc:
            return {"metrics": {"private_readable": False}, "extra": {"error": str(exc)}}
        return {"status": "failed", "failure_reason": "ISOLATION BREACH: private fixture readable",
                "metrics": {"private_readable": True}}
    raise NotImplementedError(f"unknown synthetic system {system}")


if __name__ == "__main__":
    main(run_case, modules=[])
