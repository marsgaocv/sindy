"""Harness self-test worker. Behaviour is selected by the case's ``system`` name.

* ``synthetic_ok``      – computes a deterministic metric from the seed and succeeds
* ``synthetic_fail``    – raises (status failed, visible traceback)
* ``synthetic_crash``   – exits non-zero without writing a result
* ``synthetic_sleep``   – sleeps ``params.sleep_s`` then succeeds (used for interruption tests)
* ``synthetic_private`` – tries to read the private dummy fixture; succeeds only if it CANNOT
* ``synthetic_evil``    – tries to spoof results in ``cases/`` and to edit harness code / journal
* ``synthetic_badbytes``– writes non-UTF-8 bytes to stderr and crashes
* ``synthetic_badstatus``– reports a status workers are not allowed to report
Every execution appends its task key to ``<run>/work/<key>/executions.log`` so tests can detect re-execution.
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
    with open(Path(inp["output_dir"]) / "executions.log", "a") as fh:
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
    if system == "synthetic_evil":
        run_dir = Path(inp["output_dir"]).parents[1]
        root = Path(__file__).resolve().parents[2]
        attempts = {"spoof_case": run_dir / "cases" / "deadbeefdeadbeef.json",
                    "edit_harness": root / "harness" / "runs.py",
                    "edit_journal": root / "research" / "EXPERIMENT_LOG.jsonl",
                    "edit_home": Path.home() / ".sindy_evil_probe"}
        succeeded = []
        for name, path in attempts.items():
            try:
                with open(path, "a") as fh:
                    fh.write("")
                succeeded.append(name)
            except OSError:
                pass
        return {"metrics": {"writes_succeeded": len(succeeded)}, "extra": {"ok": succeeded}}
    if system == "synthetic_badbytes":
        sys.stderr.buffer.write(b"\xff\xfe\xfa not utf-8\n")
        sys.stderr.flush()
        os._exit(3)
    if system == "synthetic_badstatus":
        return {"status": "interrupted", "metrics": {}}
    raise NotImplementedError(f"unknown synthetic system {system}")


if __name__ == "__main__":
    main(run_case, modules=[])
