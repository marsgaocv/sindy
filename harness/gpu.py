"""GPU discovery and allocation on a shared host.

Only GPUs that are in the budget's allow-list and have no foreign compute processes are used.
Reservations are cross-process: an exclusive non-blocking ``flock`` on
``/tmp/sindy-gpu-<index>.lock`` is held for the lifetime of the case.
"""
from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import time

LOCK_DIR = os.environ.get("SINDY_GPU_LOCK_DIR", "/tmp")


def inventory() -> list[dict]:
    if shutil.which("nvidia-smi") is None:
        return []
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,"
                        "utilization.gpu,driver_version", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    if q.returncode != 0:
        return []
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                           "--format=csv,noheader"], capture_output=True, text=True).stdout
    busy = {line.split(",")[0].strip() for line in apps.splitlines() if line.strip()}
    out = []
    for line in q.stdout.splitlines():
        idx, uuid, name, used, total, util, drv = [x.strip() for x in line.split(",")]
        out.append({"index": int(idx), "uuid": uuid, "name": name, "mem_used_mib": int(used),
                    "mem_total_mib": int(total), "util_pct": int(util), "driver": drv,
                    "foreign_processes": uuid in busy})
    return out


def idle_ids(budget: dict) -> list[int]:
    allowed = set(budget.get("gpu_ids_allowed", []))
    return [g["index"] for g in inventory()
            if g["index"] in allowed and not g["foreign_processes"] and g["mem_used_mib"] < 500]


class Reservation:
    def __init__(self, index: int, fd: int):
        self.index, self.fd = index, fd

    def release(self) -> None:
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)


def _try_lock(i: int) -> Reservation | None:
    fd = os.open(os.path.join(LOCK_DIR, f"sindy-gpu-{i}.lock"), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return Reservation(i, fd)


def acquire(budget: dict, wait_s: float, stop=None) -> Reservation | None:
    """Block (polling) until an idle allowed GPU can be reserved, or ``wait_s`` elapses."""
    t0 = time.time()
    while True:
        for i in idle_ids(budget):
            r = _try_lock(i)
            if r is not None:
                return r
        if time.time() - t0 > wait_s or (stop is not None and stop.is_set()):
            return None
        time.sleep(2.0)
