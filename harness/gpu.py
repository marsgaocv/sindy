"""GPU discovery and allocation on a shared host: only GPUs without foreign compute processes."""
from __future__ import annotations

import subprocess
import threading

_lock = threading.Lock()
_held: set[int] = set()


def inventory() -> list[dict]:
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


def acquire(budget: dict) -> int | None:
    with _lock:
        for i in idle_ids(budget):
            if i not in _held:
                _held.add(i)
                return i
    return None


def release(i: int | None) -> None:
    with _lock:
        _held.discard(i)
