"""Randomized multi-arm paired timing with host-load monitoring (M8a follow-up F1, research/m8a/M8A_F1_PROTOCOL.md).

    python sindy-bench/tools/m8a_multiarm_perf.py --arm M7=ROOT --arm A4=ROOT ... \
        --out DIR --blocks 12 --seed 20261228 [--cpus 70 --sibling 30] [--only case ...] [--no-aslr]

Each block runs every arm once, in an order drawn from a seeded RNG (numpy default_rng(seed),
permutation per block). Each run is one fresh process tree of the arm's own
`sindy-bench/tools/perf_baseline.py --profile standard --methods sindy` pinned to --cpus, which
imports that arm's `src/sindy`. The perf tool must be byte-identical across arms (checked).

Host monitoring per run: /proc/stat deltas for the measurement CPU, its SMT sibling and the whole
host; load average before/after; the measurement CPU's scaling_cur_freq sampled every 0.5 s; the
top CPU consumers (ps) before the run. Records are appended to runs.jsonl as each run finishes,
so an interrupted campaign resumes without repeating or double counting completed runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

PY = os.environ.get("SINDY_DEV_PY", str(Path.home() / "anaconda3/envs/sindy-dev/bin/python"))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cpu_times() -> dict:
    out = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu"):
            f = line.split()
            v = [int(x) for x in f[1:]]
            idle = v[3] + v[4]
            out[f[0]] = (sum(v), idle)
    return out


def busy(a: dict, b: dict, key: str) -> float | None:
    if key not in a or key not in b:
        return None
    tot, idle = b[key][0] - a[key][0], b[key][1] - a[key][1]
    return None if tot <= 0 else 1.0 - idle / tot


def freq(cpu: str) -> int | None:
    try:
        return int(Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq").read_text())
    except OSError:
        return None


def top_procs(n: int = 6) -> list[str]:
    r = subprocess.run(["ps", "-eo", "user,pcpu,psr,comm", "--sort=-pcpu"],
                       capture_output=True, text=True)
    return [" ".join(l.split()) for l in r.stdout.splitlines()[1:n + 1]]


def run_one(root: Path, out: Path, a) -> dict:
    cmd = [PY, str(root / "sindy-bench/tools/perf_baseline.py"), "--profile", "standard",
           "--methods", "sindy", "--cpus", a.cpus, "--out", str(out)]
    if a.only:
        cmd += ["--only", *a.only]
    if a.no_aslr:
        cmd = ["setarch", os.uname().machine, "-R", *cmd]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    mon = {"top_before": top_procs(), "load_before": os.getloadavg()}
    freqs, stop = [], threading.Event()

    def sampler():
        while not stop.is_set():
            freqs.append(freq(a.cpus.split(",")[0]))
            stop.wait(0.5)

    c0 = cpu_times()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
    wall = time.time() - t0
    stop.set()
    th.join()
    c1 = cpu_times()
    cpu = a.cpus.split(",")[0]
    f = [x for x in freqs if x]
    mon.update({"load_after": os.getloadavg(), "wall_s": wall, "exit": proc.returncode,
                "busy_cpu": busy(c0, c1, f"cpu{cpu}"), "busy_sibling": busy(c0, c1, f"cpu{a.sibling}"),
                "busy_host": busy(c0, c1, "cpu"),
                "freq_khz_mean": statistics.mean(f) if f else None,
                "freq_khz_min": min(f) if f else None, "freq_samples": len(f)})
    if proc.returncode != 0:
        mon["stderr_tail"] = proc.stderr[-2000:]
        return {"monitor": mon, "cases": {}}
    d = json.loads((out / "perf.json").read_text())
    cases = {}
    for c in d["cases"]:
        m = c["methods"].get("sindy")
        if m and m.get("times_s"):
            cases[c["case"]["name"]] = {"median_s": statistics.median(m["times_s"]),
                                        "times_s": m["times_s"], "peak_rss_kb": m.get("peak_rss_kb"),
                                        "flags": c.get("flags", [])}
    return {"monitor": mon, "cases": cases}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", action="append", required=True, help="NAME=ROOT")
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--cpus", default="70")
    ap.add_argument("--sibling", default="30")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--no-aslr", action="store_true")
    a = ap.parse_args(argv)
    arms = {}
    for s in a.arm:
        k, v = s.split("=", 1)
        arms[k] = Path(v).resolve()
    tools = {k: sha(r / "sindy-bench/tools/perf_baseline.py") for k, r in arms.items()}
    if len(set(tools.values())) != 1:
        raise SystemExit(f"perf_baseline.py differs across arms: {tools}")
    out = Path(a.out).resolve()  # absolute: perf_baseline runs with cwd = the arm root (F-0024)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"arms": {k: {"root": str(r),
                         "head": subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"],
                                                capture_output=True, text=True).stdout.strip(),
                         "src_tree": subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD:src"],
                                                    capture_output=True, text=True).stdout.strip(),
                         "src_dirty": bool(subprocess.run(["git", "-C", str(r), "status", "--porcelain", "--", "src"],
                                                          capture_output=True, text=True).stdout.strip())}
                     for k, r in arms.items()},
            "perf_tool_sha256": next(iter(tools.values())), "blocks": a.blocks, "seed": a.seed,
            "cpus": a.cpus, "sibling": a.sibling, "only": a.only, "no_aslr": a.no_aslr}
    mp = out / "meta.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        if {k: v for k, v in old.items()} != meta:
            raise SystemExit("meta.json differs from this invocation; refusing to resume into it")
    else:
        mp.write_text(json.dumps(meta, indent=1))
    rng = np.random.default_rng(a.seed)
    names = sorted(arms)
    orders = [[names[i] for i in rng.permutation(len(names))] for _ in range(a.blocks)]
    log = out / "runs.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done.add((r["block"], r["arm"]))
    for b, order in enumerate(orders):
        for pos, arm in enumerate(order):
            if (b, arm) in done:
                continue
            rd = out / f"b{b:02d}_{arm}"
            res = run_one(arms[arm], rd, a)
            rec = {"block": b, "pos": pos, "arm": arm, "order": order, "ts": time.time(), **res}
            with log.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"block {b + 1}/{a.blocks} {arm} exit={res['monitor']['exit']} "
                  f"wall={res['monitor']['wall_s']:.0f}s sib={res['monitor']['busy_sibling']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
