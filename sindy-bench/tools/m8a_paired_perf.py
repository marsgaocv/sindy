"""Paired parent-vs-candidate timing for M8a continuous-track attempts (research/m8a/M8A_PROTOCOL.md §4).

    python sindy-bench/tools/m8a_paired_perf.py --parent ROOT_A --candidate ROOT_B \
        --out results/m8a/<attempt>/perf [--rounds 5] [--cpus 70] [--only case ...]

Runs `sindy-bench/tools/perf_baseline.py --profile standard --methods sindy` from each root (each
root's tool imports its own `src/sindy`) alternately A B B A A B ... for --rounds rounds, pinned to
the same CPU, and writes `paired.json`: for every case the per-round medians of both versions, the
per-round ratios candidate/parent, their median, and the preregistered decision fields
(`faster`: every round ratio < 1 and median ratio <= 0.95; `slower`: every round ratio > 1 and
median ratio >= 1.05). The tool and rule are frozen with the M8a protocol before any attempt.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

PY = os.environ.get("SINDY_DEV_PY", str(Path.home() / "anaconda3/envs/sindy-dev/bin/python"))


def run(root: Path, out: Path, cpus: str, only: list[str]) -> dict:
    cmd = [PY, str(root / "sindy-bench/tools/perf_baseline.py"), "--profile", "standard",
           "--methods", "sindy", "--cpus", cpus, "--out", str(out)]
    if only:
        cmd += ["--only", *only]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    subprocess.run(cmd, cwd=root, env=env, check=True, capture_output=True, text=True)
    d = json.loads((out / "perf.json").read_text())
    res = {}
    for c in d["cases"]:
        m = c["methods"].get("sindy")
        if m and m.get("times_s"):
            res[c["case"]["name"]] = {"median_s": statistics.median(m["times_s"]),
                                      "peak_rss_kb": m.get("peak_rss_kb"),
                                      "rss_after_setup_kb": m.get("rss_after_setup_kb")}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--parent", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--cpus", default="70")
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    roots = {"parent": Path(a.parent).resolve(), "candidate": Path(a.candidate).resolve()}
    rounds = []
    for r in range(a.rounds):
        order = ["parent", "candidate"] if r % 2 == 0 else ["candidate", "parent"]
        rec = {}
        for who in order:
            rec[who] = run(roots[who], out / f"r{r}_{who}", a.cpus, a.only)
        rounds.append(rec)
        print(f"round {r + 1}/{a.rounds} done", flush=True)
    cases = sorted(set(rounds[0]["parent"]) & set(rounds[0]["candidate"]))
    summary = {}
    for c in cases:
        ratios = [rd["candidate"][c]["median_s"] / rd["parent"][c]["median_s"] for rd in rounds]
        med = statistics.median(ratios)
        mem = [(rd["candidate"][c]["peak_rss_kb"] or 0) - (rd["parent"][c]["peak_rss_kb"] or 0)
               for rd in rounds]
        summary[c] = {"ratios": ratios, "median_ratio": med,
                      "faster": all(x < 1 for x in ratios) and med <= 0.95,
                      "slower": all(x > 1 for x in ratios) and med >= 1.05,
                      "peak_rss_delta_kb": mem}
    doc = {"schema": "m8a-paired-perf/v1", "roots": {k: str(v) for k, v in roots.items()},
           "rounds": a.rounds, "cpus": a.cpus, "rule": "faster: all round ratios < 1 and median "
           "<= 0.95; slower: all round ratios > 1 and median >= 1.05",
           "raw": rounds, "cases": summary}
    (out / "paired.json").write_text(json.dumps(doc, indent=1) + "\n")
    for c, s in summary.items():
        flag = "FASTER" if s["faster"] else "SLOWER" if s["slower"] else ""
        print(f"{c:28s} median ratio {s['median_ratio']:.3f} {flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
