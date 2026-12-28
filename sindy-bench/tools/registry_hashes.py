"""SHA-256 of generate(name, seed) arrays for registered systems (registry-unchanged check, M7).

Run against any checkout of the bench package (default: this repository):
    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/registry_hashes.py \
        [--bench-root PATH/sindy-bench] [--systems a,b] [--out FILE]
Hashes every ndarray returned by systems.generate (sorted keys; key, dtype, shape and bytes),
for each system at SEEDS (development seeds) with the default parameters, plus one noisy draw
(noise=0.05) so the observation path is covered. The expected values for every system that
existed at checkpoint/m6-verified are stored in tests/bench/data/registry_hashes_m6.json
(computed once from a checkout of that tag) and compared by tests/bench/test_m7_registry.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 7)
NOISY = {"seed": 3, "noise": 0.05}


def array_hash(data: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(data):
        v = data[k]
        if isinstance(v, np.ndarray):
            a = np.ascontiguousarray(v)
            h.update(f"{k}|{a.dtype.str}|{a.shape}".encode())
            h.update(a.tobytes())
    return h.hexdigest()


def compute(systems, names=None) -> dict:
    names = sorted(systems.REGISTRY) if names is None else list(names)
    out = {}
    for name in names:
        rec = {f"seed={s}": array_hash(systems.generate(name, s)) for s in SEEDS}
        rec[f"seed={NOISY['seed']},noise={NOISY['noise']}"] = array_hash(
            systems.generate(name, NOISY["seed"], {"noise": NOISY["noise"]}))
        out[name] = rec
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--systems", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.bench_root)
    systems = importlib.import_module("sindy_bench.systems")
    res = {"bench_root": a.bench_root, "generator": systems.GENERATOR_VERSION,
           "numpy": np.__version__, "seeds": list(SEEDS), "noisy": NOISY,
           "hashes": compute(systems, a.systems.split(",") if a.systems else None)}
    txt = json.dumps(res, indent=1, sort_keys=True)
    if a.out:
        Path(a.out).write_text(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
