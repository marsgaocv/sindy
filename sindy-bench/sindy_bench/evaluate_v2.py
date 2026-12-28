"""SINDy-Bench v2 evaluator: the v1 evaluator (evaluate.py, unchanged) plus the bench-v2 block.

A v2 case carries the opt-in parameter `bench_v2` (generated into every v2 protocol from
research/bench/panel_spec_v2.yaml). It changes no data, seed, case row or method setting:
`prepare` strips the key and calls `evaluate.prepare` on the identical v1 case (same fit.npz,
query.npz, truth and test targets), then adds evaluator-only state:
  * `evaluator["scale_ref"]`: the reference scale (refscale.py; M7-R6), never written to a file
    the worker can read;
  * worker-visible `spec` (spec.json and the runner's input): `data_hash` removed when
    `worker_isolation` is set (M7-R7: a data hash lets a worker confirm a regenerated dataset);
    the evaluator keeps it in `prep["v2"]` and records it in the case metrics.
`score` calls `evaluate.score` (score-v1 keys and the bench-v1 block, unchanged) and adds
`metrics.bench_v2` (bench2.py). The rescoring tool (sindy-bench/tools/rescore.py) uses the same
two functions on saved v1 artifacts.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import bench2, evaluate, refscale, systems

V2_KEY = "bench_v2"


def config_of(case: dict) -> dict | None:
    v = (case.get("params") or {}).get(V2_KEY)
    return v if isinstance(v, dict) else None


def v1_case(case: dict) -> dict:
    """The identical v1 case (the `bench_v2` key removed)."""
    c = copy.deepcopy(case)
    c["params"] = {k: v for k, v in (c.get("params") or {}).items() if k != V2_KEY}
    return c


def add_v2_state(prep: dict, case: dict, cfg: dict) -> dict:
    """Evaluator-only v2 state on top of a v1 `prep` (also used by rescore.py)."""
    sysm = systems.REGISTRY[case["system"]]
    v2: dict[str, Any] = {"config": cfg, "data_hash": prep["spec"].get("data_hash")}
    if sysm.kind in ("ode", "map"):
        ov = (case.get("params") or {}).get("system", {})
        scale, src = refscale.reference_scale(case["system"], ov)
        prep["evaluator"]["scale_ref"] = scale
        v2.update(scale_source=src, scale_version=refscale.REF_SCALE_VERSION,
                  scale_key=refscale.key(case["system"], ov))
    prep["v2"] = v2
    return prep


def prepare(case: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    cfg = config_of(case) or {}
    prep = evaluate.prepare(v1_case(case), artifact_dir)
    prep = add_v2_state(prep, case, cfg)
    spec = prep["spec"]
    spec["bench_v2"] = {"version": bench2.BENCH2_SCORING_VERSION}
    if cfg.get("worker_isolation"):
        spec.pop("data_hash", None)
    Path(spec["fit_path"]).parent.joinpath("spec.json").write_text(json.dumps(spec, indent=1))
    return prep


def bench_v2_block(prep: dict, result: dict, out: dict) -> dict | None:
    """bench-v2 metrics from the v1 score `out` and the saved output.npz (None when the v1
    scorer produced no bench block, e.g. a failed case or a contract error)."""
    spec, ev, truth = prep["spec"], prep["evaluator"], prep["truth"]
    out_path = Path(spec["output_path"])
    if result.get("status") != "completed" or not out_path.exists():
        return None
    v2meta = {k: v for k, v in prep.get("v2", {}).items() if k != "config"}
    if spec["kind"] == "pde":
        return {**bench2.pde(out["bench"]), **v2meta} if "bench" in out else None
    o = np.load(out_path, allow_pickle=False)
    if "m6c_json" in o:
        return {**bench2.m6c(o, ev, truth, spec), **v2meta}
    if "bench" not in out:
        return None
    return {**bench2.ode(o, ev, out["bench"], spec), **v2meta}


def score(prep: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    out = evaluate.score(prep, result)
    b2 = bench_v2_block(prep, result, out)
    if b2 is not None:
        out["bench_v2"] = b2
    return out
