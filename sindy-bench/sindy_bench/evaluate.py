"""Evaluator: builds adapter inputs (no test targets) and scores adapter outputs.

Split isolation: the adapter receives
  * fit.npz    – observed train and validation trajectories, time grid, spatial grid;
  * query.npz  – test *inputs* only: clean test states (for derivative prediction) and the
                 test initial states + target times (for forecasting).
Test targets (true derivatives, future states) and the scoring scale stay in evaluator.npz,
which the adapter never receives. Forecasts are scored on future samples only.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import metrics, systems


def _canon(term) -> tuple:
    if isinstance(term, (list, tuple)) and term and term[0] == "pde":
        return ("pde", int(term[1]), int(term[2]))
    if isinstance(term, (list, tuple)) and term and term[0] in ("sin", "cos"):
        return (str(term[0]), int(term[1]), int(term[2]))   # sin(k x_i): ("sin", k, i)
    return tuple(int(v) for v in term)


def prepare(case: dict[str, Any], artifact_dir: Path) -> dict[str, Any]:
    p = dict(case["params"])
    sys_overrides = p.pop("system", {})
    method = p.pop("method", {})
    control = p.pop("control", {})
    # Named negative controls (m1-negative-controls-v1): each must be detected as a failure.
    cc = p.pop("control_case", None)
    if cc == "missing_terms":
        method = {**method, "library": {**method["library"], "degree": 1}}
    elif cc == "dt_scaled":
        control = {**control, "dt_factor": 10.0}
    elif cc == "threshold_kills_all":
        method = {**method, "optimizer": {**method["optimizer"], "threshold": 1.0e3}}
    elif cc is not None:
        raise ValueError(f"unknown control_case {cc!r}")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    data = systems.generate(case["system"], case["seed"], sys_overrides)
    sysm = systems.REGISTRY[case["system"]]
    dt_true = float(data["params"]["dt"])
    dt_given = dt_true * float(control.get("dt_factor", 1.0))   # negative control hook
    fit = {"x_train": data["obs_train"], "x_valid": data["obs_valid"],
           "t": data["t"] * (dt_given / dt_true)}
    if "x_grid" in data:
        fit["x_grid"] = data["x_grid"]
    if "u_train" in data:                        # M4: controls sampled with the states
        fit["u_train"], fit["u_valid"] = data["u_train"], data["u_valid"]
    samp = method.get("sampling")
    if samp:                                     # M4: irregular per-trajectory time grids
        if samp.get("type") != "irregular_subsample":
            raise ValueError(f"unknown sampling {samp!r}")
        keep = float(samp["keep"])
        rows, ts = [], []
        n = fit["x_train"].shape[1]
        m_keep = max(int(round(keep * n)), 8)
        for b in range(fit["x_train"].shape[0]):
            rng = np.random.default_rng([case["seed"], 7, b])
            idx = np.sort(np.r_[0, n - 1, 1 + rng.choice(n - 2, m_keep - 2, replace=False)])
            rows.append(fit["x_train"][b, idx])
            ts.append(fit["t"][idx])
            if "u_train" in fit:
                fit.setdefault("_u", []).append(fit["u_train"][b, idx])
        fit["x_train"], fit["t_train"] = np.stack(rows), np.stack(ts)
        if "_u" in fit:
            fit["u_train"] = np.stack(fit.pop("_u"))
    np.savez(artifact_dir / "fit.npz", **fit)
    # Disjoint test trajectories: derivative queries reveal full states, so they must never be
    # the trajectories whose futures are scored (FAILURES.md F-0004).
    n_test = data["clean_test"].shape[0]
    if n_test < 2:
        raise ValueError("need >= 2 test trajectories (derivative and forecast sets are disjoint)")
    d_idx, f_idx = np.arange(0, n_test, 2), np.arange(1, n_test, 2)
    query = {"x_query": data["clean_test"][d_idx], "x0": data["clean_test"][f_idx, 0],
             "t_forecast": data["t"] * (dt_given / dt_true)}
    if "u_test" in data:
        query["u_query"], query["u_forecast"] = data["u_test"][d_idx], data["u_test"][f_idx]
    np.savez(artifact_dir / "query.npz", **query)
    ev = {"dx_test": data["dx_test"][d_idx], "clean_test": data["clean_test"][f_idx],
          "scale": data["scale"], "t": data["t"]}
    # `ev` stays in the evaluator process memory only; the worker can read the run directory,
    # so test targets are never written there. They are regenerated deterministically on resume.
    spec = {"system": case["system"], "kind": sysm.kind, "dim": sysm.dim,
            "state_names": sysm.state_names, "method": method, "task": case["task"],
            "dtype": case.get("dtype", "float64"), "timing": p.get("timing", {}),
            "fit_path": str(artifact_dir / "fit.npz"),
            "query_path": str(artifact_dir / "query.npz"),
            "output_path": str(artifact_dir / "output.npz"),
            "data_hash": systems.data_hash(data), "generator": systems.GENERATOR_VERSION}
    (artifact_dir / "spec.json").write_text(json.dumps(spec, indent=1))
    return {"spec": spec, "evaluator": ev, "truth": sysm.truth}


def score(prep: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    spec, ev, truth = prep["spec"], prep["evaluator"], prep["truth"]
    out: dict[str, Any] = {"scoring_version": metrics.SCORING_VERSION}
    out_path = Path(spec["output_path"])
    if result.get("status") != "completed" or not out_path.exists():
        return out
    o = np.load(out_path, allow_pickle=False)
    terms = [_canon(tm) for tm in json.loads(str(o["terms_json"]))]
    coef = o["coef"]                                    # (P, D) canonical convention
    D = spec["dim"]
    if coef.shape[0] != len(terms) or coef.shape[1] % D or \
            (coef.shape[1] != D and spec["method"].get("mode") != "independent"):
        out["adapter_contract_error"] = f"coef shape {coef.shape} vs {len(terms)} terms"
        return out
    # M4 mode="independent": columns are B blocks of D outputs; support metrics are the mean
    # over blocks (each block is scored against the same truth).
    blocks = []
    for blk in range(coef.shape[1] // D):
        est = {}
        for i, tm in enumerate(terms):
            for d in range(D):
                est[(d, tm)] = est.get((d, tm), 0.0) + float(coef[i, blk * D + d])
        blocks.append(metrics.support_metrics(est, truth))
    if len(blocks) == 1:
        out.update(blocks[0])
    else:
        out.update({k: float(np.mean([bl[k] for bl in blocks])) for k in blocks[0]
                    if all(isinstance(bl[k], (int, float, bool)) for bl in blocks)})
        out["n_blocks"] = len(blocks)
    if "deriv_pred" in o:
        out.update(metrics.derivative_error(o["deriv_pred"], ev["dx_test"]))
    if "forecast" in o:
        true_future = ev["clean_test"]
        weights = None
        out.update(metrics.forecast_metrics(o["forecast"], true_future, ev["t"], ev["scale"],
                                            weights=weights))
    return out
