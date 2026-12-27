"""Scorer self-test adapter: returns KNOWN coefficients (truth or a declared perturbation).

method.toy in {"truth", "drop_term", "add_term", "scale_1pct", "permute_order"} lets tests check
that the scorer reports exactly the expected support/coefficient/forecast metrics, including
that term order does not matter. ODE systems only.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sindy-bench"))
from harness.worker_io import main  # noqa: E402
from sindy_bench import systems  # noqa: E402


def _monomials(dim, degree):
    out = []
    for deg in range(degree + 1):
        for combo in itertools.combinations_with_replacement(range(dim), deg):
            e = [0] * dim
            for c in combo:
                e[c] += 1
            out.append(tuple(e))
    return out


def run_case(inp):
    spec = inp["spec"]
    if spec["kind"] != "ode":
        raise NotImplementedError("toy adapter supports ODE systems only")
    sysm = systems.REGISTRY[spec["system"]]
    terms = _monomials(sysm.dim, 2)
    coef = np.zeros((len(terms), sysm.dim))
    for (d, tm), v in sysm.truth.items():
        coef[terms.index(tm), d] = v
    mode = spec["method"].get("toy", "truth")
    if mode == "drop_term":
        i, d = np.argwhere(coef != 0)[0]
        coef[i, d] = 0.0
    elif mode == "add_term":
        coef[terms.index(tuple([2] + [0] * (sysm.dim - 1))), 0] = 0.5
    elif mode == "scale_1pct":
        coef *= 1.01
    elif mode == "permute_order":
        perm = np.random.default_rng(0).permutation(len(terms))
        terms = [terms[i] for i in perm]
        coef = coef[perm]
    E = np.array(terms)

    def theta(x):  # x (..., D) -> (..., P)
        return np.prod(x[..., None, :] ** E, axis=-1)

    query = np.load(spec["query_path"])
    deriv = theta(query["x_query"]) @ coef
    tf = query["t_forecast"]
    fc = []
    for x0 in query["x0"]:
        sol = solve_ivp(lambda _t, x: theta(x) @ coef, (tf[0], tf[-1]), x0, t_eval=tf,
                        method="DOP853", rtol=1e-12, atol=1e-12)
        y = np.full((len(tf), sysm.dim), np.nan)
        y[: sol.y.shape[1]] = sol.y.T
        fc.append(y)
    np.savez(spec["output_path"], coef=coef, terms_json=np.array(json.dumps([list(t) for t in terms])),
             deriv_pred=deriv, forecast=np.stack(fc))
    return {"metrics": {}, "timings": {}}


if __name__ == "__main__":
    main(run_case, modules=["numpy", "scipy"])
