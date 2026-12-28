"""M7-R5 (criterion A3): the m5c ConstrainedSR3 presets, saved for a bitwise comparison between
two source trees (research/m6_5/constraint_check_v2.md).

    PYTHONPATH=<tree>/src python m5c_presets_bitwise.py OUT.npz        # once per tree
    python m5c_presets_bitwise.py --compare A.npz B.npz                # byte equality per key

Presets csr3_raw, csr3_raw_feature, csr3_projected, csr3_pin_raw, csr3_pin_projected of
experiments/m5c-variants-v2.yaml on lorenz seeds 29, 37, 41 at noise 0 and 0.01, built with the
candidate adapter's own constructors (sindy-bench/adapters/sindy_candidate.py) on the observed
training trajectory (obs_train) with finite differences of order 2, as the protocol."""
import sys
import warnings
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
PRESETS = ("csr3_raw", "csr3_raw_feature", "csr3_projected", "csr3_pin_raw",
           "csr3_pin_projected")


def run(out):
    sys.path[:0] = [str(ROOT / "sindy-bench"), str(ROOT / "sindy-bench" / "adapters")]
    import sindy
    import sindy_candidate as sc
    from sindy_bench import systems
    proto = yaml.safe_load(open(ROOT / "experiments" / "m5c-variants-v2.yaml"))
    m = proto["params"]["method"]
    arrays = {}
    for seed in proto["seeds"]:
        for noise in (0.0, 0.01):
            data = systems.generate("lorenz", seed, {"noise": noise})
            x = data["obs_train"][0]
            dt = float(data["t"][1] - data["t"][0])
            terms = [sc._canon_term(tm, 3) for tm in sc._library(m["library"], 3, 0).terms(3)]
            for name in PRESETS:
                o = proto["presets"][name]["method"]["optimizer"]
                model = sindy.SINDy(sc._library(m["library"], 3, 0),
                                    sc._optimizer(o, terms, 3),
                                    sc._differentiation(m["differentiation"]))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(x, dt=dt)
                k = f"{name}/s{seed}/n{noise:g}"
                arrays[k + "/coef"] = np.asarray(model.coefficients)
                arrays[k + "/state"] = np.array(str(model.status.solver.state))
                arrays[k + "/message"] = np.array(str(model.status.solver.message))
    np.savez(out, **arrays)
    print(f"{len(arrays)} arrays -> {out}")


def compare(a, b):
    x, y = np.load(a), np.load(b)
    keys = sorted(set(x.files) | set(y.files))
    bad = [k for k in keys if k not in x.files or k not in y.files
           or x[k].dtype != y[k].dtype or x[k].shape != y[k].shape
           or x[k].tobytes() != y[k].tobytes()]
    print(f"{len(keys) - len(bad)} of {len(keys)} arrays byte-identical")
    for k in bad:
        print("  differs:", k)
    return not bad


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        sys.exit(0 if compare(sys.argv[2], sys.argv[3]) else 1)
    run(sys.argv[1])
