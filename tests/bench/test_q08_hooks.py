"""M4 Q-08 evaluator hooks (experiments/m4-q08-*): the feature-scaling transform keeps the truth
consistent with the scaled data, the clean-data cache changes nothing, and the hooks are opt-in."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench"))
from sindy_bench import evaluate, systems  # noqa: E402


def _rhs(truth, z, dim):
    out = np.zeros_like(z)
    for (i, e), c in truth.items():
        out[..., i] += c * np.prod(z ** np.array(e), axis=-1)
    return out


@pytest.mark.parametrize("name,base", [("lorenz", 10.0), ("rossler", 0.1), ("duffing", 10.0)])
def test_scaled_truth_reproduces_scaled_derivatives(name, base):
    data = systems.generate(name, 11, {"n_steps": 200})
    s = base ** np.arange(systems.REGISTRY[name].dim)
    sd = evaluate.scale_states(data, s)
    st = evaluate.scale_truth(systems.REGISTRY[name].truth, s)
    z, dz = sd["clean_test"], sd["dx_test"]
    np.testing.assert_allclose(z, data["clean_test"] * s)
    np.testing.assert_allclose(_rhs(st, z, len(s)), dz, rtol=1e-9, atol=1e-9 * np.abs(dz).max())
    np.testing.assert_allclose(sd["scale"], data["scale"] * s)


def test_cache_is_identical_and_not_mutated():
    a = systems.generate("lorenz", 11, {"n_steps": 200, "noise": 0.01})
    b = systems.generate("lorenz", 11, {"n_steps": 200, "noise": 0.01}, cache=True)
    c = systems.generate("lorenz", 11, {"n_steps": 200, "noise": 0.05}, cache=True)
    d = systems.generate("lorenz", 11, {"n_steps": 200, "noise": 0.01}, cache=True)
    for k in a:
        if isinstance(a[k], np.ndarray):
            np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a[k], d[k])
    assert systems.data_hash(a) == systems.data_hash(d) != systems.data_hash(c)


def test_hooks_are_opt_in(tmp_path):
    case = {"system": "lorenz", "task": "discovery", "seed": 11, "task_key": "k",
            "dtype": "float64", "params": {"system": {"n_steps": 200}, "method": {}}}
    plain = evaluate.prepare(dict(case), tmp_path / "a")
    hooked = dict(case, params={**case["params"], "generator_cache": True,
                                "transform": {"n_steps_factor": 200 / 5000}})
    h = evaluate.prepare(hooked, tmp_path / "b")
    assert plain["spec"]["data_hash"] == h["spec"]["data_hash"]
    assert plain["truth"] == h["truth"] == systems.REGISTRY["lorenz"].truth
