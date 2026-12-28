"""Split isolation (plan M1 gate): adapter inputs never contain test targets, generation is
independent of the fitter, and perturbing test data cannot change what the fitter receives."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench"))
from sindy_bench import evaluate, systems  # noqa: E402

CASE = {"system": "lorenz", "task": "discovery", "seed": 11, "task_key": "k", "dtype": "float64",
        "params": {"system": {"n_steps": 300}, "method": {}}}


@pytest.fixture
def prep(tmp_path):
    return evaluate.prepare(dict(CASE), tmp_path / "a"), tmp_path / "a"


def test_fit_bundle_has_only_train_and_valid(prep):
    _, d = prep
    assert sorted(np.load(d / "fit.npz").files) == ["t", "x_train", "x_valid"]


def test_query_reveals_no_forecast_targets(prep):
    p, d = prep
    q = np.load(d / "query.npz")
    fut = p["evaluator"]["clean_test"]                  # forecast targets
    assert q["x0"].shape[0] == fut.shape[0]
    np.testing.assert_array_equal(q["x0"], fut[:, 0])   # only the initial states
    for xq in q["x_query"]:                             # derivative queries: other trajectories
        for f in fut:
            assert not np.allclose(xq[:5], f[:5])


def test_splits_use_disjoint_initial_conditions():
    data = systems.generate("lorenz", 11, {"n_steps": 50, "n_test": 4})
    x0s = [data[f"clean_{s}"][:, 0] for s in ("train", "valid", "test")]
    allx0 = np.concatenate(x0s)
    assert len(np.unique(allx0.round(12), axis=0)) == len(allx0)


def test_changing_test_seed_stream_does_not_change_train():
    a = systems.generate("lorenz", 11, {"n_steps": 50, "n_test": 2})
    b = systems.generate("lorenz", 11, {"n_steps": 50, "n_test": 6})
    np.testing.assert_array_equal(a["obs_train"], b["obs_train"])
    np.testing.assert_array_equal(a["obs_valid"], b["obs_valid"])


def test_generator_reproducible_and_hash_stable():
    a = systems.generate("oscillator", 3, {"n_steps": 50})
    b = systems.generate("oscillator", 3, {"n_steps": 50})
    assert systems.data_hash(a) == systems.data_hash(b)


def test_oscillator_analytic_derivative():
    d = systems.generate("oscillator", 1, {"n_steps": 200})
    x, dx = d["clean_train"][0], d["dx_train"][0]
    fd = np.gradient(x, d["t"], axis=0, edge_order=2)
    assert np.abs(fd[2:-2] - dx[2:-2]).max() < 1e-3


@pytest.mark.standard
def test_burgers_resolution_refinement():
    """Generator verified by refinement: 512 vs 1024 internal grid agree on the 256-point output."""
    p = dict(systems.BURGERS_SMALL.defaults, n_steps=21, n_train=1, n_valid=1, n_test=1)
    a = systems._burgers_generate({**p, "nx_fine": 512}, 5)["x_train"]
    b = systems._burgers_generate({**p, "nx_fine": 1024}, 5)["x_train"]
    assert np.abs(a - b).max() < 1e-6


def test_noise_is_relative_to_clean_scale():
    d = systems.generate("lorenz", 2, {"n_steps": 2000, "noise": 0.05})
    resid = (d["obs_train"] - d["clean_train"]).reshape(-1, 3)
    np.testing.assert_allclose(resid.std(0) / d["scale"], 0.05, rtol=0.1)
