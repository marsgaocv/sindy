"""CONTRACTS-v0.2 checks that are not tied to one algorithm."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import sindy

cap = pytest.mark.cap
ROOT = Path(__file__).resolve().parents[2]


@cap("C9", "INT-13", "INT-10", "PR-22")
def test_import_pulls_no_optional_dependencies():
    code = ("import sys, sindy, numpy as np; m = sindy.fit(np.random.rand(30, 2), dt=0.1); "
            "m._rollout([0.1, 0.2], steps=5); "
            "bad = [k for k in ('sklearn', 'torch', 'pysindy', 'cvxpy', 'derivative', 'jax') "
            "if k in sys.modules]; print(bad)")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


@cap("INT-11")
def test_public_namespace_matches_all():
    for name in sindy.__all__:
        assert hasattr(sindy, name), name
    public = {n for n in dir(sindy) if not n.startswith("_") and n not in
              {"differentiation", "libraries", "optimizers", "model", "simulate", "io", "compat",
               "controls", "ensemble", "weak", "baselines"}}      # importable, documented
    assert public <= set(sindy.__all__), public - set(sindy.__all__)  # in their reference pages


@cap("C6")
def test_float64_everywhere():
    x = np.random.default_rng(0).standard_normal((40, 2)).astype(np.float32)
    m = sindy.fit(x, dt=np.float32(0.1))
    assert m.coefficients().dtype == np.float64
    assert m.predict_derivative(x).dtype == np.float64
    assert m._rollout(x[0], steps=3).states.dtype == np.float64


@cap("C6", "PR-21")
def test_no_global_rng_use():
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    x = np.random.default_rng(0).standard_normal((40, 2))
    sindy.SINDy(optimizer=sindy.SR3()).fit(x, dt=0.1).simulate(x[0], steps=5)
    sindy.SINDy(optimizer=sindy.Lasso(alpha=0.01)).fit(x, dt=0.1)
    np.testing.assert_array_equal(np.random.get_state()[1], before)


@cap("C1")
def test_inputs_never_mutated():
    x = np.random.default_rng(0).standard_normal((40, 2))
    t = np.linspace(0, 3.9, 40)
    x0, t0 = x.copy(), t.copy()
    m = sindy.SINDy(differentiation=sindy.SmoothedFiniteDifference(window_length=7)).fit(x, t=t)
    m.predict_derivative(x); m.score(x, t=t); m._rollout(x[0], t=t)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(t, t0)


@cap("C7", "PR-24")
@pytest.mark.parametrize("call,cap_id", [
    (lambda: sindy.fit(np.ones((2, 3, 4, 2)), dt=1), "DAT-09"),
    (lambda: sindy.SR3(regularizer="weighted_l0"), "OPT-13"),
    (lambda: sindy.SINDy(optimizer=sindy.SR3()).fit([np.random.rand(20, 2)] * 2, dt=0.1,
                                                     mode="shared_support"), "PR-02"),
])
@cap("C7")
def test_unsupported_requests_name_capability(call, cap_id):
    with pytest.raises(NotImplementedError, match=cap_id):
        call()


@cap("C7", "LIB-10")
def test_sparse_input_refused():
    import scipy.sparse as sp
    with pytest.raises(NotImplementedError, match="LIB-10"):
        sindy.fit(sp.csr_matrix(np.eye(5)), dt=1.0)


@cap("C5", "PR-12")
def test_status_on_every_result():
    x = np.random.default_rng(0).standard_normal((40, 2))
    m = sindy.fit(x, dt=0.1)
    d = m.status.as_dict()
    json.dumps(d)
    assert {"state", "iterations", "rank", "cond", "rank_deficient"} <= set(d["solver"])
    f = m._rollout(x[0], steps=3)
    assert set(f.status.as_dict()) == {"ok", "message", "t_last_valid", "n_valid", "nfev"}
