"""M5c bench: the term-addressed variant specs shared by both adapters (constraint order,
weights, sparse columns) and the parameterized Hopf generator (hopf_mu)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sindy-bench"))
from sindy_bench import systems, variants  # noqa: E402

import sindy  # noqa: E402

cap = pytest.mark.cap
TERMS = [[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]]          # Polynomial(2) on 2 inputs


@cap("OPT-17", "UTL-11", "PR-25")
def test_constraint_matrix_is_term_addressed_and_orders_agree():
    spec = [{"coef": [[0, [1, 0], 1.0], [1, [0, 1], -2.0]], "rhs": 3.0}]
    c, d = variants.constraint_matrix(spec, TERMS, 2)
    xi = np.arange(12.0).reshape(6, 2)
    assert c @ xi.ravel() == pytest.approx(xi[1, 0] - 2 * xi[2, 1]) and d.tolist() == [3.0]
    perm = [3, 0, 5, 1, 2, 4]                                      # same terms, other order
    c2, _ = variants.constraint_matrix(spec, [TERMS[i] for i in perm], 2)
    assert c2 @ xi[perm].ravel() == pytest.approx(c @ xi.ravel())
    np.testing.assert_array_equal(variants.to_target_order(c, 6),
                                  sindy.optimizers.reorder_constraints(c, 6, "target"))
    with pytest.raises(ValueError):
        variants.constraint_matrix(spec, TERMS + [[0, 0]], 2)


@cap("OPT-13", "OPT-10", "PR-25")
def test_weights_and_sparse_columns_follow_degree():
    w = variants.term_weights({"rule": "degree", "scale": 0.5}, TERMS, 3)
    assert w.shape == (6, 3) and w[:, 0].tolist() == [0, 0.5, 0.5, 1, 1, 1]
    assert variants.sparse_columns({"rule": "degree_ge", "value": 2}, TERMS) == [3, 4, 5]


@cap("LIB-17", "PR-28")
def test_hopf_mu_generator_matches_truth_and_cycles_mu():
    d = systems.generate("hopf_mu", 11, {"n_steps": 200})
    assert d["u_train"].shape == (3, 200, 1)
    assert sorted(set(d["u_train"][:, 0, 0])) == [-0.25, 0.25, 0.5]
    truth = systems.REGISTRY["hopf_mu"].truth
    for b in range(3):
        z = np.hstack([d["x_train"][b], d["u_train"][b]])
        rhs = np.zeros((200, 2))
        for (i, e), c in truth.items():
            rhs[:, i] += c * np.prod(z ** np.array(e), axis=1)
        np.testing.assert_allclose(rhs, d["dx_train"][b], atol=1e-12)
        fd = np.gradient(d["x_train"][b], 0.01, axis=0, edge_order=2)
        assert np.max(np.abs(fd[2:-2] - rhs[2:-2])) < 1e-3          # states solve the ODE
