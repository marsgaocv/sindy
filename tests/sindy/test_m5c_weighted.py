"""M5c: weighted SR3 regularizers (OPT-13) and the prox table they use (UTL-09). Analytic prox
checks by brute-force minimization, a mutation control, recorded PySINDy 2.1.0 values."""
import numpy as np
import pytest

import sindy
from sindy import optimizers as opt

cap = pytest.mark.cap

R = {"l0": lambda z: (z != 0).astype(float), "l1": np.abs, "l2": lambda z: z * z}


def prox_errors(prox, name, x, weight):
    """prox(x) must minimize weight·R(z) + ½(z - x)² elementwise: compare its objective with
    a fine grid plus the analytic candidates {0, x, soft(x), x/(1+2w)}. Returns the excess."""
    xs, ws = np.broadcast_arrays(x, weight)
    got = prox(name, x, weight)
    grid = np.linspace(-4, 4, 8001)
    excess = []
    for xi, wi, zi in zip(xs.ravel(), ws.ravel(), np.broadcast_to(got, xs.shape).ravel()):
        cand = np.r_[grid, 0.0, xi, np.sign(xi) * max(abs(xi) - wi, 0), xi / (1 + 2 * wi)]
        f = wi * R[name](cand) + 0.5 * (cand - xi) ** 2
        fz = wi * R[name](np.array([zi]))[0] + 0.5 * (zi - xi) ** 2
        excess.append(fz - f.min())
    return float(max(excess))


X = np.array([[-2.0, -0.3, 0.0], [0.05, 0.7, 1.9]])
W = np.array([[0.0, 0.1, 2.0], [0.5, 0.2, 1.0]])


@cap("UTL-09", "OPT-13")
@pytest.mark.parametrize("name", ["l0", "l1", "l2"])
def test_prox_minimizes_scalar_and_elementwise_weights(name):
    assert prox_errors(opt.prox, name, X, 0.3) <= 1e-12
    assert prox_errors(opt.prox, name, X, W) <= 1e-12
    np.testing.assert_array_equal(opt.prox("weighted_" + name, X, W), opt.prox(name, X, W))
    assert opt.penalty("weighted_" + name, X, W) == pytest.approx(float(np.sum(W * R[name](X))))


@cap("UTL-09", "PR-24")
def test_mutation_wrong_prox_is_detected():
    """Negative control: historical wrong prox forms (TH:a4d454b) fail the minimization check."""
    def bad(name, x, w):
        if name == "l0":
            return x * (np.abs(x) > w)                      # threshold w instead of sqrt(2w)
        if name == "l2":
            return x / (1 + w)                              # factor 1+w instead of 1+2w
        return np.sign(x) * np.maximum(np.abs(x) - 2 * w, 0)
    for name in ("l0", "l1", "l2"):
        assert prox_errors(bad, name, X, W) > 1e-3


def problem():
    rng = np.random.default_rng(5)
    th = rng.standard_normal((60, 4))
    xi = np.array([[1.0, 0, 0.3], [0, -2, 0], [0.05, 0, 1], [0, 0.5, 0]])
    return th, th @ xi + 0.01 * rng.standard_normal((60, 3))


WREF = (np.array([[0.0, 1, 2, 3], [1, 1, 1, 1], [3, 2, 1, 0.0]]) * 0.01).T    # (P, D)
# PySINDy 2.1.0 SR3(reg_weight_lam=WREF.T, regularizer=name, max_iter=100) on problem(): coef_.T
REF = {"weighted_l0": [[1.0009624880095267, 0.0, 0.29967349307821495],
                       [-0.0, -2.000684773046664, -0.0], [0.0, -0.0, 0.9989294820639455],
                       [0.0, 0.5013031213313089, 0.0005078971312621464]],
       "weighted_l1": [[1.0009579435435272, 0.0, 0.2690060751097605],
                       [-0.0, -1.9905725314826286, -0.0],
                       [0.02726659454847963, -0.0, 0.9887746698685925],
                       [0.0, 0.49112709687064526, 0.0007041624389428736]],
       "weighted_l2": [[1.0009484327086726, 0.0022806575722717636, 0.2823575044410245],
                       [-0.0009639802248376859, -1.960905151437623, -0.00021331497713971887],
                       [0.04572649833088163, -0.0020612885273094497, 0.9790388516615885],
                       [0.001147535566586593, 0.4914126372745897, 0.000635287477591269]]}


@cap("OPT-13")
@pytest.mark.parametrize("name", sorted(REF))
def test_matches_pysindy_weighted_sr3(name):
    th, y = problem()
    r = sindy.SR3(lam=1.0, regularizer=name, weights=WREF, max_iter=100).fit(th, y)
    np.testing.assert_allclose(r.coef, REF[name], atol=1e-13)
    np.testing.assert_array_equal(r.support, np.asarray(REF[name]) != 0)


@cap("OPT-13", "OPT-12")
@pytest.mark.parametrize("name", ["l0", "l1", "l2"])
def test_uniform_weights_equal_unweighted(name):
    th, y = problem()
    a = sindy.SR3(lam=0.02, regularizer=name).fit(th, y)
    b = sindy.SR3(lam=0.02, regularizer="weighted_" + name, weights=np.ones((4, 3))).fit(th, y)
    np.testing.assert_array_equal(a.coef, b.coef)
    assert a.status.objective == b.status.objective


@cap("OPT-13")
def test_zero_weight_term_is_never_thresholded():
    th, y = problem()
    w = np.ones((4, 3))
    w[2] = 0.0                                   # term 2 (true 0.05 in target 0) unpenalized
    r = sindy.SR3(lam=sindy.SR3.l0_weight(0.3), regularizer="weighted_l0", weights=w,
                  max_iter=200).fit(th, y)
    assert r.support[2].all()
    plain = sindy.SR3(lam=sindy.SR3.l0_weight(0.3), max_iter=200).fit(th, y)
    assert not plain.support[2, 0]
    # per-coefficient thresholds from l0_weight (array) reproduce the same model
    thr = np.where(w > 0, 0.3, 0.0)
    r2 = sindy.SR3(lam=1.0, regularizer="weighted_l0", weights=sindy.SR3.l0_weight(thr),
                   max_iter=200).fit(th, y)
    np.testing.assert_allclose(r2.coef, r.coef, atol=1e-14)


@cap("OPT-13", "C7")
def test_weight_checks():
    th, y = problem()
    with pytest.raises(NotImplementedError, match="needs per-coefficient weights.*OPT-13"):
        sindy.SR3(regularizer="weighted_l1")
    with pytest.raises(ValueError, match="needs a weighted regularizer"):
        sindy.SR3(regularizer="l1", weights=np.ones((4, 3)))
    with pytest.raises(ValueError, match="non-negative"):
        sindy.SR3(regularizer="weighted_l1", weights=-np.ones((4, 3)))
    with pytest.raises(ValueError, match="non-negative"):
        sindy.SR3(regularizer="weighted_l1", weights=np.ones(4))
    with pytest.raises(ValueError, match=r"coefficient shape \(P, D\) = \(4, 3\)"):
        sindy.SR3(regularizer="weighted_l1", weights=np.ones((3, 4))).fit(th, y)
    w = np.ones((4, 3))
    o = sindy.SR3(regularizer="weighted_l1", weights=w)
    w[0, 0] = 9.0
    assert o.weights[0, 0] == 1.0                            # a copy
    assert opt.from_params(o.params()).params() == o.params()
    assert "weights" not in sindy.SR3().params()             # unweighted documents unchanged


@cap("OPT-13", "MOD-01")
def test_weighted_sr3_in_model_with_normalization():
    t = np.arange(0, 10, 0.01)
    x = np.c_[np.exp(-0.1 * t) * np.cos(2 * t), -np.exp(-0.1 * t) * np.sin(2 * t)]
    w = np.ones((6, 2))
    w[0] = 0.0                                            # constant term unpenalized
    o = sindy.SR3(lam=0.05, regularizer="weighted_l0", weights=w, normalize_columns=True,
                  max_iter=200)
    m = sindy.SINDy(sindy.Polynomial(2), o).fit(x, dt=0.01)
    assert m.coefficients().shape == (6, 2)
    assert m.coefficients()[2, 0] == pytest.approx(2.0, rel=1e-2)       # x' = -0.1 x + 2 y
    with pytest.raises(ValueError, match="coefficient shape"):
        sindy.SINDy(sindy.Polynomial(3), o).fit(x, dt=0.01)
