"""Q-08b helper (sindy-bench/sindy_bench/q08b_ridge.py): R1 reproduces sindy.STLSQ bitwise,
alpha = 0 makes R1 and R2 identical, and R2 (ridge alpha*||D^-1 z||^2 on the normalized design)
equals ridge alpha*||c||^2 in original coordinates with thresholds tau/||theta_j||_2."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench"))
import sindy  # noqa: E402
from sindy_bench import systems  # noqa: E402
from sindy_bench.q08b_ridge import (RidgeUnitsSTLSQ, compare_to_reference,  # noqa: E402
                                    orig_coords_reference)


def _design(seed, n=400, p=10, d=3, spread=4.0):
    rng = np.random.default_rng(seed)
    theta = rng.standard_normal((n, p)) * 10.0 ** rng.uniform(-spread / 2, spread / 2, p)
    c = np.where(rng.random((p, d)) < 0.4, rng.standard_normal((p, d)), 0.0)
    y = theta @ c + 1e-2 * rng.standard_normal((n, d)) * np.abs(theta @ c).mean(axis=0)
    return theta, y


def _lorenz():
    data = systems.generate("lorenz", 97, {"noise": 0.01, "n_steps": 1000})
    dt = float(data["t"][1] - data["t"][0])
    ydot, xu = sindy.FiniteDifference(order=2).apply(data["obs_train"][0], dt)
    return sindy.Polynomial(2).transform(xu), ydot


@pytest.mark.parametrize("alpha", [0.0, 1e-6, 1e-2, 0.05, 1.0])
@pytest.mark.parametrize("tau", [0.0, 0.1, 3.0, 30.0])
def test_r1_is_package_stlsq_bitwise(alpha, tau):
    for theta, y in [_design(1), _design(2, spread=7.0), _lorenz()]:
        p = sindy.STLSQ(threshold=tau, alpha=alpha, normalize_columns=True).fit(theta, y)
        h = RidgeUnitsSTLSQ(tau, alpha, 20, "normalized").fit(theta, y)
        assert np.array_equal(p.coef, h.coef) and np.array_equal(p.support, h.support)
        assert p.status.solve_method == h.status.solve_method


@pytest.mark.parametrize("tau", [0.0, 0.5, 5.0])
def test_alpha_zero_r1_equals_r2(tau):
    for theta, y in [_design(3), _lorenz()]:
        a = RidgeUnitsSTLSQ(tau, 0.0, 20, "normalized").fit(theta, y)
        b = RidgeUnitsSTLSQ(tau, 0.0, 20, "original").fit(theta, y)
        assert np.array_equal(a.coef, b.coef)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("lam", [1e-6, 1e-3, 1e-1])
def test_r2_equals_original_coordinate_ridge(seed, lam):
    theta, y = _design(10 + seed, spread=3.0)
    nm = np.linalg.norm(theta, axis=0)
    alpha = lam * float(np.exp(np.mean(np.log(nm ** 2))))
    for tau in (0.0, 0.3, 3.0):
        r = compare_to_reference(theta, y, tau, alpha)
        assert r["support_equal"] and r["coef_rel"] < 1e-8, r


def test_r2_first_iterate_solves_original_ridge_normal_equations():
    theta, y = _design(21, spread=3.0)
    alpha = 7.5
    c = RidgeUnitsSTLSQ(0.0, alpha, 1, "original", unbias=False).fit(theta, y).coef
    lhs = (theta.T @ theta + alpha * np.eye(theta.shape[1])) @ c
    np.testing.assert_allclose(lhs, theta.T @ y, rtol=1e-9, atol=1e-9 * np.abs(theta.T @ y).max())
    ref = orig_coords_reference(theta, y, 0.0, alpha, max_iter=1, unbias=False)[0]
    np.testing.assert_allclose(c, ref, rtol=1e-9, atol=1e-12)


def test_r2_svd_fallback_matches_reference():
    # nearly collinear columns fail the Cholesky certificate and take the augmented-SVD path
    rng = np.random.default_rng(5)
    a = rng.standard_normal((300, 4))
    theta = np.column_stack([a, a[:, 0] + 1e-7 * rng.standard_normal(300)]) * [1, 10, 100, 1, 1]
    y = theta[:, :2] @ np.array([[1.0], [-0.5]])
    nm = np.linalg.norm(theta, axis=0)
    r = RidgeUnitsSTLSQ(0.0, 1e-3 * float(np.exp(np.mean(np.log(nm ** 2)))), 20,
                        "original", unbias=False).fit(theta, y)
    assert "svd" in r.status.solve_method
    ref = orig_coords_reference(theta, y, 0.0, 1e-3 * float(np.exp(np.mean(np.log(nm ** 2)))),
                                unbias=False)[0]
    np.testing.assert_allclose(r.coef, ref, rtol=1e-7, atol=1e-9)


def test_duck_typed_optimizer_in_sindy_pipeline():
    data = systems.generate("lorenz", 97, {"noise": 0.01, "n_steps": 1000})
    dt = float(data["t"][1] - data["t"][0])
    theta, ydot = _lorenz()
    opt = RidgeUnitsSTLSQ(5.0, 1e-4 * float(np.exp(np.mean(np.log(
        np.linalg.norm(theta, axis=0) ** 2)))), 20, "original")
    m = sindy.SINDy(sindy.Polynomial(2), opt, sindy.FiniteDifference(order=2))
    m.fit(data["obs_train"][0], dt=dt)
    np.testing.assert_array_equal(np.asarray(m.coefficients()), opt.fit(theta, ydot).coef)
