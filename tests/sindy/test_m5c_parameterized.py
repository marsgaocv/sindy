"""M5c: parameterized libraries (SINDy-CP, LIB-17): term set, order and names as PySINDy 2.1.0
ParameterizedLibrary, parameters passed like controls, recovery of a parameterized Hopf family."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy

cap = pytest.mark.cap

# PySINDy 2.1.0: ParameterizedLibrary(feature_library=PolynomialLibrary(degree=2),
# parameter_library=PolynomialLibrary(degree=1), num_features=2, num_parameters=1)
# .get_feature_names(["x", "y", "mu"])
UPSTREAM_NAMES = ["1 1", "1 x", "1 y", "1 x^2", "1 x y", "1 y^2",
                  "mu 1", "mu x", "mu y", "mu x^2", "mu x y", "mu y^2"]


@cap("LIB-17", "LIB-16")
def test_terms_and_names_match_upstream():
    lib = sindy.libraries.parameterized(sindy.Polynomial(2), sindy.Polynomial(1), 2, 1)
    assert lib.names(["x", "y", "mu"]) == UPSTREAM_NAMES
    z = np.random.default_rng(0).standard_normal((10, 3))
    th = lib.transform(z)
    feat = sindy.Polynomial(2).transform(z[:, :2])
    par = sindy.Polynomial(1).transform(z[:, 2:])
    np.testing.assert_array_equal(th, (par[:, :, None] * feat[:, None, :]).reshape(10, -1))
    assert lib.n_terms(3) == 12 and len(lib.terms(3)) == 12
    np.testing.assert_array_equal(lib.transform(z, [7, 2]), th[:, [7, 2]])
    with pytest.raises(ValueError, match="out of range"):
        lib.transform(z[:, :2])                        # no parameter column
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            sindy.libraries.parameterized(sindy.Polynomial(2), sindy.Polynomial(1), bad, 1)


def hopf(mu, x0, t):
    f = lambda _t, z: [mu * z[0] - z[1] - z[0] * (z[0] ** 2 + z[1] ** 2),
                       z[0] + mu * z[1] - z[1] * (z[0] ** 2 + z[1] ** 2)]
    return solve_ivp(f, (t[0], t[-1]), x0, t_eval=t, rtol=1e-12, atol=1e-12).y.T


@cap("LIB-17", "CTL-01")
def test_sindy_cp_recovers_parameterized_hopf(tmp_path):
    t = np.arange(0, 8, 0.005)
    mus = (-0.2, 0.2, 0.5)
    xs = [hopf(mu, [1.0, 0.5], t) for mu in mus]
    us = [np.full((t.size, 1), mu) for mu in mus]       # the parameter, passed like a control
    lib = sindy.libraries.parameterized(sindy.Polynomial(3), sindy.Polynomial(1), 2, 1)
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(xs, u=us, dt=0.005)
    names = m.term_names
    truth = {("mu x", 0): 1.0, ("1 y", 0): -1.0, ("1 x^3", 0): -1.0, ("1 x y^2", 0): -1.0,
             ("1 x", 1): 1.0, ("mu y", 1): 1.0, ("1 x^2 y", 1): -1.0, ("1 y^3", 1): -1.0}
    names = [n.replace("x0", "x").replace("x1", "y").replace("u0", "mu") for n in names]
    est = {(names[i], j): m.coefficients()[i, j] for i, j in np.argwhere(m.support())}
    assert set(est) == set(truth)
    for k, v in truth.items():
        assert est[k] == pytest.approx(v, abs=2e-3)
    # forecast at an unseen parameter value: the parameter is a constant control
    tt = t[:400]
    f = m._rollout([0.8, 0.0], t=tt, u=lambda _t: np.array([0.35]))
    np.testing.assert_allclose(f.states, hopf(0.35, [0.8, 0.0], tt)[1:], atol=1e-3)
    m2 = sindy.load(sindy.save(m, tmp_path / "cp.json"))
    np.testing.assert_array_equal(m2.coefficients(), m.coefficients())
    assert m2.term_names == m.term_names
