"""Coefficient lookup by name: model.coefficient(equation, term) and
model.coefficients(as_dict=True) for ODE, discrete, multi-trajectory, delay and PDE models."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import sindy


def lorenz(n=2000, dt=0.002):
    f = lambda _, s: [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]]
    t = dt * np.arange(n)
    return t, solve_ivp(f, (0, t[-1]), [-8, 8, 27], t_eval=t, rtol=1e-12, atol=1e-12).y.T


@pytest.fixture(scope="module")
def lz():
    t, x = lorenz()
    return t, x, sindy.fit(x, t, state_names=["x", "y", "z"])


def test_lookup_matches_the_coefficient_matrix(lz):
    _, _, m = lz
    c = m.coefficients()
    for j, e in enumerate(m.state_names):
        for i, n in enumerate(m.term_names):
            assert m.coefficient(e, n) == c[i, j]
    assert m.coefficient("y", "x z") == pytest.approx(-1.0, abs=1e-3)
    assert m.coefficient("y'", "x z") == m.coefficient("y", "x z")     # printed left-hand side
    assert m.coefficient("y", " x   z ") == m.coefficient("y", "x z")  # whitespace-normalized
    assert m.coefficient("x", "z") == 0.0                                # not selected
    assert isinstance(m.coefficient("x", "x"), float)


def test_as_dict_has_the_nonzero_terms_and_default_is_unchanged(lz):
    _, _, m = lz
    d = m.coefficients(as_dict=True)
    assert list(d) == ["x", "y", "z"]
    c = m.coefficients()
    assert sum(len(v) for v in d.values()) == int(np.count_nonzero(c))
    assert set(d["y"]) == {"x", "y", "x z"}
    assert d["z"]["x y"] == m.coefficient("z", "x y")
    assert isinstance(m.coefficients(), np.ndarray)
    assert np.array_equal(m.coefficients(), m._fit["coef"])
    assert m.coefficients() is not m._fit["coef"]


def test_unknown_names_list_the_valid_ones(lz):
    _, _, m = lz
    with pytest.raises(ValueError, match=r"unknown equation 'w'; valid equations: \['x', 'y'"):
        m.coefficient("w", "x")
    with pytest.raises(ValueError, match=r"unknown term 'x\*z'; valid terms: \['1', 'x'"):
        m.coefficient("y", "x*z")
    with pytest.raises(TypeError, match="name"):
        m.coefficient(1, "x")


def test_negative_control_a_wrong_scale_is_detected(lz):
    # the lookup is how a user checks a known coefficient; a model of the wrong scale fails it
    t, x, m = lz
    wrong = sindy.fit(x, t / 2, state_names=["x", "y", "z"])        # time axis halved
    assert abs(m.coefficient("x", "y") - 10) < 0.05
    assert abs(wrong.coefficient("x", "y") - 10) > 5


def test_discrete_model_uses_the_next_state_name():
    x = np.zeros((100, 2))
    x[0] = [1.0, 0.5]
    for k in range(99):
        x[k + 1] = [0.9 * x[k, 0], 0.5 * x[k, 1] + 0.1 * x[k, 0]]
    m = sindy.fit(x, discrete=True, library=sindy.Polynomial(1),
                  optimizer=sindy.STLSQ(threshold=0.01))
    assert m.term_names == ["1", "x0[k]", "x1[k]"]
    assert m.coefficient("x1[k+1]", "x0[k]") == pytest.approx(0.1)
    assert m.coefficient("x1", "x0[k]") == m.coefficient("x1[k+1]", "x0[k]")
    d = m.coefficients(as_dict=True)
    c = m.coefficients()
    assert d == {e: {n: c[i, j] for i, n in enumerate(m.term_names) if c[i, j] != 0}
                 for j, e in enumerate(["x0", "x1"])}
    assert d["x1"] == {"x0[k]": pytest.approx(0.1), "x1[k]": pytest.approx(0.5)}


def test_multi_trajectory_shared_and_per_trajectory():
    t = np.linspace(0, 5, 501)
    a = np.c_[np.exp(-t), np.exp(-2 * t)]
    b = np.c_[2 * np.exp(-3 * t), np.exp(-t)]
    shared = sindy.fit([a, a * 1.5], t, library=sindy.Polynomial(1))
    assert shared.coefficient("x0", "x0") == pytest.approx(-1, abs=1e-3)
    ind = sindy.fit([a, b], t, mode="independent", library=sindy.Polynomial(1))
    with pytest.raises(ValueError, match=r"model\[i\]\.coefficient"):
        ind.coefficient("x0", "x0")
    with pytest.raises(ValueError, match="one coefficient matrix per trajectory"):
        ind.coefficients(as_dict=True)
    assert ind[0].coefficient("x0", "x0") == pytest.approx(-1, abs=1e-3)
    assert ind[1].coefficient("x0", "x0") == pytest.approx(-3, abs=1e-3)
    assert ind[1].coefficients(as_dict=True)["x1"] == {"x1": pytest.approx(-1, abs=1e-3)}
    assert ind.coefficients().shape == (2, 3, 2)


def test_delay_model_lookup():
    t = np.arange(0, 20, 0.05)
    y = np.sin(t)[:, None]
    m = sindy.fit(y, 0.05, lags=2, library=sindy.Polynomial(1),
                  optimizer=sindy.STLSQ(threshold=1e-3))
    # sin satisfies y[k+1] = 2 cos(h) y[k] - y[k-1] exactly
    assert m.coefficient("x0", "x0[k]") == pytest.approx(2 * np.cos(0.05), abs=1e-8)
    assert m.coefficient("x0[k+1]", "x0[k-1]") == pytest.approx(-1, abs=1e-8)
    assert set(m.coefficients(as_dict=True)["x0"]) == {"x0[k]", "x0[k-1]"}
    with pytest.raises(ValueError, match=r"valid terms: \['1', 'x0\[k\]', 'x0\[k-1\]'\]"):
        m.coefficient("x0", "x0[k-2]")


def test_pde_model_lookup():
    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    t = np.arange(0, 2, 0.01)
    u = (np.exp(-0.1 * t)[:, None] * np.sin(x) + np.exp(-0.4 * t)[:, None] * np.cos(2 * x))[..., None]
    m = sindy.fit(u, t, grid=sindy.Grid(x, periodic=True),
                  library=sindy.PDELibrary(method="spectral"),
                  optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-5))
    assert m.coefficient("u", "u_xx") == pytest.approx(0.1, rel=1e-4)
    assert list(m.coefficients(as_dict=True)["u"]) == ["u_xx"]


def test_duplicate_term_names_are_refused():
    lib = sindy.Polynomial(1) + sindy.Polynomial(1, include_bias=False)
    t = np.linspace(0, 1, 101)
    m = sindy.fit(np.c_[np.exp(t)], t, library=lib)
    with pytest.raises(ValueError, match="not unique"):
        m.coefficient("x0", "x0")
    with pytest.raises(ValueError, match="not unique"):
        m.coefficients(as_dict=True)
    assert m.coefficient("x0", "1") == m.coefficients()[0, 0]
