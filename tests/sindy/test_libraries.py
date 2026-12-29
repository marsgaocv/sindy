"""Libraries: term order (CONTRACTS C2 order-parity test), names, evaluation, composition."""
import numpy as np
import pytest

import sindy
from sindy.libraries import Concat, n_poly_terms, poly_exponents

cap = pytest.mark.cap

# PySINDy 2.1.0 / scikit-learn order for 2 inputs, degree 3 (copied from
# PolynomialLibrary(degree=3).fit(np.ones((1, 2))).get_feature_names()).
UPSTREAM_D2_DEG3 = ["1", "x0", "x1", "x0^2", "x0 x1", "x1^2", "x0^3", "x0^2 x1", "x0 x1^2", "x1^3"]


@cap("LIB-07", "LIB-16", "PR-07", "C2")
def test_polynomial_order_matches_upstream():
    assert sindy.Polynomial(3).names(["x0", "x1"]) == UPSTREAM_D2_DEG3


@cap("LIB-07", "LIB-11", "C2", "C4")
def test_polynomial_columns_match_exponents():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((50, 3))
    lib = sindy.Polynomial(3)
    theta = lib.transform(x)
    e = lib.exponents(3)
    np.testing.assert_allclose(theta, np.prod(x[:, None, :] ** e[None], axis=2), rtol=1e-13)
    assert lib.terms(3) == [tuple(r) for r in e]


@cap("LIB-08")
def test_polynomial_variants():
    names = ["a", "b"]
    assert sindy.Polynomial(2, interaction_only=True).names(names) == ["1", "a", "b", "a b"]
    assert sindy.Polynomial(3, include_interaction=False, include_bias=False).names(names) == \
        ["a", "b", "a^2", "b^2", "a^3", "b^3"]
    with pytest.raises(ValueError):
        sindy.Polynomial(2, interaction_only=True, include_interaction=False)
    with pytest.raises(ValueError, match="empty"):
        sindy.Polynomial(0, include_bias=False)


@cap("LIB-12")
@pytest.mark.parametrize("d", [1, 2, 3, 5])
@pytest.mark.parametrize("deg", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("flags", [(True, False, True), (False, False, True), (True, True, True),
                                   (False, True, True), (True, False, False), (False, False, False)])
def test_n_poly_terms(d, deg, flags):
    bias, inter_only, inter = flags
    if deg == 0 and not bias:
        return
    assert n_poly_terms(d, deg, bias, inter_only, inter) == \
        len(poly_exponents(d, deg, bias, inter_only, inter))


@cap("LIB-14", "LIB-16")
def test_fourier_order_names_values():
    lib = sindy.Fourier(n_frequencies=2)
    assert lib.names(["x0", "x1"]) == ["sin(1 x0)", "cos(1 x0)", "sin(1 x1)", "cos(1 x1)",
                                        "sin(2 x0)", "cos(2 x0)", "sin(2 x1)", "cos(2 x1)"]
    x = np.array([[0.3, -1.2]])
    np.testing.assert_allclose(lib.transform(x)[0, 4:6], [np.sin(0.6), np.cos(0.6)])
    assert sindy.Fourier(1, include_cos=False).names(["x"]) == ["sin(1 x)"]


@cap("LIB-15")
def test_custom_library_arity_names_and_ufunc():
    """Default arguments do not count toward arity, ufuncs work (upstream LD-C17)."""
    def scaled(a, k=2.0):
        return k * a
    lib = sindy.Custom([scaled, np.multiply, np.exp],
                       names=[lambda a: f"2{a}", "{}*{}", lambda a: f"exp({a})"])
    assert lib.arities == (1, 2, 1)
    assert lib.names(["x", "y"]) == ["2x", "2y", "x*y", "exp(x)", "exp(y)"]
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(lib.transform(x), [[2, 4, 2, np.e, np.e ** 2],
                                                  [6, 8, 12, np.e ** 3, np.e ** 4]])
    assert sindy.Custom([lambda a, b: a * b], interaction_only=False).names(["x", "y"]) == \
        ["f0(x,x)", "f0(x,y)", "f0(y,y)"]


@cap("LIB-03", "PR-14")
def test_concat_and_column_subsets():
    lib = sindy.Polynomial(2) + sindy.Fourier(1) + sindy.Custom([np.tanh])
    assert isinstance(lib, Concat) and len(lib.libraries) == 3
    x = np.random.default_rng(2).standard_normal((20, 2))
    full = lib.transform(x)
    assert full.shape == (20, 6 + 4 + 2) == (20, len(lib.terms(2))) == (20, len(lib.names(["a", "b"])))
    cols = [0, 7, 11, 3]
    np.testing.assert_array_equal(lib.transform(x, cols), full[:, cols])


@cap("MOD-11", "LIB-01", "C4")
def test_function_library_duck_typed():
    lib = sindy.libraries.FunctionLibrary(lambda x: np.column_stack([x[:, 0], x[:, 0] * x[:, 1]]), ("x", "xy"))
    x = np.ones((5, 2))
    assert lib.transform(x).shape == (5, 2) and lib.names(["a", "b"]) == ["x", "xy"]
    m = sindy.SINDy(library=lib).fit(np.random.default_rng(0).standard_normal((30, 2)), dt=0.1)
    assert m.term_names == ["x", "xy"]


@cap("LIB-07", "C6")
def test_integer_input_promoted_to_float():
    """Integer in → integer out upstream (LD-C21); here always float64."""
    out = sindy.Polynomial(2).transform(np.array([[1, 2], [3, 4]]))
    assert out.dtype == np.float64
