"""Differential framework: classification rules on constructed coefficient sets."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sindy-bench"))
from sindy_bench import differential as D  # noqa: E402

A = {(0, (1, 0)): -0.1, (0, (0, 1)): 2.0, (1, (1, 0)): -2.0}


def test_agree_within_tolerance():
    b = {k: v * (1 + 1e-9) for k, v in A.items()}
    assert D.compare_coefs(A, b, 0.05)["class"] == "agree"


def test_coef_mismatch():
    b = dict(A)
    b[(0, (0, 1))] = 2.01
    r = D.compare_coefs(A, b, 0.05)
    assert r["class"] == "coef_mismatch" and abs(r["max_abs_coef_diff"] - 0.01) < 1e-12


def test_near_threshold_support_difference():
    b = dict(A)
    b[(0, (1, 0))] = 0.0          # |-0.1| vs threshold 0.095: within 10% margin
    assert D.compare_coefs(A, b, 0.095)["class"] == "near_threshold"


def test_far_from_threshold_is_support_mismatch():
    b = dict(A)
    b[(0, (0, 1))] = 0.0          # |2.0| is far from threshold 0.05
    assert D.compare_coefs(A, b, 0.05)["class"] == "support_mismatch"


def test_term_order_and_explicit_zeros_do_not_matter():
    b = dict(reversed(list(A.items())))
    b[(1, (2, 0))] = 0.0
    assert D.compare_coefs(A, b, 0.05)["class"] == "agree"


def test_arrays_nan_aligned_and_shape():
    x = np.array([1.0, np.nan, 3.0])
    assert D.compare_arrays(x, x.copy())["class"] == "agree"
    assert D.compare_arrays(x, np.ones(2))["class"] == "shape_mismatch"
    assert D.compare_arrays(x, x + [0, 0, 1e-3])["class"] == "mismatch"


def test_one_sided_nan_is_mismatch():
    x = np.array([1.0, np.nan])
    assert D.compare_arrays(x, np.array([1.0, 2.0]))["class"] == "mismatch"


def test_array_mismatch_overrides_agree():
    """F-0010: coefficients agree but a forecast differs -> output_mismatch, not agree."""
    coef = D.compare_coefs(A, dict(A), 0.1)
    x = np.zeros((1, 4, 2))
    y = x.copy()
    y[0, 2, 1] = np.nan
    res = D.classify_case(coef, {"deriv_pred": D.compare_arrays(x, x),
                                 "forecast": D.compare_arrays(x, y)})
    assert res["class"] == "output_mismatch" and res["array_mismatches"] == ["forecast"]
    ok = D.classify_case(coef, {"forecast": D.compare_arrays(x, x)})
    assert ok["class"] == "agree"


def test_coef_class_takes_precedence():
    b = dict(A)
    b[(0, (0, 1))] = 2.1
    coef = D.compare_coefs(A, b, 0.1)
    x = np.zeros(3)
    res = D.classify_case(coef, {"forecast": D.compare_arrays(x, x + 1)})
    assert res["class"] == "coef_mismatch"


def test_identical_inf_arrays_agree_and_sign_flip_mismatches():
    x = np.array([1.0, np.inf, -np.inf, np.nan])
    assert D.compare_arrays(x, x.copy())["class"] == "agree"
    y = x.copy()
    y[1] = -np.inf
    assert D.compare_arrays(x, y)["class"] == "mismatch"
    z = x.copy()
    z[1] = 1e300
    assert D.compare_arrays(x, z)["class"] == "mismatch"


def test_nan_coefficients():
    a = dict(A)
    a[(0, (0, 1))] = float("nan")
    assert D.compare_coefs(a, dict(a), 0.1)["class"] == "agree"
    assert D.compare_coefs(a, dict(A), 0.1)["class"] == "nan_mismatch"


def test_missing_output_class():
    coef = D.compare_coefs(A, dict(A), 0.1)
    res = D.classify_case(coef, {"forecast": {"class": "missing_output", "present_in": "base"}})
    assert res["class"] == "missing_output"


def test_nan_coefficients_do_not_hide_finite_mismatch():  # review R-4
    a = dict(A)
    a[(0, (0, 1))] = float("nan")
    b = dict(a)
    b[(1, (1, 0))] = -2.0 * (1 + 1e-12)          # tiny difference: still agree
    assert D.compare_coefs(a, b, 0.1)["class"] == "agree"
    c = dict(a)
    c[(1, (1, 0))] = -2.5                        # real difference: reported, not masked
    assert D.compare_coefs(a, c, 0.1)["class"] == "coef_mismatch"
    d = dict(a)
    d[(5, (2, 0))] = 0.0                         # explicit zero == missing term
    assert D.compare_coefs(a, d, 0.1)["class"] == "agree"
    e = dict(A)
    e[(1, (1, 0))] = float("nan")
    r = D.compare_coefs(a, e, 0.1)
    assert r["class"] == "nan_mismatch" and "finite_class" in r
