"""Contract clauses of CONTRACTS-v0.4 that had no enforcing test before the M7 freeze
(docs/contracts/CONTRACT_TESTS.md lists every clause and its tests)."""
import ast
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

import sindy

cap = pytest.mark.cap
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "sindy"


def _t_and_t2():
    t = np.linspace(0, 1, 201)
    return t, np.stack([t, t ** 2], 1)


@cap("C2", "LIB-07")
def test_c2_intercept_is_the_constant_library_column():
    """x0' = 1, x1' = 2 x0: the constant is a coefficient on the "1" term; no separate intercept."""
    t, x = _t_and_t2()
    m = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.1)).fit(x, dt=t[1] - t[0])
    assert m.term_names[0] == "1" and m.terms[0] == (0, 0)
    assert m.coefficients().shape == (len(m.terms), 2)                     # P x D
    np.testing.assert_allclose(m.coefficients()[0], [1.0, 0.0], atol=1e-8)
    np.testing.assert_allclose(m.coefficients()[1], [0.0, 2.0], atol=1e-8)
    assert not [a for a in dir(m) if "intercept" in a.lower()]
    m0 = sindy.SINDy(sindy.Polynomial(2, include_bias=False),
                     sindy.STLSQ(threshold=0.1)).fit(x, dt=t[1] - t[0])
    assert "1" not in m0.term_names and m0.coefficients().shape == (5, 2)


@cap("C2", "LIB-07")
def test_c2_terms_are_canonical_and_names_are_derived_from_them():
    lib = sindy.Polynomial(3)
    terms = lib.terms(2)
    assert all(isinstance(e, tuple) and len(e) == 2 and all(isinstance(k, int) for k in e)
               for e in terms)
    assert terms == sorted(terms, key=lambda e: (sum(e), [-k for k in e]))  # graded lexicographic
    names = lib.names(["a", "b"])
    for e, n in zip(terms, names):
        expect = " ".join(v if k == 1 else f"{v}^{k}" for v, k in zip("ab", e) if k) or "1"
        assert n == expect
    assert lib.names(["p", "q"])[1:3] == ["p", "q"]                     # renaming changes names only
    assert lib.terms(2) == terms


@cap("C5", "OPT-08")
def test_c5_stlsq_stops_when_the_support_is_unchanged():
    rng = np.random.default_rng(0)
    theta = rng.standard_normal((200, 6))
    xi = np.zeros((6, 2)); xi[1, 0], xi[4, 1] = 2.0, -1.5
    r = sindy.STLSQ(threshold=0.1, max_iter=50).fit(theta, theta @ xi)
    assert r.status.state == "converged" and r.status.ok
    assert r.status.iterations < 50
    np.testing.assert_array_equal(r.support, xi != 0)


@cap("C9", "PR-22")
def test_c9_declared_runtime_dependencies_are_numpy_and_scipy_only():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    deps = sorted(re.split(r"[<>=!~ \[]", d, maxsplit=1)[0].lower() for d in meta["dependencies"])
    assert deps == ["numpy", "scipy"], meta["dependencies"]
    spec = dict(re.match(r"([a-z]+)(.*)", d).groups() for d in meta["dependencies"])
    assert spec["numpy"].startswith(">=2") and spec["scipy"].startswith(">=1.1")


_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@cap("C9")
def test_c9_package_never_sets_blas_threads():
    """C9: "the package does not set BLAS thread counts; benchmarks pin them explicitly"."""
    for f in sorted(SRC.rglob("*.py")):
        src = f.read_text()
        assert not any(v in src for v in _THREAD_VARS), f
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                assert not any(m.split(".")[0] in ("threadpoolctl", "mkl") for m in mods), f


@cap("C9")
def test_c9_no_module_imports_an_optional_backend_at_import_time():
    """Static complement of test_import_pulls_no_optional_dependencies: no top-level import of
    a non-dependency anywhere in src/sindy (lazy imports inside functions are allowed)."""
    allowed = {"numpy", "scipy", "sindy", "__future__"}
    import sys
    stdlib = set(sys.stdlib_module_names)
    for f in sorted(SRC.rglob("*.py")):
        tree = ast.parse(f.read_text())
        for node in tree.body:
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                roots = [] if node.level else [(node.module or "").split(".")[0]]
            else:
                continue
            bad = [r for r in roots if r not in allowed and r not in stdlib]
            assert not bad, (f, bad)


@cap("C5", "OPT-08")
def test_c5_near_threshold_coefficients_are_reported_in_diagnostics():
    """A coefficient within 10 % of the threshold is listed in status.near_threshold and in the
    summary; one far from it is not."""
    rng = np.random.default_rng(1)
    theta = rng.standard_normal((400, 4))
    xi = np.zeros((4, 1)); xi[0, 0], xi[2, 0] = 1.0, 0.105
    r = sindy.STLSQ(threshold=0.1, threshold_units="physical", unbias=True).fit(theta, theta @ xi)
    near = {(i, j) for i, j, _ in r.status.near_threshold}
    assert (2, 0) in near and (0, 0) not in near
    assert r.support[2, 0]
