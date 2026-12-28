"""M5a: the batched certified STLSQ path equals the scalar M4 loop (research/m5/M5A_PROTOCOL.md).

Per-iteration traces (support, raw coefficients, rank, n_columns, cond, solve path), final
results, statuses, warnings and predictions are compared bitwise on every case class
(well-conditioned, nearly singular, exactly rank-deficient, mixed), optimizer variants,
shared_support, the D-0011 adversarial blocks, threshold-boundary cases and permutations.
Failure isolation, the ragged fallback, mutation checks of each D-0016 safeguard and the
NumPy/SciPy-only dependency rule are tested as well. The case generators and comparators are
those of the benchmark adapter (sindy-bench/adapters/m5a_batched.py).
"""
import ast
import importlib.util
import inspect
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import sindy
from sindy import optimizers as O

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("m5a_batched",
                                               ROOT / "sindy-bench/adapters/m5a_batched.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

cap = pytest.mark.cap
T, DT = 300, 0.002


@pytest.fixture(autouse=True)
def _restore():
    old = O._BATCHED, O._TRACE, O._solve_stacked
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    O._BATCHED, O._TRACE, O._solve_stacked = old


def data(cls, B=12, seed=0):
    return A.batch(cls, B, T, DT, seed)[0]


# ------------------------------------------------------------------ equivalence
@cap("PR-01")
@pytest.mark.parametrize("cls", A.CLASSES)
@pytest.mark.parametrize("variant", ["default", "normalize", "normalize_physical", "unbias_false",
                                     "alpha0", "threshold0", "max_iter2", "sample_weight"])
def test_batched_fit_equals_loop_per_iteration(cls, variant):
    kw, mode, weighted = A.variants({"optimizer": {"threshold": 0.1, "alpha": 0.05,
                                                   "max_iter": 20}})[variant]
    X = data(cls)
    sw = [np.random.default_rng(i).uniform(0.5, 2, T) for i in range(len(X))] if weighted else None
    summ, mis = A.compare_fit(O.STLSQ(**kw), X, DT, mode, sw)
    assert mis == []
    assert summ["stacked_calls_batched"] > 0 and summ["stacked_calls_loop"] == 0
    assert summ["trace_records"] > len(X)


def test_case_classes_cover_both_paths_and_rank_deficiency():
    by = {c: A.compare_fit(O.STLSQ(), data(c), DT)[0] for c in A.CLASSES}
    assert by["wc"]["n_chol_records"] > 0 and by["wc"]["rank_deficient_members"] == 0
    assert by["rd"]["rank_deficient_members"] == 12 and by["rd"]["n_chol_records"] == 0
    assert by["ns"]["rank_deficient_members"] > 0
    mx = by["mx"]
    assert mx["n_chol_records"] > 0 and mx["n_svd_records"] > 0 and mx["rank_deficient_members"] > 0


@cap("PR-02")
@pytest.mark.parametrize("cls", A.CLASSES)
@pytest.mark.parametrize("units", ["normalized", "physical"])
def test_shared_support_group_selection_identical(cls, units):
    opt = O.STLSQ(normalize_columns=units == "physical", threshold_units=units)
    summ, mis = A.compare_fit(opt, data(cls), DT, "shared_support")
    assert mis == []                       # includes status.group (support, weak_members)
    assert summ["stacked_calls_batched"] > 0


@pytest.mark.parametrize("cls", A.CLASSES)
def test_permutation_equivariance(cls):
    X = data(cls, B=10, seed=3)
    ths, ys = A.design(X, DT)
    perm = np.random.default_rng(1).permutation(len(X))
    O._BATCHED = True
    opt = O.STLSQ()
    rb = opt._fit_batch(ths, ys)
    rp = opt._fit_batch([ths[i] for i in perm], [ys[i] for i in perm])
    O._BATCHED = False
    rl = [opt.fit(t, y) for t, y in zip(ths, ys)]
    assert A.diff_results([rb[i] for i in perm], rp) == []
    assert A.diff_results(rl, rb) == []


def test_d0011_adversarial_blocks_equal():
    mod = A.d0011()
    specs = [s for s in mod.specs() if s[0] not in ("F7", "F12")]   # N <= 1e4 here; all in the bench
    st, mis = A.compare_blocks(A.block_groups(specs, mod))
    assert mis == []
    assert st["chol"] > 100 and st["svd"] > 1000 and st["groups"] < st["blocks"]


def test_d0011_fits_equal():
    mod = A.d0011()
    specs = [s for s in mod.specs() if s[0] in ("F1", "F3", "F10")]
    for label, opt, ths, ys in A.adv_fit_groups(mod, specs, with_e2e=False):
        assert A.compare_opt(opt, ths, ys)[1] == [], label


@pytest.mark.parametrize("select", ["smallest", "largest"])
def test_threshold_boundary(select):
    ths, ys, ach = A.tb_case(B=14, T=T, select=select)
    if select == "largest":
        assert sum(abs(a["ulps_from_tau"]) <= 4 for a in ach) >= 7
        assert any(a["ulps_from_tau"] == 0 for a in ach)
    for unbias in (True, False):
        assert A.compare_opt(O.STLSQ(threshold=0.1, unbias=unbias), ths, ys)[1] == []


# ------------------------------------------------------------------ isolation and fallbacks
def test_failure_isolation_errors_match_loop():
    X = data("wc", B=6)
    ths, ys = A.design(X, DT)
    bad = list(ths)
    bad[3] = bad[3].copy()
    bad[3][5, 2] = np.inf
    zero = list(ths)
    zero[1] = zero[1].copy()
    zero[1][:, 4] = 0.0
    both = list(zero)
    both[3] = bad[3]
    for opt, thetas in ((O.STLSQ(), bad), (O.STLSQ(normalize_columns=True), zero),
                        (O.STLSQ(normalize_columns=True), both)):
        msgs = []
        for flag in (False, True):
            O._BATCHED = flag
            with pytest.raises(ValueError) as e:
                opt._fit_batch(thetas, ys) if flag else [opt.fit(t, y) for t, y in zip(thetas, ys)]
            msgs.append(str(e.value))
        assert msgs[0] == msgs[1]
    # through the model: non-finite states raise the same error
    Xn = X.copy()
    Xn[2, 7, 0] = np.nan
    msgs = []
    for flag in (False, True):
        O._BATCHED = flag
        with pytest.raises(ValueError) as e:
            A.model(O.STLSQ()).fit(list(Xn), dt=DT, mode="independent")
        msgs.append(str(e.value))
    assert msgs[0] == msgs[1]


def test_failing_members_reported_per_member():
    X = data("mx", B=12)
    ths, ys = A.design(X, DT)
    O._BATCHED = True
    res = O.STLSQ(max_iter=2)._fit_batch(ths, ys)
    O._BATCHED = False
    ref = [O.STLSQ(max_iter=2).fit(t, y) for t, y in zip(ths, ys)]
    assert A.diff_results(ref, res) == []
    states = {r.status.state for r in res}
    assert states == {"converged", "max_iter"}
    rd = [r.status.rank_deficient for r in res]
    assert any(rd) and not all(rd)
    # a member's data cannot influence another member
    X2 = X.copy()
    X2[4] = X2[4] * 3 + 1
    O._BATCHED = True
    m1 = A.model(O.STLSQ()).fit(list(X), dt=DT, mode="independent")
    m2 = A.model(O.STLSQ()).fit(list(X2), dt=DT, mode="independent")
    keep = [i for i in range(12) if i != 4]
    np.testing.assert_array_equal(m1.coefficients[keep], m2.coefficients[keep])
    assert [s.as_dict() for i, s in enumerate(m1.status.solvers) if i != 4] == \
        [s.as_dict() for i, s in enumerate(m2.status.solvers) if i != 4]


def test_convergence_warnings_match_loop():
    X = data("mx", B=9)
    got = []
    for flag in (False, True):
        O._BATCHED = flag
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            A.model(O.STLSQ(max_iter=1)).fit(list(X), dt=DT, mode="independent")
        got.append([str(x.message) for x in w if issubclass(x.category, O.ConvergenceWarning)])
    assert got[0] == got[1] and len(got[0]) > 0


def test_ragged_and_single_keep_the_loop():
    X = data("wc", B=4)
    xs = [X[0], X[1][:250], X[2], X[3][:200]]
    calls = []
    O._BATCHED = True
    O._solve_stacked = lambda *a, **k: calls.append(1)
    m = A.model(O.STLSQ()).fit(xs, dt=DT, mode="independent")
    A.model(O.STLSQ()).fit(X[0], dt=DT)
    A.model(O.STLSQ()).fit([X[0]], dt=DT, mode="independent")
    assert calls == []
    O._BATCHED = False
    ref = A.model(O.STLSQ()).fit(xs, dt=DT, mode="independent")
    for a, b in zip(m.coefficients, ref.coefficients):
        np.testing.assert_array_equal(a, b)


def test_default_dispatch():
    """The default follows the M5a promotion decision (results/reports/m5a_batched.md)."""
    assert O._BATCHED is False


# ------------------------------------------------------------------ mutation checks
MUTATIONS = {
    "no_gate_margin": ("lo, hi = lam[:, 0] - e, lam[:, -1] + e", "lo, hi = lam[:, 0], lam[:, -1]"),
    "no_refinement": ("x = x + dpotrs(", "x = x + 0 * dpotrs("),
    "group_not_member_fallback": ("if chol[t]:", "if chol.any():"),
    "regularized_cond": ("float(np.sqrt(lam[t, -1] / lam[t, 0]))",
                         "float((lam[t, -1] + alpha) / (lam[t, 0] + alpha))"),
}


def _mutant(name):
    old, new = MUTATIONS[name]
    src = inspect.getsource(O._solve_stacked)
    assert src.count(old) == 1, name
    ns = dict(vars(O))
    exec(src.replace(old, new), ns)
    return ns["_solve_stacked"]


@pytest.mark.parametrize("name", list(MUTATIONS))
def test_mutation_is_detected(name):
    """Disabling one D-0016 safeguard in the batched path only must make the equivalence fail."""
    mutant = _mutant(name)
    mod = A.d0011()
    specs = [s for s in mod.specs() if s[0] in ("F1", "F3", "F11")]
    groups = A.block_groups(specs, mod)
    assert A.compare_blocks(groups)[1] == []               # the real code passes

    def detected(check):
        try:
            return bool(check())
        except np.linalg.LinAlgError:                      # the loop never raises here
            return True
    O._solve_stacked = mutant
    assert detected(lambda: A.compare_blocks(groups, solver=mutant)[1]) or \
        detected(lambda: A.compare_fit(O.STLSQ(), data("mx"), DT)[1]), name


# ------------------------------------------------------------------ dependencies
def test_package_stays_numpy_scipy_only():
    code = ("import sys, warnings; warnings.simplefilter('ignore'); import numpy as np, sindy; "
            "from sindy import optimizers as O; O._BATCHED = True; "
            "x = np.random.default_rng(0).standard_normal((4, 200, 2)).cumsum(1); "
            "sindy.SINDy().fit(list(x), dt=0.01, mode='independent'); "
            "bad = [m for m in ('torch', 'sklearn', 'pysindy', 'jax', 'cvxpy') if m in sys.modules]; "
            "print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin"})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
    allowed = {"numpy", "scipy", "sindy", "__future__"} | set(sys.stdlib_module_names)
    for f in (ROOT / "src/sindy").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
            for n in names:
                assert n.split(".")[0] in allowed, (f.name, n)
