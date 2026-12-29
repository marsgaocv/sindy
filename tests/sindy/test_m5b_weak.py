"""M5b: weak-form library (PDE-08/09/11, PDE-M1/M2). Weak integrals against Gauss-Legendre
integrals of the analytic integrands, refinement, window placement and isolation."""
import numpy as np
import pytest

import sindy
from sindy.pde import Grid
from sindy.weak import WeakPDELibrary, axis_vector, bump, bump_integral

cap = pytest.mark.cap


def manufactured(nx=64, nt=81, L=2 * np.pi, T=2.0):
    """u = e^{-t/2} sin x + 0.3 cos(2x + t) with analytic u_t, u_x, u_xx (periodic in x)."""
    def u(t, x):
        return np.exp(-0.5 * t) * np.sin(x) + 0.3 * np.cos(2 * x + t)

    def ut(t, x):
        return -0.5 * np.exp(-0.5 * t) * np.sin(x) - 0.3 * np.sin(2 * x + t)

    def ux(t, x):
        return np.exp(-0.5 * t) * np.cos(x) - 0.6 * np.sin(2 * x + t)

    def uxx(t, x):
        return -np.exp(-0.5 * t) * np.sin(x) - 1.2 * np.cos(2 * x + t)
    x = np.arange(nx) * L / nx
    t = np.linspace(0, T, nt)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    return Grid(x, periodic=True), t, u(tt, xx)[..., None], dict(u=u, ut=ut, ux=ux, uxx=uxx)


def gauss(f, ta, tb, xa, xb, p, n=48):
    """∫∫ f(t, x) ψ(s_t) ψ(s_x) over the window by tensor Gauss-Legendre (reference)."""
    s, w = np.polynomial.legendre.leggauss(n)
    t = (ta + tb) / 2 + (tb - ta) / 2 * s
    x = (xa + xb) / 2 + (xb - xa) / 2 * s
    T, X = np.meshgrid(t, x, indexing="ij")
    W = np.outer(w * bump(s, p) * (tb - ta) / 2, w * bump(s, p) * (xb - xa) / 2)
    return float(np.sum(f(T, X) * W))


# ------------------------------------------------------------------ test functions (PDE-M2)
@cap("PDE-M2")
@pytest.mark.parametrize("p", [1, 2, 4, 7])
def test_bump_closed_forms_and_endpoint_zeros(p):
    s, w = np.polynomial.legendre.leggauss(40)
    assert np.isclose(np.sum(w * bump(s, p)), bump_integral(p), rtol=1e-13)
    # derivative against a centred difference, and zeros of order p at the endpoints
    h = 1e-5
    z = np.linspace(-0.9, 0.9, 7)
    assert np.allclose(bump(z, p, 1), (bump(z + h, p) - bump(z - h, p)) / (2 * h), atol=1e-6)
    for d in range(p):
        assert abs(bump(np.array([1.0]), p, d)[0]) < 1e-12 and abs(bump(np.array([-1.0]), p, d)[0]) < 1e-12
    assert bump(np.array([1.5]), p)[0] == 0.0
    # quadrature vector of the derivative integrates to zero (ψ vanishes at both ends)
    c = np.linspace(2.0, 3.0, 41)
    assert abs(axis_vector(c, p, 1).sum()) < 1e-12


# ------------------------------------------------------------------ weak integrals vs analytic
@cap("PDE-08", "PDE-11")
def test_weak_integrals_match_analytic_integrals():
    g, t, u, f = manufactured()
    lib = WeakPDELibrary(sindy.Polynomial(2, include_bias=False), 2, include_bias=True,
                         n_windows=6, window=(31, 25), p=4, seed=3)
    theta, y, info = lib.weak_rows(u, t, g)
    names = lib.names(["u"], ("x",))
    x = g.coords[0]
    integrands = {"1": lambda T, X: np.ones_like(T), "u": f["u"],
                  "u^2": lambda T, X: f["u"](T, X) ** 2, "u_x": f["ux"], "u_xx": f["uxx"],
                  "u u_x": lambda T, X: f["u"](T, X) * f["ux"](T, X),
                  "u^2 u_x": lambda T, X: f["u"](T, X) ** 2 * f["ux"](T, X),
                  "u u_xx": lambda T, X: f["u"](T, X) * f["uxx"](T, X)}
    # trapezoid on 31 x 25 window points: ~1e-6 to 1e-4 depending on the derivative order moved
    # onto phi (psi^(m) vanishes to order p - m at the ends); "u u_xx" keeps one pointwise
    # second-order FD derivative (u_x), hence the looser bound
    tol = {"u u_xx": 3e-3}
    for k, ((t0, t1), (x0, x1)) in enumerate(info["windows"]):
        box = (t[t0], t[t1 - 1], x[x0], x[x1 - 1])
        ref_y = gauss(f["ut"], *box, lib.p)
        assert abs(y[k, 0] - ref_y) < 1e-5, (k, y[k, 0], ref_y)
        for name, fn in integrands.items():
            ref = gauss(fn, *box, lib.p)
            got = theta[k, names.index(name)]
            assert abs(got - ref) < tol.get(name, 1e-4), (k, name, got, ref)
    forms = dict(zip(names, info["term_forms"]))
    assert forms["u_xx"] == "weak" and forms["u u_x"] == "conservative"
    assert forms["u u_xx"] == "semi-weak"     # beta = alpha//2 = 1 moved onto (f phi); FD u_x
    assert info["quadrature"].startswith("moment-corrected composite trapezoid") and info["p"] == 4


@cap("PDE-08")
def test_weak_integral_converges_under_refinement():
    errs = []
    for n in (21, 41, 81):
        g, t, u, f = manufactured(nx=n * 2, nt=n)
        # the same physical window at every resolution (a fixed fraction of the axes)
        lib = WeakPDELibrary(sindy.Polynomial(1, include_bias=False), 2, n_windows=1,
                             window=((n - 1) // 2 + 1, n + 1), p=4, seed=0)
        th, y, info = lib.weak_rows(u, t, g)
        (t0, t1), (x0, x1) = info["windows"][0]
        ref = gauss(f["uxx"], t[t0], t[t1 - 1], g.coords[0][x0], g.coords[0][x1 - 1], 4)
        errs.append(abs(th[0, lib.names(["u"], "x").index("u_xx")] - ref))
    r = -np.diff(np.log2(errs))
    assert r[-1] > 3.5, (errs, r)


@cap("PDE-08", "PDE-09")
def test_weak_rows_satisfy_the_pde_for_an_exact_solution():
    from test_m5b_libraries import advdiff
    g, t, u, _ = advdiff(nx=64, nt=81)
    lib = WeakPDELibrary(sindy.Polynomial(2, include_bias=False), 2, n_windows=40,
                         window=(41, 33), p=6)
    th, y, _ = lib.weak_rows(u, t, g)
    names = lib.names(["u"], "x")
    xi = np.zeros(len(names))
    xi[names.index("u_x")], xi[names.index("u_xx")] = -0.7, 0.15
    assert np.max(np.abs(th @ xi - y[:, 0])) < 1e-6 * np.max(np.abs(y))   # quadrature only
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.02, alpha=0.0)).fit(u, dt=t[1] - t[0], grid=g)
    assert set(np.array(m.term_names)[m.support()[:, 0]]) == {"u_x", "u_xx"}
    assert np.allclose(m.coefficients()[[names.index("u_x"), names.index("u_xx")], 0],
                       [-0.7, 0.15], rtol=1e-4)
    # pointwise predictions of a weak model use the strong form of the same terms
    assert m.predict_derivative(u).shape == u.shape and m.field_info["form"] == "weak"


# ------------------------------------------------------------------ windows and isolation
@cap("PDE-08", "PDE-M1")
def test_windows_are_seeded_inside_the_trajectory_and_reported():
    lib = WeakPDELibrary(n_windows=50, window=(9, 11), seed=5)
    w = lib.windows((30, 40))
    assert len(w) == 50 and w == lib.windows((30, 40))
    assert w != WeakPDELibrary(n_windows=50, window=(9, 11), seed=6).windows((30, 40))
    for (t0, t1), (x0, x1) in w:
        assert 0 <= t0 and t1 <= 30 and t1 - t0 == 9 and 0 <= x0 and x1 <= 40 and x1 - x0 == 11
    assert WeakPDELibrary(p=4).window_sizes((101, 256)) == (11, 27)
    with pytest.raises(ValueError, match="between 2p\\+1 = 9 and"):
        WeakPDELibrary(window=(50, 5)).windows((30, 40))
    with pytest.raises(ValueError, match="one per axis"):
        WeakPDELibrary(window=(5, 5, 5)).windows((30, 40))


@cap("PDE-08", "PDE-11")
def test_p_must_cover_integrated_derivative_orders():
    g, t, u, _ = manufactured(nx=32, nt=21)
    with pytest.raises(ValueError, match="p=2 is below the derivative order 3"):
        WeakPDELibrary(derivative_order=3, p=2, window=9).weak_rows(u, t, g)
    with pytest.raises(ValueError, match="p must be a positive"):
        WeakPDELibrary(p=0)


@cap("PDE-08", "PR-04", "C3")
def test_windows_never_cross_trajectory_boundaries():
    """Rows of a batch are the rows of each trajectory alone: changing trajectory 1 cannot
    change the rows of trajectory 0 (windows are formed within each trajectory)."""
    g, t, u, _ = manufactured(nx=32, nt=41)
    lib = WeakPDELibrary(sindy.Polynomial(2, include_bias=False), 1, n_windows=30, window=(15, 9))
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.0, alpha=0.0))
    a = m.fit([u, 2 * u + 1], dt=t[1] - t[0], grid=g, mode="independent").coefficients()[0]
    b = m.fit([u, np.cos(u) * 5], dt=t[1] - t[0], grid=g, mode="independent").coefficients()[0]
    solo = m.fit(u, dt=t[1] - t[0], grid=g).coefficients()
    assert np.array_equal(a, b) and np.array_equal(a, solo)
    for win in m.field_info["weak"][0]["windows"]:
        assert 0 <= win[0][0] < win[0][1] <= u.shape[0]
    # a concatenated pseudo-trajectory would have windows spanning both: the model never
    # concatenates, the rows per trajectory are reported separately
    assert m.field_info["n_rows"] == [30]


@cap("PDE-09", "PDE-03")
def test_weak_custom_multiindices_and_spatial_method():
    from test_m5b_libraries import advdiff
    g, t, u, _ = advdiff(nx=64, nt=81)
    lib = WeakPDELibrary(sindy.Polynomial(1, include_bias=False), multiindices=[(1,), (2,)],
                         n_windows=40, window=(41, 33), p=4, method="spectral")
    assert lib.names(["u"], "x") == ["u", "u_x", "u_xx", "u u_x", "u u_xx"]
    assert lib.terms(1, 1) == lib.strong.terms(1, 1) and lib.strong.method == "spectral"
    m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.02, alpha=0.0)).fit(u, dt=t[1] - t[0], grid=g)
    assert np.allclose(m.coefficients()[[1, 2], 0], [-0.7, 0.15], rtol=5e-4)   # p=4 quadrature
    assert m.field_info["weak"][0]["term_forms"] == ["weak", "weak", "weak", "conservative",
                                                     "semi-weak"]


@cap("PDE-01", "PDE-08")
def test_pde_example_runs():
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run([sys.executable, str(root / "examples" / "pde_burgers.py")],
                       capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONPATH": str(root / "src")})
    assert r.returncode == 0 and "PDE EXAMPLE OK" in r.stdout, r.stderr[-2000:]
