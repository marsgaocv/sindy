"""Independent mathematical oracles for M5 paths (PDE fields, weak form, variants).

Same contract as m4_oracles.py: every oracle compares the package against an answer derived
here in closed form, never against the package's own helpers or against PySINDy:
  * exact discrete symbols of centred periodic stencils on Fourier modes
    (e.g. D1 sin(kx) = sin(kh)/h cos(kx) for the 3-point stencil, at every point, boundaries
    included), and the exactness of n-point Fornberg stencils on polynomials of degree < n
    on any spacing;
  * exact derivatives of band-limited trigonometric fields (spectral);
  * analytic polynomial / trigonometric solutions of u_t = -c u_x + nu u_xx with analytic
    derivatives, so the library columns, targets and coefficients are known exactly;
  * weak integrals computed by Gauss-Legendre quadrature (exact for the polynomial integrands
    used) of the analytic integrand on the windows the package reports;
  * least squares, ridge and equality-constrained least squares solved here (numpy lstsq /
    an explicitly assembled KKT system);
  * closed-form proximal operators;
  * exact bag statistics of a trajectory-distinguishable fixture.
Run as
    python -I m5_oracles.py <dir containing the sindy package>
it prints one JSON object {name: {"ok": bool, "value": float, "tol": float, "what": str}}
plus "_package". Used by sindy-bench/tools/negative_controls_m5.py.
"""
from __future__ import annotations

import json
import sys
import traceback
import warnings

import numpy as np

if __name__ == "__main__" and len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
import sindy  # noqa: E402

RESULTS = {}
ORACLES = []


def oracle(tol, what):
    def deco(f):
        def run():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    v = float(f())
                RESULTS[f.__name__] = {"ok": bool(np.isfinite(v) and v <= tol), "value": v,
                                       "tol": tol, "what": what}
            except Exception as e:                      # an exception is a failed oracle
                RESULTS[f.__name__] = {"ok": False, "value": None, "tol": tol, "what": what,
                                       "error": f"{type(e).__name__}: {e}",
                                       "trace": traceback.format_exc(limit=3)}
        run.__name__ = f.__name__
        ORACLES.append(run)
        return run
    return deco


def rel(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


# --------------------------------------------------------------------------- fixtures
L_X = 2 * np.pi * 1.3                      # periodic length (not 2π: the spacing matters)
N_X = 16
H_X = L_X / N_X
X_PER = H_X * np.arange(N_X)
KAPPA = 3 * 2 * np.pi / L_X                 # mode 3
PHASE = 0.4
S16 = np.linspace(0.0, 1.0, 16)
Y_NONU = 2.0 * (S16 + 0.1 * np.sin(np.pi * S16))     # non-uniform, strictly increasing
Z_UNI = 0.5 + 0.37 * np.arange(12)                     # uniform non-periodic, h != 1


def q2(y):
    return 1.0 + 2.0 * y - 0.5 * y ** 2


def q2_1(y):
    return 2.0 - y


def q4(y):
    return 0.3 - y + 0.7 * y ** 2 - 0.2 * y ** 3 + 0.05 * y ** 4


def q4_1(y):
    return -1.0 + 1.4 * y - 0.6 * y ** 2 + 0.2 * y ** 3


def q4_2(y):
    return 1.4 - 1.2 * y + 0.6 * y ** 2


def symbol(d, order, k, h):
    """Exact action of the centred periodic stencil on exp(ikx) (real factor):
    d=1 -> multiplier of the derivative cos for sin input, d=2 -> multiplier of the input."""
    kh = k * h
    if (d, order) == (1, 2):
        return np.sin(kh) / h
    if (d, order) == (1, 4):
        return (8 * np.sin(kh) - np.sin(2 * kh)) / (6 * h)
    if (d, order) == (2, 2):
        return -(2 - 2 * np.cos(kh)) / h ** 2
    if (d, order) == (2, 4):
        return (-np.cos(2 * kh) / 6 + 8 * np.cos(kh) / 3 - 2.5) / h ** 2
    raise ValueError


def grid2():
    return sindy.Grid(X_PER, Y_NONU, periodic=(True, False))


def field2(fx, fy, tfac=(1.0, 1.7)):
    """(T, X, Y, 1) separable field tfac[t]·fx(x)·fy(y)."""
    return (np.asarray(tfac)[:, None, None] * fx[None, :, None] * fy[None, None, :])[..., None]


# --------------------------------------------------------------------------- spatial FD
@oracle(1e-11, "periodic FD (orders 2, 4; d = 1, 2) on sin(kx + φ)·q(y): equals the exact "
               "stencil symbol at every point (wrap-around), along the x axis, with spacing h")
def fd_periodic_symbol():
    g = grid2()
    sx, cx = np.sin(KAPPA * X_PER + PHASE), np.cos(KAPPA * X_PER + PHASE)
    f = field2(sx, q2(Y_NONU))
    err = 0.0
    for order in (2, 4):
        d1 = sindy.pde.derivative_along(f, g, "x", 1, order=order)
        err = max(err, rel(d1, symbol(1, order, KAPPA, H_X) * field2(cx, q2(Y_NONU))))
        d2 = sindy.pde.derivative_along(f, g, 0, 2, order=order)
        err = max(err, rel(d2, symbol(2, order, KAPPA, H_X) * f))
    return err


@oracle(1e-10, "non-periodic FD on a non-uniform axis (y): exact on polynomials (order 2 on "
               "quadratics, order 4 on quartics, d = 1, 2, one-sided boundaries included)")
def fd_nonperiodic_poly():
    g = grid2()
    sx = np.sin(KAPPA * X_PER + PHASE)
    y = Y_NONU
    err = 0.0
    f = field2(sx, q2(y))
    err = max(err, rel(sindy.pde.derivative_along(f, g, "y", 1, order=2), field2(sx, q2_1(y))))
    err = max(err, rel(sindy.pde.derivative_along(f, g, 1, 2, order=2),
                       field2(sx, -np.ones_like(y))))
    f = field2(sx, q4(y))
    err = max(err, rel(sindy.pde.derivative_along(f, g, "y", 1, order=4), field2(sx, q4_1(y))))
    err = max(err, rel(sindy.pde.derivative_along(f, g, "y", 2, order=4), field2(sx, q4_2(y))))
    return err


@oracle(1e-10, "non-periodic FD on a uniform axis with h = 0.37: exact on quartics (order 4) "
               "and quadratics (order 2), 1-D grid and array_axis=0")
def fd_uniform_spacing():
    g = sindy.Grid(Z_UNI)
    z = Z_UNI
    f = np.stack([q4(z), 2 * q4(z)])[..., None]                     # (T=2, Z, 1)
    err = rel(sindy.pde.derivative_along(f, g, "x", 1, order=4),
              np.stack([q4_1(z), 2 * q4_1(z)])[..., None])
    err = max(err, rel(sindy.pde.derivative_along(f, g, "x", 2, order=4),
                       np.stack([q4_2(z), 2 * q4_2(z)])[..., None]))
    err = max(err, rel(sindy.pde.derivative_along(q2(z), g, 0, 1, order=2, array_axis=0),
                       q2_1(z)))
    return err


@oracle(1e-10, "mixed derivative ∂x∂y via partial((1, 1)) on sin(kx + φ)·q(y): symbol × q'(y)")
def fd_mixed_partial():
    g = grid2()
    sx, cx = np.sin(KAPPA * X_PER + PHASE), np.cos(KAPPA * X_PER + PHASE)
    f = field2(sx, q2(Y_NONU))
    got = sindy.pde.partial(f, g, (1, 1), order=2)
    return rel(got, symbol(1, 2, KAPPA, H_X) * field2(cx, q2_1(Y_NONU)))


@oracle(1e-10, "spectral d = 1, 2, 3 of a band-limited field (modes 0..15 and the Nyquist cos, "
               "n = 32, length 2π·1.3): exact derivatives at the grid points")
def spectral_bandlimited():
    n, L = 32, 2 * np.pi * 1.3
    x = L / n * np.arange(n)
    g = sindy.Grid(x, periodic=True)
    rng = np.random.default_rng(11)
    a, b = rng.standard_normal(16), rng.standard_normal(16)
    k = 2 * np.pi * np.arange(16) / L
    kn = 2 * np.pi * 16 / L                                         # Nyquist
    cn = 0.7
    f = (a[:, None] * np.cos(k[:, None] * x) + b[:, None] * np.sin(k[:, None] * x)).sum(0) \
        + cn * np.cos(kn * x)
    # derivatives at grid points (sin(kn x_j) = 0 there)
    d = {1: (-a[:, None] * k[:, None] * np.sin(k[:, None] * x)
             + b[:, None] * k[:, None] * np.cos(k[:, None] * x)).sum(0),
         2: (-a[:, None] * k[:, None] ** 2 * np.cos(k[:, None] * x)
             - b[:, None] * k[:, None] ** 2 * np.sin(k[:, None] * x)).sum(0)
            - cn * kn ** 2 * np.cos(kn * x),
         3: (a[:, None] * k[:, None] ** 3 * np.sin(k[:, None] * x)
             - b[:, None] * k[:, None] ** 3 * np.cos(k[:, None] * x)).sum(0)}
    fld = np.stack([f, -f])[..., None]
    err = 0.0
    for m in (1, 2, 3):
        got = sindy.pde.derivative_along(fld, g, "x", m, method="spectral")
        err = max(err, rel(got, np.stack([d[m], -d[m]])[..., None]))
    return err


@oracle(1e-14, "Grid.uniform coordinates, spacing, period and cell weights (trapezoid / h): "
               "closed form")
def grid_metadata():
    g = sindy.Grid.uniform((10, 7), (0.25, 1.5), periodic=(True, False), origin=(-1.0, 2.0))
    err = max(np.max(np.abs(g.coords[0] - (-1.0 + 0.25 * np.arange(10)))),
              np.max(np.abs(g.coords[1] - (2.0 + 1.5 * np.arange(7)))),
              abs(g.spacing[0] - 0.25), abs(g.spacing[1] - 1.5), abs(g.period(0) - 2.5))
    w = g.cell_weights()
    wy = np.full(7, 1.5)
    wy[[0, -1]] = 0.75
    err = max(err, np.max(np.abs(w - 0.25 * wy[None, :])), abs(w.sum() - 2.5 * 9.0))
    return err


@oracle(0.0, "to_canonical: 'xtc' and 'btyxc' layouts reorder exactly as explicit transposes")
def canonical_layout():
    a = np.arange(5 * 3 * 2, dtype=float).reshape(5, 3, 2)
    b = np.arange(2 * 4 * 3 * 5 * 2, dtype=float).reshape(2, 4, 3, 5, 2)
    e1 = np.max(np.abs(sindy.pde.to_canonical(a, "xtc") - np.transpose(a, (1, 0, 2))))
    got = sindy.pde.to_canonical(b, "btyxc")
    e2 = np.max(np.abs(got - np.einsum("btyxc->btxyc", b))) if got.shape == (2, 4, 5, 3, 2) \
        else np.inf
    e3 = np.max(np.abs(sindy.pde.to_canonical(a[..., 0], "xt") - a[..., 0].T[..., None]))
    return max(e1, e2, e3)


# --------------------------------------------------------------------------- PDE library
@oracle(1e-11, "PDELibrary 1-D spectral, Polynomial(2) + bias, derivative order 2: exact "
               "columns [1, u, u², u_x, u_xx, u u_x, u² u_x, u u_xx, u² u_xx] and names")
def pde_library_columns_1d():
    n, L = 32, 2 * np.pi
    x = L / n * np.arange(n)
    g = sindy.Grid(x, periodic=True)
    tf = np.array([1.0, 0.6, -0.4])[:, None]
    u = tf * (np.sin(x) + 0.5 * np.cos(2 * x))
    ux = tf * (np.cos(x) - np.sin(2 * x))
    uxx = tf * (-np.sin(x) - 2 * np.cos(2 * x))
    lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=2,
                           include_bias=True, method="spectral")
    want = np.stack([np.ones_like(u), u, u ** 2, ux, uxx, u * ux, u ** 2 * ux, u * uxx,
                     u ** 2 * uxx], axis=-1)
    names = ["1", "u", "u^2", "u_x", "u_xx", "u u_x", "u^2 u_x", "u u_xx", "u^2 u_xx"]
    if lib.names(["u"], ["x"]) != names or len(lib.terms(1, 1)) != len(names):
        return np.inf
    return rel(lib.transform_field(u[..., None], g), want)


@oracle(1e-10, "PDELibrary 2-D, two channels (u, v), Polynomial(1), order 1, FD order 2: "
               "columns and names in the documented order (α in product order: y then x; "
               "channel inner; products by (α, channel) then f)")
def pde_library_columns_2d():
    g = grid2()
    sx, cx = np.sin(KAPPA * X_PER + PHASE), np.cos(KAPPA * X_PER + PHASE)
    s1 = symbol(1, 2, KAPPA, H_X)
    y = Y_NONU
    u, ux, uy = field2(sx, q2(y)), s1 * field2(cx, q2(y)), field2(sx, q2_1(y))
    v, vx, vy = field2(cx, y), -s1 * field2(sx, y), field2(cx, np.ones_like(y))   # v = cos·y
    u, ux, uy, v, vx, vy = (a[..., 0] for a in (u, ux, uy, v, vx, vy))
    lib = sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), derivative_order=1)
    names = ["u", "v", "u_y", "v_y", "u_x", "v_x",
             "u u_y", "v u_y", "u v_y", "v v_y", "u u_x", "v u_x", "u v_x", "v v_x"]
    cols = [u, v, uy, vy, ux, vx, u * uy, v * uy, u * vy, v * vy, u * ux, v * ux, u * vx,
            v * vx]
    if lib.names(["u", "v"], ["x", "y"]) != names:
        return np.inf
    return rel(lib.transform_field(np.stack([u, v], axis=-1), g), np.stack(cols, axis=-1))


# exact solutions of u_t = -c u_x + nu u_xx (polynomial in t and x)
def adv_poly(t, x, c, nu, amp=(1.0, 0.0, 0.0)):
    """amp·(ξ³ + 6νtξ, ξ² + 2νt, 1), ξ = x - c t: (u, u_t, u_x, u_xx) on the (T, X) mesh."""
    tt, xx = np.meshgrid(t, x, indexing="ij")
    xi = xx - c * tt
    a3, a2, a0 = amp
    u = a3 * (xi ** 3 + 6 * nu * tt * xi) + a2 * (xi ** 2 + 2 * nu * tt) + a0
    ux = a3 * (3 * xi ** 2 + 6 * nu * tt) + a2 * 2 * xi
    uxx = a3 * 6 * xi + a2 * 2 * np.ones_like(xi)
    return u, -c * ux + nu * uxx, ux, uxx


S41 = np.linspace(0.0, 1.0, 41)
X_ADV = 3.0 * (S41 + 0.05 * np.sin(2 * np.pi * S41))    # non-uniform, strictly increasing
T_ADV = np.linspace(0.0, 1.0, 21)
C1, NU1, C2, NU2 = 0.8, 0.3, -0.5, 0.1


def strong_lib(**kw):
    kw.setdefault("include_interaction", False)
    return sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), derivative_order=2,
                            include_bias=True, order=4, **kw)


def adv_fit(fields, xdots=None, mode="shared", threshold=1e-6, dt=None, diff=None, x=X_ADV):
    m = sindy.SINDy(library=strong_lib(), optimizer=sindy.STLSQ(threshold=threshold, alpha=0.0),
                    differentiation=diff)
    g = sindy.Grid(x)
    return m.fit(fields, dt=dt if dt is not None else T_ADV[1] - T_ADV[0], x_dot=xdots, grid=g,
                 mode=mode)


@oracle(1e-9, "strong form, exact advection–diffusion field (non-uniform x, FD order 4), "
              "exact x_dot: coefficients [1, u, u_x, u_xx] = [0, 0, -c, ν]")
def pde_exact_advdiff_xdot():
    u, ut, _, _ = adv_poly(T_ADV, X_ADV, C1, NU1)
    m = adv_fit(u[..., None], ut[..., None])
    if m.term_names != ["1", "u", "u_x", "u_xx"]:
        return np.inf
    return float(np.max(np.abs(np.asarray(m.coefficients())[:, 0] - [0, 0, -C1, NU1])))


@oracle(1e-8, "strong form, same field, time derivative by FD order 4 (exact on cubics in t): "
              "coefficients [0, 0, -c, ν]; predict_derivative equals the analytic u_t")
def pde_exact_advdiff_timefd():
    u, ut, _, _ = adv_poly(T_ADV, X_ADV, C1, NU1)
    m = adv_fit(u[..., None], diff=sindy.FiniteDifference(order=4))
    e = float(np.max(np.abs(np.asarray(m.coefficients())[:, 0] - [0, 0, -C1, NU1])))
    p = m.predict_derivative(u[..., None])
    return max(e, rel(p, ut[..., None]))


@oracle(1e-9, "strong form, spectral, periodic two-mode advection–diffusion "
              "Σ a_k e^(-νk²t) sin(k(x - ct)), exact x_dot: coefficients [0, 0, -c, ν]")
def pde_exact_advdiff_spectral():
    n = 32
    x = 2 * np.pi / n * np.arange(n) * 2.0                   # length 4π, k = 0.5, 1
    t = np.linspace(0, 1, 11)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    u = np.zeros_like(tt)
    ut = np.zeros_like(tt)
    for a, k in ((1.0, 0.5), (0.6, 1.0)):
        e = a * np.exp(-NU1 * k * k * tt)
        u += e * np.sin(k * (xx - C1 * tt))
        ut += e * (-NU1 * k * k * np.sin(k * (xx - C1 * tt)) - C1 * k * np.cos(k * (xx - C1 * tt)))
    lib = sindy.PDELibrary(sindy.Polynomial(1, include_bias=False), derivative_order=2,
                           include_bias=True, include_interaction=False, method="spectral")
    m = sindy.SINDy(library=lib, optimizer=sindy.STLSQ(threshold=1e-6, alpha=0.0)).fit(
        u[..., None], dt=0.1, x_dot=ut[..., None], grid=sindy.Grid(x, periodic=True))
    return float(np.max(np.abs(np.asarray(m.coefficients())[:, 0] - [0, 0, -C1, NU1])))


@oracle(1e-9, "coordinate scaling (docs/pde.md): x -> 2x scales the u_x coefficient by 2 and "
              "u_xx by 4 (exact fields)")
def pde_coordinate_scaling():
    u, ut, _, _ = adv_poly(T_ADV, X_ADV, C1, NU1)
    m = adv_fit(u[..., None], ut[..., None], x=2.0 * X_ADV)
    return float(np.max(np.abs(np.asarray(m.coefficients())[:, 0] - [0, 0, -2 * C1, 4 * NU1])))


@oracle(1e-9, "mode='shared', two different exact fields of the same PDE: coefficients exact")
def pde_shared_two_fields():
    u1, ut1, _, _ = adv_poly(T_ADV, X_ADV, C1, NU1)
    u2, ut2, _, _ = adv_poly(T_ADV, X_ADV, C1, NU1, amp=(2.0, 0.5, 1.5))
    m = adv_fit([u1[..., None], u2[..., None]], [ut1[..., None], ut2[..., None]])
    return float(np.max(np.abs(np.asarray(m.coefficients())[:, 0] - [0, 0, -C1, NU1])))


def _noisy_pair():
    rng = np.random.default_rng(5)
    out = []
    for c, nu, amp in ((C1, NU1, (1.0, 0.0, 0.0)), (C2, NU2, (0.5, 1.0, 0.2))):
        u, ut, ux, uxx = adv_poly(T_ADV, X_ADV, c, nu, amp)
        y = ut + 1e-3 * rng.standard_normal(ut.shape)
        theta = np.stack([np.ones_like(u), u, ux, uxx], -1).reshape(-1, 4)
        out.append((u, y, theta))
    return out


@oracle(1e-8, "mode='independent' on two fields of different PDEs with noisy x_dot, "
              "threshold 0: coefficients i equal numpy lstsq on trajectory i's analytic columns")
def pde_independent_lstsq():
    pairs = _noisy_pair()
    m = adv_fit([p[0][..., None] for p in pairs], [p[1][..., None] for p in pairs],
                mode="independent", threshold=0.0)
    c = np.asarray(m.coefficients())
    want = [np.linalg.lstsq(th, y.reshape(-1, 1), rcond=None)[0] for _, y, th in pairs]
    return max(rel(c[i], want[i]) for i in range(2))


@oracle(1e-8, "mode='shared_support' (threshold 0.05) on the same pair: common support "
              "{u_x, u_xx}; coefficients equal per-trajectory lstsq on that support")
def pde_shared_support_lstsq():
    pairs = _noisy_pair()
    m = adv_fit([p[0][..., None] for p in pairs], [p[1][..., None] for p in pairs],
                mode="shared_support", threshold=0.05)
    c = np.asarray(m.coefficients())
    sup = np.asarray(m.support())
    if not np.array_equal(sup[:, :, 0], np.array([[False, False, True, True]] * 2)):
        return np.inf
    err = 0.0
    for i, (_, y, th) in enumerate(pairs):
        w = np.zeros((4, 1))
        w[2:] = np.linalg.lstsq(th[:, 2:], y.reshape(-1, 1), rcond=None)[0]
        err = max(err, rel(c[i], w))
    return err


# --------------------------------------------------------------------------- weak form
# Trapezoid quadrature of u·∂^m ψ converges like h^(2(p-m)) at the window ends (measured: p=4,
# 21-point windows give 2.7e-3 on ∫u ∂²φ, O(h⁴)); p = 8 on 41-point windows keeps the
# quadrature error below 1e-7, so the tolerances stay tight and analytic.
X_W = np.linspace(0.0, 2.0, 81)
T_W = np.linspace(0.0, 1.0, 81)


def gl_window(fun, ta, tb, xa, xb, p, mt=0, mx=0, nq=24):
    """∫∫ fun(t, x) ∂_t^mt ∂_x^mx [ψ(s_t) ψ(s_x)] dt dx over [ta, tb]×[xa, xb] by
    Gauss–Legendre (exact for the polynomial integrands used), ψ = (1 - s²)^p."""
    s, w = np.polynomial.legendre.leggauss(nq)
    psi = np.polynomial.Polynomial([1.0, 0.0, -1.0]) ** p
    ht, hx = (tb - ta) / 2, (xb - xa) / 2
    t, x = ta + ht * (s + 1), xa + hx * (s + 1)
    pt = psi.deriv(mt)(s) / ht ** mt if mt else psi(s)
    px = psi.deriv(mx)(s) / hx ** mx if mx else psi(s)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    return float(ht * hx * np.einsum("i,j,ij,i,j->", w, w, fun(tt, xx), pt, px))


def adv_fun(c, nu, amp=(1.0, 0.0, 0.0)):
    """Analytic (u, u_t, u_x, u_xx) as functions of (t, x) arrays."""
    a3, a2, a0 = amp

    def parts(t, x):
        xi = x - c * t
        u = a3 * (xi ** 3 + 6 * nu * t * xi) + a2 * (xi ** 2 + 2 * nu * t) + a0
        ux = a3 * (3 * xi ** 2 + 6 * nu * t) + a2 * 2 * xi
        uxx = a3 * 6 * xi + a2 * 2 + 0 * xi
        return u, -c * ux + nu * uxx, ux, uxx
    return parts


def weak_lib(**kw):
    base = dict(function_library=sindy.Polynomial(1, include_bias=False), derivative_order=2,
                include_bias=True, n_windows=12, window=(41, 41), p=8, seed=3, order=4)
    base.update(kw)
    return sindy.WeakPDELibrary(**base)


@oracle(1e-6, "weak rows vs analytic integrals on the reported windows: target "
              "-∫u ∂_tφ = ∫u_t φ, columns ∫θφ for [1, u, u_x, u_xx, u u_x, u u_xx] "
              "(integration by parts, conservative and semi-weak forms)")
def weak_integrals_analytic():
    lib = weak_lib()
    tt, xx = np.meshgrid(T_W, X_W, indexing="ij")
    parts = adv_fun(C1, NU1)
    u = parts(tt, xx)[0]
    th, y, info = lib.weak_rows(u[..., None], T_W, sindy.Grid(X_W))
    if lib.names(["u"], ["x"]) != ["1", "u", "u_x", "u_xx", "u u_x", "u u_xx"]:
        return np.inf
    funs = [lambda t, x: np.ones_like(t), lambda t, x: parts(t, x)[0],
            lambda t, x: parts(t, x)[2], lambda t, x: parts(t, x)[3],
            lambda t, x: parts(t, x)[0] * parts(t, x)[2],
            lambda t, x: parts(t, x)[0] * parts(t, x)[3]]
    err = 0.0
    scale_t = max(np.max(np.abs(y)), 1e-300)
    for k, ((lt, ht), (lx, hx)) in enumerate(info["windows"]):
        ta, tb, xa, xb = T_W[lt], T_W[ht - 1], X_W[lx], X_W[hx - 1]
        want_y = gl_window(lambda t, x: parts(t, x)[1], ta, tb, xa, xb, 8)
        err = max(err, abs(y[k, 0] - want_y) / scale_t)
        for j, fn in enumerate(funs):
            want = gl_window(fn, ta, tb, xa, xb, 8)
            err = max(err, abs(th[k, j] - want) / max(np.max(np.abs(th[:, j])), 1e-300))
    return err


@oracle(1e-6, "weak form fit on an exact advection–diffusion field: coefficients "
              "[1, u, u_x, u_xx] = [0, 0, -c, ν] (quadrature error only)")
def weak_exact_advdiff():
    tt, xx = np.meshgrid(T_W, X_W, indexing="ij")
    u = adv_fun(C1, NU1)(tt, xx)[0]
    m = sindy.SINDy(library=weak_lib(include_interaction=False, n_windows=40),
                    optimizer=sindy.STLSQ(threshold=1e-4, alpha=0.0)).fit(
        u[..., None], dt=T_W[1] - T_W[0], grid=sindy.Grid(X_W))
    return float(np.max(np.abs(np.asarray(m.coefficients())[:, 0] - [0, 0, -C1, NU1])))


@oracle(1e-6, "weak form, two trajectories of different lengths (81 and 51 samples): every "
              "window lies inside its own trajectory and grid; shared coefficients exact")
def weak_windows_within_trajectory():
    t2 = T_W[:51]
    tt, xx = np.meshgrid(T_W, X_W, indexing="ij")
    tt2, xx2 = np.meshgrid(t2, X_W, indexing="ij")
    u1 = adv_fun(C1, NU1)(tt, xx)[0]
    u2 = adv_fun(C1, NU1, (-1.5, 2.0, 4.0))(tt2 + 3.0, xx2)[0]  # a later, different solution
    m = sindy.SINDy(library=weak_lib(include_interaction=False, n_windows=40),
                    optimizer=sindy.STLSQ(threshold=1e-4, alpha=0.0)).fit(
        [u1[..., None], u2[..., None]], dt=T_W[1] - T_W[0], grid=sindy.Grid(X_W))
    infos = m.field_info["weak"]
    if len(infos) != 2:
        return np.inf
    for info, n_t in zip(infos, (81, 51)):
        for (lt, ht), (lx, hx) in info["windows"]:
            if not (0 <= lt < ht <= n_t and 0 <= lx < hx <= X_W.size):
                return np.inf
    return float(np.max(np.abs(np.asarray(m.coefficients())[:, 0] - [0, 0, -C1, NU1])))


# --------------------------------------------------------------------------- optimizers
def _ls_problem(seed=2, n=60, p=5, d=2):
    rng = np.random.default_rng(seed)
    th = rng.standard_normal((n, p)) * np.array([1.0, 3.0, 0.5, 2.0, 1.0])[:p]
    y = th @ rng.standard_normal((p, d)) + 0.1 * rng.standard_normal((n, d))
    return th, y


@oracle(1e-9, "ConstrainedSR3 (lam = 0) = equality-constrained least squares from an "
              "independently assembled KKT system; feature and target order, with and without "
              "normalize_columns; C vec(Ξ) = d to 1e-10")
def csr3_kkt():
    th, y = _ls_problem()
    p, d = th.shape[1], y.shape[1]
    rng = np.random.default_rng(9)
    c = rng.standard_normal((3, p * d))
    rhs = rng.standard_normal(3)
    h = np.kron(th.T @ th, np.eye(d))                       # vec = row-major ravel of Ξ (P, D)
    g = (th.T @ y).ravel()
    k = np.block([[h, c.T], [c, np.zeros((3, 3))]])
    want = np.linalg.solve(k, np.concatenate([g, rhs]))[:p * d].reshape(p, d)
    ct = np.zeros_like(c)                                    # target order: column j·P + p
    for pp in range(p):
        for j in range(d):
            ct[:, j * p + pp] = c[:, pp * d + j]
    err = 0.0
    for kw in ({}, {"normalize_columns": True},
               {"constraint_lhs": ct, "constraint_order": "target"}):
        args = dict(lam=0.0, regularizer="l1", nu=10.0, tol=1e-13, max_iter=500,
                    constraint_lhs=c, constraint_rhs=rhs)
        args.update(kw)
        r = sindy.ConstrainedSR3(**args).fit(th, y)
        err = max(err, rel(r.coef, want),
                  float(np.max(np.abs(c @ r.coef.ravel() - rhs))) * 10.0)
    return err


@oracle(1e-10, "ConstrainedSR3 with lam > 0 (l0) inside SINDy: returned Ξ satisfies "
               "C vec(Ξ) = d (independently computed residual)")
def csr3_constraint_satisfied():
    t = np.linspace(0, 3, 301)
    x = np.c_[np.cos(1.3 * t) + 0.2, np.sin(0.7 * t)]
    a = np.array([[-0.1, 2.0], [-2.0, -0.1]])
    p, d = 3, 2                                              # Polynomial(1): [1, x0, x1]
    c = np.zeros((2, p * d))
    c[0, 1 * d + 0], c[0, 2 * d + 1] = 1.0, -1.0             # Ξ[x0, 0] = Ξ[x1, 1]
    c[1, 2 * d + 0], c[1, 1 * d + 1] = 1.0, 1.0              # Ξ[x1, 0] + Ξ[x0, 1] = 0.05
    rhs = np.array([0.0, 0.05])
    m = sindy.SINDy(library=sindy.Polynomial(1),
                    optimizer=sindy.ConstrainedSR3(lam=0.01, regularizer="l0", nu=1.0,
                                                   max_iter=200, constraint_lhs=c,
                                                   constraint_rhs=rhs)).fit(
        x, t=t, x_dot=x @ a.T)
    xi = np.asarray(m.coefficients())
    return float(np.max(np.abs(c @ xi.ravel() - rhs)))


def _sr3_one_step(reg, factors):
    th, y = _ls_problem(seed=4)
    p, d = th.shape[1], y.shape[1]
    lam, nu = 0.5, 0.7
    xi1 = np.linalg.solve(th.T @ th + np.eye(p) / nu, th.T @ y)   # w0 = 0
    f = np.resize(np.asarray(factors, dtype=float), (p, d))
    if reg == "weighted_l1":
        w = f * np.abs(xi1) / (lam * nu)
        want = np.sign(xi1) * np.maximum(np.abs(xi1) - f * np.abs(xi1), 0.0)
    elif reg == "weighted_l0":
        w = (f * np.abs(xi1)) ** 2 / (2 * lam * nu)
        want = xi1 * (f < 1)
    else:
        w = f
        want = xi1 / (1 + 2 * lam * nu * f)
    w[0, 0] = 0.0                                           # an unpenalized coefficient
    want[0, 0] = xi1[0, 0]
    r = sindy.SR3(lam=lam, nu=nu, regularizer=reg, weights=w, max_iter=1,
                  initial_guess=np.zeros((p, d))).fit(th, y)
    return rel(r.coef, want)


@oracle(1e-12, "weighted_l1 SR3 step: w = sign(ξ)·max(|ξ| - lam·nu·W, 0) elementwise, "
               "ξ = (ΘᵀΘ + I/nu)⁻¹ΘᵀY solved here; W from 0 to 3|ξ|/(lam·nu)")
def weighted_l1_prox():
    return _sr3_one_step("weighted_l1", [0.5, 1.3, 3.0, 0.2])


@oracle(1e-12, "weighted_l0 SR3 step: w = ξ·[|ξ| > sqrt(2·lam·nu·W)] elementwise")
def weighted_l0_prox():
    return _sr3_one_step("weighted_l0", [0.5, 1.3, 3.0, 0.2])


@oracle(1e-12, "weighted_l2 SR3 step: w = ξ / (1 + 2·lam·nu·W) elementwise")
def weighted_l2_prox():
    return _sr3_one_step("weighted_l2", [0.5, 1.3, 3.0, 0.0])


def _sparse_problem():
    rng = np.random.default_rng(8)
    th = rng.standard_normal((80, 5))
    xi = np.array([[0.01], [0.02], [0.01], [5.0], [0.0]])
    return th, th @ xi + 1e-3 * rng.standard_normal((80, 1))


@oracle(1e-10, "STLSQ sparse_ind=(2, 3, 4), threshold 0.5: columns 0, 1 kept although small; "
               "Ξ = lstsq on {0, 1, 3}; with unbias=False, alpha=0.1: ridge on column 3 only "
               "(closed form)")
def stlsq_sparse_ind():
    th, y = _sparse_problem()
    sup = np.array([True, True, False, True, False])
    r = sindy.STLSQ(threshold=0.5, alpha=0.0, sparse_ind=(2, 3, 4)).fit(th, y)
    if not np.array_equal(r.support()[:, 0], sup):
        return np.inf
    want = np.zeros((5, 1))
    want[sup] = np.linalg.lstsq(th[:, sup], y, rcond=None)[0]
    err = rel(r.coef, want)
    r = sindy.STLSQ(threshold=0.5, alpha=0.1, unbias=False, sparse_ind=(2, 3, 4)).fit(th, y)
    if not np.array_equal(r.support()[:, 0], sup):
        return np.inf
    ts = th[:, sup]
    want = np.zeros((5, 1))
    want[sup] = np.linalg.solve(ts.T @ ts + 0.1 * np.diag([0.0, 0.0, 1.0]), ts.T @ y)
    return max(err, rel(r.coef, want))


@oracle(0.0, "Ensemble bagging, shared mode, trajectory-distinguishable fixture (targets 0 "
             "on a 10-row trajectory, 1 on a 50-row one, constant library, n_subset 30): every "
             "model is the mean of a stratified bag = 25/30 exactly")
def ensemble_stratified_shared():
    xs = [np.zeros((10, 1)), np.zeros((50, 1))]
    xds = [np.zeros((10, 1)), np.ones((50, 1))]
    ens = sindy.Ensemble(sindy.STLSQ(threshold=0.0, alpha=0.0), bagging=True, n_models=20,
                         n_subset=30, with_replacement=True, seed=1)
    m = sindy.SINDy(library=sindy.Polynomial(0), optimizer=ens).fit(
        xs, t=[np.arange(10.0), np.arange(50.0)], x_dot=xds)
    cl = np.asarray(m.ensemble["coef_list"])
    if cl.shape != (20, 1, 1):
        return np.inf
    return float(np.max(np.abs(cl - 25.0 / 30.0)) > 1e-12)


@oracle(0.0, "Ensemble bagging, independent mode, same fixture: every model of trajectory 0 "
             "is exactly 0 and of trajectory 1 exactly 1 (no row from the other trajectory)")
def ensemble_independent_no_mixing():
    xs = [np.zeros((10, 1)), np.zeros((50, 1))]
    xds = [np.zeros((10, 1)), np.ones((50, 1))]
    ens = sindy.Ensemble(sindy.STLSQ(threshold=0.0, alpha=0.0), bagging=True, n_models=20,
                         seed=2)
    m = sindy.SINDy(library=sindy.Polynomial(0), optimizer=ens).fit(
        xs, t=[np.arange(10.0), np.arange(50.0)], x_dot=xds, mode="independent")
    cl = np.asarray(m.ensemble["coef_list"])
    if cl.shape != (2, 20, 1, 1):
        return np.inf
    return float(max(np.max(np.abs(cl[0])), np.max(np.abs(cl[1] - 1.0))) > 1e-12)


@oracle(1e-14, "parameterized(Polynomial(2), Polynomial(1), 2 states, 2 parameters): 18 "
               "columns = exact products (parameter term outer) and names '<param> <feature>'")
def parameterized_product():
    lib = sindy.libraries.parameterized(sindy.Polynomial(2), sindy.Polynomial(1), n_states=2,
                              n_parameters=2)
    rng = np.random.default_rng(6)
    z = rng.standard_normal((7, 4))
    x0, x1, m1, m2 = z.T
    one = np.ones(7)
    ft = [("1", one), ("x0", x0), ("x1", x1), ("x0^2", x0 ** 2), ("x0 x1", x0 * x1),
          ("x1^2", x1 ** 2)]
    pt = [("1", one), ("mu1", m1), ("mu2", m2)]
    names = [f"{a} {b}" for a, _ in pt for b, _ in ft]
    cols = np.stack([va * vb for _, va in pt for _, vb in ft], axis=1)
    if lib.names(["x0", "x1", "mu1", "mu2"]) != names:
        return np.inf
    return rel(lib.transform(z), cols)


@oracle(1e-9, "parameterized model, x' = μ1·x0 - μ2·x1 (and x1' = -x0) on three parameter "
              "values with exact x_dot: coefficients exact")
def parameterized_fit():
    lib = sindy.libraries.parameterized(sindy.Polynomial(2), sindy.Polynomial(1), n_states=2,
                              n_parameters=2)
    t = np.linspace(0, 2, 81)
    xs, us, xds = [], [], []
    for k, (m1, m2) in enumerate(((0.5, 1.0), (2.0, 0.3), (1.0, 2.0))):
        x = np.c_[np.cos((1.1 + 0.3 * k) * t) + 0.3 * k, np.sin((0.7 + 0.2 * k) * t) - 0.1]
        xs.append(x)
        us.append(np.tile([m1, m2], (t.size, 1)))
        xds.append(np.c_[m1 * x[:, 0] - m2 * x[:, 1], -x[:, 0]])
    m = sindy.SINDy(library=lib, optimizer=sindy.STLSQ(threshold=1e-6, alpha=0.0)).fit(
        xs, t=[t] * 3, x_dot=xds, u=us, control_names=["mu1", "mu2"])
    names = m.term_names
    want = np.zeros((len(names), 2))
    want[names.index("mu1 x0"), 0], want[names.index("mu2 x1"), 0] = 1.0, -1.0
    want[names.index("1 x0"), 1] = -1.0
    return float(np.max(np.abs(np.asarray(m.coefficients()) - want)))


def main():
    RESULTS["_package"] = {"ok": True, "value": 0.0, "tol": 0.0, "what": sindy.__file__}
    for f in ORACLES:
        f()
    json.dump(RESULTS, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
