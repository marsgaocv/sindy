"""M5b numerical verification (manufactured fields, analytic references, generator refinement).

Writes results/reports/m5b_verification.json. Deterministic; runs in sindy-dev in ~1 minute:
    ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/m5b_verify.py
Covers: spatial FD convergence orders (periodic, non-periodic incl. boundaries, non-uniform),
spectral accuracy, axis permutation, the space/time swap, weak-integral accuracy against
Gauss-Legendre integrals of the analytic integrands, and refinement of both PDE generators.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "sindy-bench")]
import sindy  # noqa: E402
from sindy.pde import Grid, derivative_along  # noqa: E402
from sindy.weak import WeakPDELibrary, bump  # noqa: E402
from sindy_bench import systems  # noqa: E402


def rates(errs):
    return [float(r) for r in -np.diff(np.log2(errs))]


def fd_orders():
    out = []
    for order in (2, 4, 6):
        for d in (1, 2):
            errs, ns = [], (16, 32, 64, 128)
            for n in ns:
                g = Grid(np.arange(n) * 2 * np.pi / n, periodic=True)
                x = g.coords[0]
                f = np.exp(np.sin(x))
                ex = [np.cos(x) * f, (np.cos(x) ** 2 - np.sin(x)) * f][d - 1]
                errs.append(float(np.max(np.abs(derivative_along(f, g, 0, d, order=order,
                                                                 array_axis=0) - ex))))
            out.append({"case": "periodic exp(sin x)", "order": order, "d": d, "n": list(ns),
                        "max_err": errs, "observed_rates": rates(errs)})
    for order in (2, 4):
        for d in (1, 2):
            errs, ns = [], (21, 41, 81, 161)
            for n in ns:
                x = np.linspace(0, 2, n)
                f = np.exp(0.7 * x) * np.sin(3 * x)
                ex = [np.exp(0.7 * x) * (0.7 * np.sin(3 * x) + 3 * np.cos(3 * x)),
                      np.exp(0.7 * x) * (-8.51 * np.sin(3 * x) + 4.2 * np.cos(3 * x))][d - 1]
                errs.append(float(np.max(np.abs(derivative_along(f, Grid(x), 0, d, order=order,
                                                                 array_axis=0) - ex))))
            out.append({"case": "non-periodic exp(0.7x) sin 3x, max incl. one-sided boundaries",
                        "order": order, "d": d, "n": list(ns), "max_err": errs,
                        "observed_rates": rates(errs)})
    errs, ns = [], (21, 41, 81, 161)
    for n in ns:
        s = np.linspace(0, 1, n)
        x = s + 0.2 * s * (1 - s)
        errs.append(float(np.max(np.abs(derivative_along(np.sin(4 * x), Grid(x), 0, 1, order=2,
                                                         array_axis=0) - 4 * np.cos(4 * x)))))
    out.append({"case": "non-uniform stretched grid sin 4x", "order": 2, "d": 1, "n": list(ns),
                "max_err": errs, "observed_rates": rates(errs)})
    spec = []
    for n in (16, 32, 64):
        g = Grid(np.arange(n) * 2 * np.pi / n, periodic=True)
        x = g.coords[0]
        f = np.exp(np.sin(x))
        spec.append(float(np.max(np.abs(derivative_along(f, g, 0, 1, "spectral", array_axis=0)
                                        - np.cos(x) * f))))
    return {"finite_difference": out, "spectral_max_err": {"n": [16, 32, 64], "d1": spec}}


def permutation():
    nx, ny = 20, 14
    x, y = np.linspace(0, 1, nx), np.linspace(0, 2, ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = (np.exp(X) * np.sin(2 * Y))[None, ..., None]
    g = Grid(x, y)
    gt = g.transpose(("y", "x"))
    ut = np.transpose(u, (0, 2, 1, 3))
    diff = 0.0
    for ax in ("x", "y"):
        a = derivative_along(u, g, ax, 2, order=4)
        b = np.transpose(derivative_along(ut, gt, ax, 2, order=4), (0, 2, 1, 3))
        diff = max(diff, float(np.max(np.abs(a - b))))
    return {"max_abs_diff_after_permutation": diff}


def burgers_field(nu, nt, T, nx=64, L=10.0):
    t = np.linspace(0, T, nt)
    x, u, _, _ = systems._burgers_solve(nu, L, nx, t, lambda xx: np.exp(-xx ** 2))
    return Grid(x, periodic=True), t, u[..., None]


def swap():
    lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), 2)
    opt, fd = sindy.STLSQ(threshold=0.05, alpha=1e-6), sindy.FiniteDifference(order=2)
    g, t, u = burgers_field(0.2, 41, 2.0)
    try:
        sindy.SINDy(lib, opt, fd).fit(np.swapaxes(u, 0, 1), dt=t[1] - t[0], grid=g)
        msg = None
    except ValueError as exc:
        msg = str(exc)
    g2, t2, u2 = burgers_field(0.2, 64, 3.15)
    good = sindy.SINDy(lib, opt, fd).fit(u2, dt=t2[1] - t2[0], grid=g2)
    gs = Grid(np.arange(64) * (t2[1] - t2[0]), periodic=True)
    us = np.swapaxes(u2, 0, 1)
    bad = sindy.SINDy(lib, opt, fd).fit(us, dt=g2.spacing[0], grid=gs)
    return {"non_square_error": msg,
            "square_correct": {"equation": good.equations(4)[0],
                               "r2": good.score(u2, dt=t2[1] - t2[0])},
            "square_swapped": {"equation": bad.equations(4)[0],
                               "r2": bad.score(us, dt=g2.spacing[0]),
                               "n_terms": int(bad.support().sum())}}


def weak_accuracy():
    def fields(nx, nt):
        x = np.arange(nx) * 2 * np.pi / nx
        t = np.linspace(0, 2, nt)
        T, X = np.meshgrid(t, x, indexing="ij")
        f = {"u": lambda T, X: np.exp(-0.5 * T) * np.sin(X) + 0.3 * np.cos(2 * X + T),
             "ut": lambda T, X: -0.5 * np.exp(-0.5 * T) * np.sin(X) - 0.3 * np.sin(2 * X + T),
             "ux": lambda T, X: np.exp(-0.5 * T) * np.cos(X) - 0.6 * np.sin(2 * X + T),
             "uxx": lambda T, X: -np.exp(-0.5 * T) * np.sin(X) - 1.2 * np.cos(2 * X + T)}
        return Grid(x, periodic=True), t, f["u"](T, X)[..., None], f

    def gauss(fn, ta, tb, xa, xb, p, n=48):
        s, w = np.polynomial.legendre.leggauss(n)
        tt, xx = np.meshgrid((ta + tb) / 2 + (tb - ta) / 2 * s, (xa + xb) / 2 + (xb - xa) / 2 * s,
                             indexing="ij")
        W = np.outer(w * bump(s, p) * (tb - ta) / 2, w * bump(s, p) * (xb - xa) / 2)
        return float(np.sum(fn(tt, xx) * W))
    res = []
    for n in (21, 41, 81):
        g, t, u, f = fields(2 * n, n)
        lib = WeakPDELibrary(sindy.Polynomial(2, include_bias=False), 2, n_windows=8,
                             window=((n - 1) // 2 + 1, n + 1), p=4, seed=1)
        th, y, info = lib.weak_rows(u, t, g)
        names = lib.names(["u"], "x")
        integrand = {"u^2": lambda T, X: f["u"](T, X) ** 2, "u_x": f["ux"], "u_xx": f["uxx"],
                     "u u_x": lambda T, X: f["u"](T, X) * f["ux"](T, X),
                     "u u_xx": lambda T, X: f["u"](T, X) * f["uxx"](T, X)}
        errs = {"target -int u phi_t": 0.0, **{k: 0.0 for k in integrand}}
        x = g.coords[0]
        for k, ((t0, t1), (x0, x1)) in enumerate(info["windows"]):
            box = (t[t0], t[t1 - 1], x[x0], x[x1 - 1])
            errs["target -int u phi_t"] = max(errs["target -int u phi_t"],
                                              abs(y[k, 0] - gauss(f["ut"], *box, 4)))
            for nm, fn in integrand.items():
                errs[nm] = max(errs[nm], abs(th[k, names.index(nm)] - gauss(fn, *box, 4)))
        res.append({"nt": n, "nx": 2 * n, "window_points": info["window_points"],
                    "max_abs_err": {k: float(v) for k, v in errs.items()},
                    "forms": dict(zip(names, info["term_forms"]))})
    rate = {k: rates([r["max_abs_err"][k] for r in res]) for k in res[0]["max_abs_err"]}
    return {"refinement": res, "observed_rates": rate,
            "note": "same physical windows (half of each axis) at every resolution; "
                    "reference = 48x48 Gauss-Legendre of the analytic integrand times phi"}


def generators():
    u0, v0 = {}, {}
    out = {}
    t = np.arange(5) * 1.0
    fin = {}
    for n in (64, 128, 256):
        a, b = systems._lambda_omega_ic(np.random.default_rng(0), n, 20.0, 2)
        fin[n] = systems.lambda_omega_solve(a, b, 20.0, t, 0.1, 1.0, 0.01)[0][-1]
    out["lambda_omega_space"] = {
        "max_diff_64_vs_256": float(np.max(np.abs(fin[64] - fin[256][::4, ::4]))),
        "max_diff_128_vs_256": float(np.max(np.abs(fin[128] - fin[256][::2, ::2])))}
    a, b = systems._lambda_omega_ic(np.random.default_rng(0), 128, 20.0, 2)
    end = {h: systems.lambda_omega_solve(a, b, 20.0, t, 0.1, 1.0, h)[0][-1]
           for h in (0.02, 0.01, 0.005, 0.0025)}
    e = [float(np.max(np.abs(end[h] - end[0.0025]))) for h in (0.02, 0.01, 0.005)]
    out["lambda_omega_time"] = {"h": [0.02, 0.01, 0.005], "max_diff_vs_h0.0025": e,
                                "observed_order": rates(e)}
    tt = np.arange(101) * 0.1
    ref = {}
    for nf in (512, 1024):
        x, u, _, _ = systems._burgers_solve(0.1, 16.0, nf, tt, lambda xx: np.exp(-xx ** 2))
        ref[nf] = u[:, :: nf // 256]
    out["burgers_space"] = {"max_diff_512_vs_1024_on_256": float(np.max(np.abs(ref[512] -
                                                                                ref[1024])))}
    return out


def main():
    res = {"tool": "sindy-bench/tools/m5b_verify.py", "derivatives": fd_orders(),
           "permutation": permutation(), "swap": swap(), "weak": weak_accuracy(),
           "generators": generators()}
    dest = ROOT / "results" / "reports" / "m5b_verification.json"
    dest.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
