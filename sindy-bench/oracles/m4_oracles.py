"""Independent mathematical oracles for M4 paths (plan S5; user M4 requirement 6).

Each oracle compares the package against a closed-form answer derived here, never against
the package's own helpers or against PySINDy: exact linear-system solutions (matrix
exponential), exactly supplied derivatives, exact linear maps, known forcing. Run as
    python -I m4_oracles.py <dir containing the sindy package>
it prints one JSON object {name: {"ok": bool, "value": float, "tol": float, "what": str}}.
Used by sindy-bench/tools/negative_controls_m4.py, which injects deliberate defects into a
temporary copy of the package and requires every defect to fail at least one oracle while
the unmodified package passes all of them.
"""
from __future__ import annotations

import json
import sys
import traceback

import numpy as np
from scipy.linalg import expm

if __name__ == "__main__" and len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
import sindy  # noqa: E402

A1 = np.array([[-0.1, 2.0], [-2.0, -0.1]])
A2 = np.array([[-0.3, 1.0], [-1.5, -0.2]])
B = np.array([[0.0], [1.0]])
RESULTS = {}


def oracle(tol, what):
    def deco(f):
        def run():
            try:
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


ORACLES = []


def linear_traj(A, x0, t):
    return np.array([expm(A * ti) @ x0 for ti in t])


def lin_model(**kw):
    return sindy.SINDy(library=sindy.Polynomial(1, include_bias=False),
                       optimizer=sindy.STLSQ(threshold=0.05, alpha=0.0), **kw)


def coef_err(xi, A):
    """max |Ξᵀ - A| with Ξ (P, D) over the linear terms x0, x1 (no bias)."""
    return np.max(np.abs(np.asarray(xi).T - A))


@oracle(1e-10, "exact x_dot = A x, single trajectory: coefficients equal A")
def exact_single():
    t = np.linspace(0, 3, 301)
    x = linear_traj(A1, np.array([1.0, 0.5]), t)
    m = lin_model().fit(x, t=t, x_dot=x @ A1.T)
    return coef_err(m.coefficients(), A1)


@oracle(1e-10, "exact x_dot, two trajectories, shared mode: coefficients equal A")
def exact_shared():
    t = np.linspace(0, 2, 201)
    xs = [linear_traj(A1, np.array(c), t) for c in ([1.0, 0.0], [0.0, -2.0])]
    m = lin_model().fit(xs, t=[t, t], x_dot=[x @ A1.T for x in xs])
    return coef_err(m.coefficients(), A1)


@oracle(1e-10, "independent mode, trajectories from A1 and A2: coefficient i equals A_i")
def exact_independent_order():
    t = np.linspace(0, 2, 201)
    xs = [linear_traj(A, np.array([1.0, 0.3]), t) for A in (A1, A2)]
    m = lin_model().fit(xs, t=[t, t], x_dot=[x @ A.T for x, A in zip(xs, (A1, A2))],
                        mode="independent")
    c = m.coefficients()
    return max(coef_err(c[0], A1), coef_err(c[1], A2))


@oracle(1e-4, "FD order 4, dt = 1e-3 on exp(A t): coefficients within 1e-4 of A")
def fd_uniform_dt():
    t = np.arange(2001) * 1e-3
    x = linear_traj(A1, np.array([1.0, 0.5]), t)
    m = lin_model(differentiation=sindy.FiniteDifference(order=4)).fit(x, dt=1e-3)
    return coef_err(m.coefficients(), A1)


@oracle(1e-4, "FD order 4 on an irregular grid: coefficients within 1e-4 of A")
def fd_irregular():
    rng = np.random.default_rng(0)
    t = np.cumsum(np.r_[0.0, 1e-3 * (0.5 + rng.random(2000))])
    x = linear_traj(A1, np.array([1.0, 0.5]), t)
    m = lin_model(differentiation=sindy.FiniteDifference(order=4)).fit(x, t=t)
    return coef_err(m.coefficients(), A1)


@oracle(1e-4, "two far-apart trajectories, FD: coefficients within 1e-4 (no boundary leakage)")
def fd_no_leakage():
    t = np.arange(1001) * 1e-3
    xs = [linear_traj(A1, np.array([1.0, 0.0]), t), linear_traj(A1, np.array([-5.0, 7.0]), t)]
    m = lin_model(differentiation=sindy.FiniteDifference(order=4)).fit(xs, dt=1e-3)
    return coef_err(m.coefficients(), A1)


@oracle(1e-10, "x' = A x + B u, u = sin(3t), exact x_dot: coefficients equal [A B]")
def control_exact():
    t = np.linspace(0, 4, 401)
    u = np.sin(3 * t)[:, None]
    x = np.c_[np.cos(1.7 * t), np.sin(0.9 * t)]   # any states work: x_dot is exact for them
    xd = x @ A1.T + u @ B.T
    m = lin_model().fit(x, t=t, x_dot=xd, u=u)
    return np.max(np.abs(np.asarray(m.coefficients()).T - np.hstack([A1, B])))


@oracle(1e-8, "controlled forecast with known u(t) matches a fine reference solution")
def control_forecast():
    from scipy.integrate import solve_ivp
    m = lin_model()
    t = np.linspace(0, 4, 401)
    x = np.c_[np.cos(1.7 * t), np.sin(0.9 * t)]
    u = np.sin(3 * t)[:, None]
    m.fit(x, t=t, x_dot=x @ A1.T + u @ B.T, u=u)
    tt = np.linspace(0, 2, 41)
    f = m.forecast(np.array([1.0, 0.0]), t=tt, u=lambda s: np.array([np.sin(3 * s)]),
                   method="LSODA", rtol=1e-12, atol=1e-12, include_initial=True)
    ref = solve_ivp(lambda s, z: A1 @ z + B[:, 0] * np.sin(3 * s), (0, 2), [1.0, 0.0],
                    t_eval=tt, rtol=1e-12, atol=1e-12, method="DOP853").y.T
    return np.max(np.abs(f.states - ref))


@oracle(1e-10, "discrete linear map x[k+1] = M x[k]: coefficients equal M")
def discrete_exact():
    M = expm(A1 * 0.1)
    x = np.empty((60, 2)); x[0] = [1.0, 0.5]
    for k in range(59):
        x[k + 1] = M @ x[k]
    m = sindy.model.DiscreteSINDy(library=sindy.Polynomial(1, include_bias=False),
                            optimizer=sindy.STLSQ(threshold=0.01, alpha=0.0)).fit(x)
    return coef_err(m.coefficients(), M)


@oracle(1e-8, "batched rk4 forecast of an independent model: member i follows exp(A_i t)")
def batch_forecast_members():
    t = np.linspace(0, 2, 201)
    xs = [linear_traj(A, np.array([1.0, 0.3]), t) for A in (A1, A2)]
    m = lin_model().fit(xs, t=[t, t], x_dot=[x @ A.T for x, A in zip(xs, (A1, A2))],
                        mode="independent")
    tt = np.linspace(0, 1, 2001)
    x0 = np.array([[1.0, 0.0], [0.0, 1.0]])
    f = m.forecast(x0, t=tt, method="rk4", include_initial=True)
    err = 0.0
    for i, A in enumerate((A1, A2)):
        err = max(err, np.max(np.abs(f.states[i] - linear_traj(A, x0[i], tt))))
    return err


@oracle(1e-10, "duplicating a trajectory equals sample weight 2 (exact x_dot, shared)")
def duplicate_weight():
    rng = np.random.default_rng(1)
    t = np.linspace(0, 1, 101)
    xs = [rng.standard_normal((101, 2)) for _ in range(2)]
    xds = [x @ A1.T + 0.05 * rng.standard_normal((101, 2)) for x in xs]
    lib = sindy.Polynomial(2)
    opt = sindy.STLSQ(threshold=1e-6, alpha=0.0)
    a = sindy.SINDy(library=lib, optimizer=opt).fit([xs[0], xs[0], xs[1]], t=[t, t, t],
                                                     x_dot=[xds[0], xds[0], xds[1]])
    b = sindy.SINDy(library=lib, optimizer=opt).fit(xs, t=[t, t], x_dot=xds,
                                                     sample_weight=[2 * np.ones(101), np.ones(101)])
    return np.max(np.abs(np.asarray(a.coefficients()) - np.asarray(b.coefficients())))


@oracle(1e-10, "zero-order-hold forecast of x' = u (rk4): exact cumulative sum of held samples")
def zoh_forecast_rk4():
    t = np.linspace(0, 2, 201)
    u = np.sin(3 * t)[:, None]
    m = sindy.SINDy(library=sindy.Polynomial(1, include_bias=False),
                    optimizer=sindy.STLSQ(threshold=1e-6, alpha=0.0)).fit(
        np.cos(t)[:, None], t=t, x_dot=u, u=u)
    tf = np.linspace(0, 2, 41)
    uf = np.sign(np.sin(5 * tf))[:, None] + 0.3
    exact = np.r_[0.0, np.cumsum(uf[:-1, 0] * np.diff(tf))] + 1.0
    f = m.forecast(np.array([[1.0], [1.0]]), t=tf, u=uf, control="zoh", method="rk4",
                   include_initial=True)
    return np.max(np.abs(f.states[:, :, 0] - exact))


@oracle(0.5, "shared_support group rule = RMS over trajectories (exact x_dot; 0 = right support)")
def group_rule_rms():
    rng = np.random.default_rng(3)
    a, bc = [0.3, 0.3, 0.0, 0.0], [0.25, 0.0, 0.0, 0.0]   # RMS keeps a, drops bc at 0.18
    xs, xds = [], []
    for k in range(4):
        x = rng.standard_normal((80, 2))
        xs.append(x)
        xds.append(np.c_[a[k] * x[:, 0] + bc[k] * x[:, 1], x[:, 1]])
    t = np.linspace(0, 1, 80)
    m = sindy.SINDy(library=sindy.Polynomial(1, include_bias=False),
                    optimizer=sindy.STLSQ(threshold=0.18, alpha=0.0)).fit(
        xs, t=[t] * 4, x_dot=xds, mode="shared_support")
    want = np.array([[True, False], [False, True]])
    return float(np.sum(np.asarray(m.support())[0] != want))


@oracle(1e-12, "batched rk4, Polynomial+Fourier model, one member diverges: the other member "
               "equals its single forecast and the failure is reported per member")
def batch_isolation_nonpolynomial():
    t = np.linspace(0, 2, 201)
    x = np.c_[np.exp(t), np.cos(t)]
    m = sindy.SINDy(library=sindy.Polynomial(2) + sindy.Fourier(1),
                    optimizer=sindy.STLSQ(threshold=1e-3)).fit(x, t=t)
    tt = np.linspace(0, 5, 501)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = m.forecast(np.array([[1e9, 1.0], [1.0, 1.0]]), t=tt, method="rk4")
        g = m.forecast(np.array([1.0, 1.0]), t=tt, method="rk4")
    if f.status[0].ok or not f.status[1].ok:
        return float("inf")
    return float(np.max(np.abs(f.states[1] - g.states)) / np.max(np.abs(g.states)))


def main():
    RESULTS["_package"] = {"ok": True, "value": 0.0, "tol": 0.0, "what": sindy.__file__}
    for f in ORACLES:
        f()
    json.dump(RESULTS, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
