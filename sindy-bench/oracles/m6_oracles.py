"""Independent oracles for the M6 paths (forecasting, baselines, context API, selection).

Same contract as m4_oracles.py / m5_oracles.py: every expected value is derived here from first
principles, never from the package's own helpers:
  * analytic solutions of linear systems (closed-form matrix exponential of a damped rotation,
    scipy.linalg.expm of an augmented matrix for affine systems, exact matrix powers);
  * the Cayley–Hamilton delay recursion of a damped oscillator observed in one coordinate,
    y_{k+1} = 2 e^{-a dt} cos(w dt) y_k - e^{-2 a dt} y_{k-1};
  * delay windows, least squares (numpy.linalg.lstsq) and ridge (closed form, unpenalized
    intercept) assembled here, per trajectory;
  * the documented split arithmetic and reach table (docs/guide/selection.md §1) for the
    expected train / gap / valid / test ranges and the purge;
  * the documented selection rules (tolerance, 1-SE, tie-breaks) recomputed from the report
    table, and the documented rollout criterion recomputed with an own RK4 on the sample grid
    (own monomial features parsed from the term names, training-scale normalization, cap 10,
    failures charged 10);
  * leakage by perturbation: validation, purge-gap and sealed-test samples are perturbed at
    ranges computed here (not read from the report).
Run as
    python -I m6_oracles.py <dir containing the sindy package>
it prints one JSON object {name: {"ok": bool, "value": float, "tol": float, "what": str}}
plus "_package". Used by sindy-bench/tools/negative_controls_m6.py.
"""
from __future__ import annotations

import json
import math
import sys
import traceback
import warnings

import numpy as np
from scipy.linalg import expm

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


def lin(threshold=0.0):
    return sindy.Polynomial(1), sindy.STLSQ(threshold=threshold, alpha=0.0)


# =========================================================================== fixtures
A_OSC, W_OSC, DT_OSC = 0.1, 2.0, 0.05


def oscillator(n, x0=(1.0, 0.3)):
    """x' = [[-a, w], [-w, -a]] x: closed-form expm = e^{-at} R(wt); observe y = x[0]."""
    t = DT_OSC * np.arange(n)
    e = np.exp(-A_OSC * t)
    c, s = np.cos(W_OSC * t), np.sin(W_OSC * t)
    return e * (c * x0[0] + s * x0[1])           # first row of e^{-at}[[c, s], [-s, c]] x0


def ch_coefficients():
    return (2 * math.exp(-A_OSC * DT_OSC) * math.cos(W_OSC * DT_OSC),
            -math.exp(-2 * A_OSC * DT_OSC))


def own_windows(y, lags, reach=1):
    """Rows [y_k, y_{k-1}, ..., y_{k-L+1}] (newest first, lag-major) -> y_{k+reach}, one
    trajectory."""
    y = np.asarray(y, dtype=float)
    rows, tg = [], []
    for k in range(lags - 1, y.shape[0] - reach):
        rows.append(np.concatenate([y[k - j] for j in range(lags)]))
        tg.append(y[k + reach])
    return np.array(rows), np.array(tg)


def noisy_ar(n, seed, d=1):
    rng = np.random.default_rng(seed)
    y = np.zeros((n, d))
    y[0], y[1] = rng.standard_normal(d), rng.standard_normal(d)
    for k in range(1, n - 1):
        y[k + 1] = 1.5 * y[k] - 0.7 * y[k - 1] + 0.3 * rng.standard_normal(d)
    return y


# =========================================================================== history
@oracle(1e-8, "HistoryModel(lags=2, Polynomial(1), threshold 1e-6) on a damped oscillator "
              "observed in x only: coefficients = Cayley–Hamilton recursion "
              "(0, 2e^{-a dt}cos(w dt), -e^{-2a dt}); forecast = analytic solution")
def history_cayley_hamilton():
    y = oscillator(400)
    lib, opt = lin(1e-6)
    m = sindy.forecasting.HistoryModel(2, lib, opt).fit(y[:300, None], dt=DT_OSC)
    if m.term_names != ["1", "x0[k]", "x0[k-1]"]:
        return np.inf
    c1, c2 = ch_coefficients()
    err = float(np.max(np.abs(m.coefficients()[:, 0] - [0.0, c1, c2])))
    k0 = 299
    f = m._rollout(y[k0 - 1:k0 + 1, None], steps=80)
    return max(err, rel(f.states[:, 0], y[k0 + 1:k0 + 81]))


@oracle(1e-9, "HistoryModel(lags=3, Polynomial(1), threshold 0) on two noisy trajectories "
              "(lengths 60, 80): coefficients = lstsq on rows built per trajectory (no window "
              "spans the boundary), in the documented term order")
def history_windows_per_trajectory():
    y1, y2 = noisy_ar(60, 1), 3.0 + noisy_ar(80, 2)
    lib, opt = lin(0.0)
    m = sindy.forecasting.HistoryModel(3, lib, opt).fit([y1, y2], dt=0.1)
    if m.term_names != ["1", "x0[k]", "x0[k-1]", "x0[k-2]"]:
        return np.inf
    z1, t1 = own_windows(y1, 3)
    z2, t2 = own_windows(y2, 3)
    z, tg = np.vstack([z1, z2]), np.vstack([t1, t2])
    want = np.linalg.lstsq(np.hstack([np.ones((z.shape[0], 1)), z]), tg, rcond=None)[0]
    return rel(m.coefficients(), want)


@oracle(1e-10, "history forecast returns future samples only: first predicted sample is "
               "y[k0+1] (analytic), t = dt·(1..H), for single and batched windows")
def history_future_only():
    y = oscillator(400)
    lib, opt = lin(1e-6)
    m = sindy.forecasting.HistoryModel(2, lib, opt).fit(y[:300, None], dt=DT_OSC)
    err = 0.0
    for k0 in (150, 299):
        f = m._rollout(y[k0 - 1:k0 + 1, None], steps=5)
        err = max(err, abs(f.states[0, 0] - y[k0 + 1]) / abs(y[k0 + 1]),
                  float(np.max(np.abs(f.t - DT_OSC * np.arange(1, 6)))))
    wins = np.stack([y[k0 - 1:k0 + 1, None] for k0 in (150, 299)])
    b = m._rollout(wins, steps=3)
    want = np.stack([y[k0 + 1:k0 + 4] for k0 in (150, 299)])
    return max(err, rel(b.states[:, :, 0], want))


# =========================================================================== direct
PHI = np.array([[0.9, 0.2], [-0.3, 0.8]])


def linear_map_trajs():
    rng = np.random.default_rng(3)
    out = []
    for _ in range(3):
        x = np.zeros((40, 2))
        x[0] = rng.standard_normal(2)
        for k in range(39):
            x[k + 1] = PHI @ x[k]
        out.append(x)
    return out


@oracle(1e-8, "DirectForecaster(horizons 1..6, lags=1, Polynomial(1), threshold 0) on "
              "x_{k+1} = Φ x_k: horizon-h coefficients = (0; (Φ^h)ᵀ), forecast = Φ^h x0, "
              "t = h·dt")
def direct_matrix_powers():
    xs = linear_map_trajs()
    lib, opt = lin(0.0)
    m = sindy.forecasting.DirectForecaster(horizons=range(1, 7), lags=1, library=lib,
                               optimizer=opt).fit(xs, dt=0.5)
    if m.term_names != ["1", "x0[k]", "x1[k]"]:
        return np.inf
    err = 0.0
    x0 = np.array([0.7, -1.1])
    f = m.forecast(x0[None, :])
    for h in range(1, 7):
        ph = np.linalg.matrix_power(PHI, h)
        want = np.vstack([np.zeros((1, 2)), ph.T])
        err = max(err, float(np.max(np.abs(m.coefficients[h] - want))))
        err = max(err, rel(f.states[h - 1], ph @ x0))
    return max(err, float(np.max(np.abs(f.t - 0.5 * np.arange(1, 7)))))


# =========================================================================== baselines
@oracle(0.0, "Persistence: forecast = the last window sample repeated, t = dt·(1..H)")
def baseline_persistence():
    y = noisy_ar(50, 4, d=2)
    m = sindy.baselines.Persistence().fit(y, dt=0.2)
    f = m.forecast(y[-1:], steps=7)
    return max(float(np.max(np.abs(f.states - np.tile(y[-1], (7, 1))))),
               float(np.max(np.abs(f.t - 0.2 * np.arange(1, 8)))))


@oracle(1e-9, "LinearAR(order=3, alpha=0.7) on two noisy 2-D trajectories: coefficients = "
              "ridge closed form (AᵀA + α diag(0, 1, …, 1))⁻¹AᵀY on per-trajectory windows "
              "(intercept unpenalized); 10-step forecast = own recursion")
def baseline_linear_ar_ridge():
    y1, y2 = noisy_ar(70, 5, d=2), noisy_ar(55, 6, d=2) + [1.0, -2.0]
    m = sindy.baselines.LinearAR(order=3, alpha=0.7).fit([y1, y2], dt=0.1)
    zs, ts = zip(*(own_windows(y, 3) for y in (y1, y2)))
    z, tg = np.vstack(zs), np.vstack(ts)
    a = np.hstack([np.ones((z.shape[0], 1)), z])
    pen = 0.7 * np.diag([0.0] + [1.0] * z.shape[1])
    w = np.linalg.solve(a.T @ a + pen, a.T @ tg)
    err = rel(m.coefficients(), w)
    hist = [y2[-3], y2[-2], y2[-1]]
    want = []
    for _ in range(10):
        zz = np.concatenate([[1.0], hist[-1], hist[-2], hist[-3]])
        hist.append(zz @ w)
        want.append(hist[-1])
    f = m.forecast(y2[-3:], steps=10)
    return max(err, rel(f.states, np.array(want)))


# =========================================================================== context
A_AFF = np.array([[-0.2, 1.3], [-1.1, -0.1]])
B_AFF = np.array([0.4, -0.2])


def affine_traj(t, x0=(1.0, 0.0)):
    """x' = A x + b by expm of the augmented matrix [[A, b], [0, 0]]."""
    m = np.zeros((3, 3))
    m[:2, :2], m[:2, 2] = A_AFF, B_AFF
    z0 = np.r_[x0, 1.0]
    return np.stack([(expm(m * (ti - t[0])) @ z0)[:2] for ti in t])


def own_fd(x, h):
    """Second-order central differences, second-order one-sided at both ends."""
    d = np.empty_like(x)
    d[1:-1] = (x[2:] - x[:-2]) / (2 * h)
    d[0] = (-3 * x[0] + 4 * x[1] - x[2]) / (2 * h)
    d[-1] = (3 * x[-1] - 4 * x[-2] + x[-3]) / (2 * h)
    return d


@oracle(1e-8, "sindy.forecasting.forecast(context, H, t=t0+dt·k, Polynomial(1), threshold 0): equals "
              "'own FD + own lstsq on the context, then expm from its last state', at absolute "
              "times t_last + dt·(1..H)")
def context_state_forecast():
    h, t0 = 0.05, 3.7
    tt = t0 + h * np.arange(160)
    x = affine_traj(tt)
    lib, opt = lin(0.0)
    out = sindy.forecasting.forecast(x, 30, t=tt, library=lib, optimizer=opt)
    th = np.hstack([np.ones((160, 1)), x])
    xi = np.linalg.lstsq(th, own_fd(x, h), rcond=None)[0]        # (3, 2): [b; Aᵀ]
    m = np.zeros((3, 3))
    m[:2, :2], m[:2, 2] = xi[1:].T, xi[0]
    want = np.stack([(expm(m * h * j) @ np.r_[x[-1], 1.0])[:2] for j in range(1, 31)])
    err = rel(out.states, want)
    err = max(err, rel(out.model.coefficients(), xi))
    return max(err, float(np.max(np.abs(out.t - (tt[-1] + h * np.arange(1, 31))))))


@oracle(1e-9, "sindy.forecasting.forecast(context, H, kind='history', lags=2, Polynomial(1), threshold 0): "
              "equals own windows + own lstsq + own recursion from the last 2 samples, at "
              "times t_last + dt·(1..H)")
def context_history_forecast():
    y = oscillator(200)[:, None] + 0.01 * np.random.default_rng(7).standard_normal((200, 1))
    lib, opt = lin(0.0)
    out = sindy.forecasting.forecast(y, 25, dt=DT_OSC, kind="history", lags=2, library=lib, optimizer=opt)
    z, tg = own_windows(y, 2)
    w = np.linalg.lstsq(np.hstack([np.ones((z.shape[0], 1)), z]), tg, rcond=None)[0]
    hist = [y[-2], y[-1]]
    want = []
    for _ in range(25):
        hist.append(np.concatenate([[1.0], hist[-1], hist[-2]]) @ w)
        want.append(hist[-1])
    err = rel(out.states, np.array(want))
    return max(err, float(np.max(np.abs(out.t - DT_OSC * (199 + np.arange(1, 26))))))


@oracle(0.0, "context forecast is a function of the context only: identical states for a "
             "context cut from series with different futures, and a batch member equals its "
             "single-context forecast (tune=False and tune=True)")
def context_invariance():
    h = 0.05
    tt = h * np.arange(300)
    x = affine_traj(tt)
    x2 = x.copy()
    x2[200:] += 0.5                                   # a different future after the context
    err = 0.0
    for tune in (False, True):
        a = sindy.forecasting.forecast(x[:200], 20, dt=h, tune=tune)
        b = sindy.forecasting.forecast(x2[:200], 20, dt=h, tune=tune)
        c = sindy.forecasting.forecast([x2[:200], x[50:250]], 20, dt=h, tune=tune)
        err = max(err, float(np.max(np.abs(a.states - b.states))),
                  float(np.max(np.abs(a.states - c[0].states))),
                  float(np.max(np.abs(a.t - c[0].t))))
    return err


# =========================================================================== selection
DT = 0.01
N_SEL = 1000


def weak(t, x):
    return [-0.05 * x[0] + 2 * x[1], -2 * x[0] - 0.05 * x[1] + 0.08 * x[0] ** 3]


def rk4_traj(f, x0, n, h, sub=20):
    """Own fixed-step RK4 with `sub` substeps per sample (reference trajectories)."""
    x = np.array(x0, dtype=float)
    out = [x.copy()]
    hh = h / sub
    for _ in range(n - 1):
        for _ in range(sub):
            k1 = np.asarray(f(0, x))
            k2 = np.asarray(f(0, x + 0.5 * hh * k1))
            k3 = np.asarray(f(0, x + 0.5 * hh * k2))
            k4 = np.asarray(f(0, x + hh * k3))
            x = x + hh / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(x.copy())
    return np.array(out)


X_WEAK = rk4_traj(weak, (1.0, 0.5), N_SEL, DT)
SEL_KW = dict(n_thresholds=4, degrees=(2, 3), n_bootstrap=0, horizons=(10, 25))


def fd_reach(order, d=1):
    """docs/guide/selection.md §1: max(interior half-width, d + order - 1 one-sided)."""
    width = 2 * ((d + 1) // 2) - 1 + order
    half = (width - 1) // 2
    return max(half, width - 1 - half, d + order - 1)


def expected_purge():
    """Default pool: FD(2), FD(4), SFD(w=7), SFD(w=15); reference SG(4, 4, iwindow) (reach 4);
    + 1 for the next-state target."""
    r = [fd_reach(2), fd_reach(4), 7 - 1 + fd_reach(2), 15 - 1 + fd_reach(2), 4]
    return max(r) + 1


def expected_block(n, valid_fraction=0.25, test_fraction=0.1, purge=None):
    """train | gap | valid | gap | test on raw indices (docs §1)."""
    p = expected_purge() if purge is None else purge
    n_te = int(math.floor(test_fraction * n))
    end = n - n_te - (p if n_te else 0)
    vstart = end - int(math.floor(valid_fraction * n))
    return {"train": (0, vstart - p), "gap1": (vstart - p, vstart), "valid": (vstart, end),
            "gap2": (end, n - n_te), "test": (n - n_te, n), "purge": p}


def tune_weak(x, **kw):
    opts = {**SEL_KW, "test_fraction": 0.1, "objective": "forecasting", **kw}
    return sindy.fit(x, dt=DT, tune=True, **opts)


def bump(x, a, b, eps):
    y = np.array(x, copy=True)
    y[a:b] += eps * (1 + np.arange(y.shape[1]))
    return y


def report_dict(rep):
    d = rep.as_dict()
    d.pop("wall_time")
    return json.dumps(d, sort_keys=True)


def coef_diff(ra, rb):
    """inf if the pools differ, else the max abs difference of every training coefficient."""
    if json.dumps(ra.as_dict()["pool"], sort_keys=True) != \
            json.dumps(rb.as_dict()["pool"], sort_keys=True):
        return np.inf
    if len(ra.coefficients) != len(rb.coefficients):
        return np.inf
    err = 0.0
    for ca, cb in zip(ra.coefficients, rb.coefficients):
        if len(ca) != len(cb):
            return np.inf
        for fa, fb in zip(ca, cb):
            err = max(err, float(np.max(np.abs(np.asarray(fa) - np.asarray(fb)))))
    return err


_BASE = {}


def base_run():
    if "m" not in _BASE:
        _BASE["m"] = tune_weak(X_WEAK)
    return _BASE["m"]


@oracle(0.0, "internal block split of one trajectory (n=1000, valid 0.25, test 0.1): purge = "
             "max documented reach over the default pool and the reference + 1 (= 17), and "
             "train / gap / valid / gap / test ranges follow the documented arithmetic")
def sel_split_ranges():
    rep = base_run().selection
    e = expected_block(N_SEL)
    f = rep.split["folds"][-1]
    got = {"train": [(s["start"], s["stop"]) for s in f["train"]],
           "valid": [(u[0]["start"], u[0]["stop"]) for u in f["valid"]],
           "gap": sorted((s["start"], s["stop"]) for s in f["gap"]),
           "test": [(s["start"], s["stop"]) for s in rep.split["test"]],
           "purge": rep.split["purge"]}
    want = {"train": [e["train"]], "valid": [e["valid"]], "gap": sorted([e["gap1"], e["gap2"]]),
            "test": [e["test"]], "purge": e["purge"]}
    return float(sum(got[k] != want[k] for k in want))


@oracle(0.0, "leakage, internal split: perturbing the validation block (own ranges) never "
             "changes the pool configs or any candidate's training coefficients")
def sel_leak_internal_valid():
    e = expected_block(N_SEL)
    a = base_run().selection
    b = tune_weak(bump(X_WEAK, *e["valid"], 0.2)).selection
    return coef_diff(a, b)


@oracle(0.0, "leakage, internal split: perturbing both purge gaps (own ranges) changes "
             "nothing: identical report and final coefficients")
def sel_leak_internal_gap():
    e = expected_block(N_SEL)
    a = base_run()
    x = bump(bump(X_WEAK, *e["gap1"], 1.0), *e["gap2"], 1.0)
    b = tune_weak(x)
    return float(report_dict(a.selection) != report_dict(b.selection)) + \
        float(np.max(np.abs(a.coefficients() - b.coefficients())))


@oracle(0.0, "leakage, sealed tail (test_fraction=0.1): perturbing the test samples (own "
             "range) changes nothing in the selection or the final model")
def sel_leak_internal_test():
    e = expected_block(N_SEL)
    a = base_run()
    b = tune_weak(bump(X_WEAK, *e["test"], 1.0))
    return float(report_dict(a.selection) != report_dict(b.selection)) + \
        float(np.max(np.abs(a.coefficients() - b.coefficients())))


def build(cfg):
    return sindy.SINDy(sindy.libraries.from_params(cfg["library"]),
                       sindy.optimizers.from_params(cfg["optimizer"]),
                       sindy.differentiation.from_params(cfg["differentiation"]))


@oracle(1e-12, "refit=True (internal split) equals SINDy(chosen config).fit on exactly "
               "[train, valid] as two segments (own ranges; gap and test excluded)")
def sel_refit_internal():
    m = base_run()
    e = expected_block(N_SEL)
    cfg = m.selection.pool[m.selection.chosen]
    o = build(cfg).fit([X_WEAK[slice(*e["train"])], X_WEAK[slice(*e["valid"])]], dt=DT)
    return rel(m.coefficients(), o.coefficients())


def explicit_data():
    tr = [rk4_traj(weak, x0, 400, DT) for x0 in ((1.0, 0.5), (-0.8, 0.2))]
    va = [rk4_traj(weak, x0, 300, DT) for x0 in ((0.4, -1.0), (1.2, 1.0))]
    return tr, va


def tune_explicit(tr, va):
    return sindy.fit(tr, dt=DT, tune=True, objective="discovery", validation=va,
                     **{**SEL_KW, "n_thresholds": 5})


@oracle(0.0, "leakage, explicit validation trajectories: perturbing them never changes the "
             "pool configs or any candidate's training coefficients")
def sel_leak_explicit_valid():
    tr, va = explicit_data()
    a = tune_explicit(tr, va).selection
    b = tune_explicit(tr, [v + 0.1 * np.sin(np.arange(v.shape[0]))[:, None] for v in va]).selection
    return coef_diff(a, b)


@oracle(1e-12, "refit=True with validation= equals SINDy(chosen config).fit on the training "
               "plus the validation trajectories")
def sel_refit_explicit():
    tr, va = explicit_data()
    m = tune_explicit(tr, va)
    cfg = m.selection.pool[m.selection.chosen]
    o = build(cfg).fit(tr + va, dt=DT)
    return rel(m.coefficients(), o.coefficients())


def own_rule(table, col, rule, tol=0.05):
    """docs §4: best = argmin over finite, non-failed; eligible L <= L_best + max(margin, 1e-8);
    fewest active terms, then largest sparsity, then pool order."""
    loss = [float(r[col]) if r.get(col) is not None else np.nan for r in table]
    ok = [i for i, r in enumerate(table) if np.isfinite(loss[i]) and r.get("failed") is None]
    best = min(ok, key=lambda i: (loss[i], i))
    if rule == "tolerance":
        margin = tol * abs(loss[best])
    else:
        u = np.asarray(table[best][col + "_units"], dtype=float)
        margin = float(np.std(u, ddof=1) / np.sqrt(u.size))
    bound = loss[best] + max(margin, 1e-8)
    elig = [i for i in ok if loss[i] <= bound]

    def sp(i):
        v = table[i].get("sparsity")
        return float(v) if v is not None and np.isfinite(float(v)) else None
    return min(elig, key=lambda i: (table[i]["n_terms"], -(sp(i) if sp(i) is not None else 0.0),
                                    i)), len(elig)


@oracle(0.0, "tolerance rule (one validation unit; forecasting, discovery with the derivative "
             "criterion and discovery with the default simulation-error criterion): the chosen "
             "index equals the rule recomputed from the report table (5 % of |L_best|, floor "
             "1e-8; fewest terms, largest sparsity parameter, pool order); the fixture has "
             "several eligible candidates")
def sel_tolerance_rule():
    bad = 0.0
    # discovery legs: the derivative criterion pinned (pre-E1 rule) and the E1 default (rollout)
    for m, col in ((base_run(), "rollout"),
                   (tune_weak(X_WEAK, objective="discovery", test_fraction=0.0,
                              criterion="derivative"), "derivative"),
                   (tune_weak(X_WEAK, objective="discovery", test_fraction=0.0), "rollout")):
        if m.selection.criterion != col:
            return 1.0
        rep = m.selection
        want, n_el = own_rule(rep.table, col, "tolerance")
        bad += float(rep.rule != "tolerance") + float(rep.chosen != want) + float(n_el < 2)
    return bad


def noisy_weak(level, seed=11):
    rng = np.random.default_rng(seed)
    return X_WEAK + level * np.std(X_WEAK) * rng.standard_normal(X_WEAK.shape)


@oracle(1e-12, "one-standard-error rule (4 validation blocks, 5 % noise, discovery; derivative "
               "criterion pinned, then the default simulation-error criterion): the "
               "recorded SE equals std(unit losses of best, ddof=1)/√4 and the bound, the "
               "number of eligible candidates and the chosen index equal the rule recomputed "
               "from the table (on this fixture SE and SD select different candidates)")
def sel_one_se_rule():
    # criterion pinned (E1, D-0046: discovery now defaults to the rollout criterion); this oracle
    # checks the 1-SE mechanics on the derivative column, where the fixture separates SE and SD
    m = sindy.fit(noisy_weak(0.05), dt=DT, tune=True, objective="discovery", n_valid_blocks=4,
                  criterion="derivative", **{**SEL_KW, "n_thresholds": 8})
    rep = m.selection
    t = rep.table
    want, n_el = own_rule(t, "derivative", "1se")
    loss = [r["derivative"] for r in t]
    best = int(np.argmin(loss))
    u = np.asarray(t[best]["derivative_units"], dtype=float)
    se = float(np.std(u, ddof=1) / np.sqrt(u.size))
    sel = rep.selection
    bad = float(rep.rule != "1se") + float(rep.chosen != want) + float(u.size != 4) + \
        float(sel.get("n_eligible") != n_el) + abs(float(sel["se"]) - se) / se + \
        abs(float(sel["bound"]) - (loss[best] + max(se, 1e-8))) / abs(loss[best])
    # the same rule on the default (E1) criterion: simulation error over 10/25/50 steps
    m2 = sindy.fit(noisy_weak(0.05), dt=DT, tune=True, objective="discovery", n_valid_blocks=4,
                   **{**SEL_KW, "n_thresholds": 8})
    r2 = m2.selection
    t2 = r2.table
    want2, n_el2 = own_rule(t2, "rollout", "1se")
    loss2 = [r["rollout"] for r in t2]
    best2 = min((i for i, r in enumerate(t2) if np.isfinite(loss2[i]) and r.get("failed") is None),
                key=lambda i: (loss2[i], i))
    u2 = np.asarray(t2[best2]["rollout_units"], dtype=float)
    se2 = float(np.std(u2, ddof=1) / np.sqrt(u2.size))
    s2 = r2.selection
    return bad + float(r2.criterion != "rollout") + float(r2.rule != "1se") + \
        float(r2.chosen != want2) + float(u2.size != 4) + float(s2.get("n_eligible") != n_el2) + \
        abs(float(s2["se"]) - se2) / max(se2, 1e-300)


class Stiff:
    """A deliberately bad candidate: derivative targets ×1000, so its fitted model is ~1000×
    faster and RK4 on the sample grid (h·|λ| ≈ 20) diverges. Declares its reach."""
    reach = 2

    def apply(self, x, dt):
        return 1000.0 * own_fd(np.asarray(x, dtype=float), dt), np.asarray(x, dtype=float)

    def params(self):
        return {"type": "stiff_fixture"}


def monomials(names, x):
    """Own evaluation of Polynomial term names ('1', 'x0', 'x0^2 x1', ...)."""
    cols = []
    for nm in names:
        v = np.ones(x.shape[0])
        if nm != "1":
            for f in nm.split(" "):
                b, _, p = f.partition("^")
                v = v * x[:, int(b[1:])] ** (int(p) if p else 1)
        cols.append(v)
    return np.stack(cols, axis=1)


def own_rollout_score(names, coef, train, valid, h, horizons, n_origins=20):
    """docs §3 'rollout': origins evenly spaced (rounded linspace over 0..n-1-hmax, at most
    n_origins), RK4 on the sample grid, e_h = sqrt(mean_{k=1..h} mean_j ((x̂-x)/s_x,j)²) capped
    at 10, a rollout that becomes non-finite or leaves 1e3·max|x_train| charged 10; s_x = std of
    the training states (floored); score = mean over horizons of the mean over origins."""
    sx = np.std(train, axis=0)
    sx = np.maximum(sx, 1e-6 * np.max(sx) + 1e-12)
    bound = 1e3 * max(float(np.max(np.abs(train))), 1e-12)
    hmax = max(horizons)
    last = valid.shape[0] - 1 - hmax
    org = np.unique(np.round(np.linspace(0, last, min(n_origins, last + 1))).astype(int))

    def f(x):
        with np.errstate(all="ignore"):
            return monomials(names, np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)) @ coef
    per_h = np.zeros(len(horizons))
    for o in org:
        x = valid[o].astype(float)
        se, failed_at = [], None
        for k in range(1, hmax + 1):
            with np.errstate(all="ignore"):
                k1 = f(x[None])[0]
                k2 = f((x + 0.5 * h * k1)[None])[0]
                k3 = f((x + 0.5 * h * k2)[None])[0]
                k4 = f((x + h * k3)[None])[0]
                x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if failed_at is None and (not np.all(np.isfinite(x)) or np.max(np.abs(x)) > bound):
                failed_at = k
            se.append(np.mean(((x - valid[o + k]) / sx) ** 2) if failed_at is None else 100.0)
        for j, hz in enumerate(horizons):
            if failed_at is not None and failed_at <= hz:
                per_h[j] += 10.0
            else:
                per_h[j] += min(math.sqrt(np.mean(se[:hz])), 10.0)
    return float(np.mean(per_h / org.size))


@oracle(1e-9, "rollout criterion recomputed for every candidate of an explicit pool (STLSQ "
              "thresholds on Polynomial(3) plus a deliberately stiff candidate whose RK4 "
              "rollout diverges): own RK4, own features, training-std normalization, cap 10, "
              "failures charged 10; the stiff candidate must be charged (it fails)")
def sel_rollout_score():
    fd = sindy.FiniteDifference().params()
    pool = [{"differentiation": d, "library": sindy.Polynomial(3).params(),
             "optimizer": sindy.STLSQ(threshold=th, alpha=0.0).params(), "sparsity": th}
            for d in (fd, Stiff()) for th in (0.01, 0.1)]
    hz = (10, 25)
    m = sindy.fit(X_WEAK, dt=DT, tune=True, objective="forecasting", pool=pool,
                  n_bootstrap=0, horizons=hz)
    rep = m.selection
    p = rep.split["purge"]
    e = expected_block(N_SEL, test_fraction=0.0, purge=p)
    if p < max(fd_reach(2), 2, 4) + 1:
        return np.inf
    train, valid = X_WEAK[slice(*e["train"])], X_WEAK[slice(*e["valid"])]
    names = sindy.Polynomial(3).names(["x0", "x1"])
    err, failed = 0.0, 0
    for i, row in enumerate(rep.table):
        want = own_rollout_score(names, np.asarray(rep.coefficients[i][0]), train, valid, DT, hz)
        failed += want >= 10.0 - 1e-12
        err = max(err, abs(row["rollout"] - want) / max(abs(want), 1e-12))
    return err if failed >= 1 else np.inf


@oracle(0.0, "discovery selection on a clean system with small true coefficients (0.05, "
             "0.08; below the default threshold 0.1): exact support recovered")
def discovery_small_terms():
    m = sindy.fit(X_WEAK, dt=DT, tune=True, objective="discovery", degrees=(3,),
                  n_thresholds=5, n_bootstrap=0, horizons=(10, 25))
    names = m.term_names
    true = np.zeros((len(names), 2), dtype=bool)
    true[[names.index("x0"), names.index("x1")], 0] = True
    true[[names.index("x0"), names.index("x1"), names.index("x0^3")], 1] = True
    return float(np.sum(m.support() != true))


def main():
    RESULTS["_package"] = {"ok": True, "value": 0.0, "tol": 0.0, "what": sindy.__file__}
    for f in ORACLES:
        f()
    json.dump(RESULTS, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
