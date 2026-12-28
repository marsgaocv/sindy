"""Refinement and reference checks for the M7 registry systems (plan 8.2; docs/bench/SYSTEMS.md).

Each function returns plain numbers (JSON-serialisable). tests/bench/test_m7_registry.py asserts
on them; sindy-bench/tools/m7_registry_verify.py records them in
results/reports/m7_registry_verification.json. Independent of every fitter: only the generators,
NumPy and SciPy are used. Development seed 0 throughout.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from . import systems as S

SEED = 0
ODE_SYSTEMS = ("lorenz96", "fitzhugh_nagumo", "henon_heiles", "forced_duffing")
PDE_SYSTEMS = {"kdv": "kdv", "kuramoto_sivashinsky": "ks"}


def _ode_rhs(name: str):
    p = S.REGISTRY[name].defaults
    if name == "lorenz96":
        return lambda t, x: S._lorenz96_rhs(t, x, p["F"])
    if name == "fitzhugh_nagumo":
        return lambda t, x: S._fhn_rhs(t, x, p["a"], p["b"], p["eps"], p["I"])
    if name == "henon_heiles":
        return S._hh_rhs
    if name == "forced_duffing":            # training trajectory 0's input phases
        ph = S._ic_rng(SEED, "train", 100).uniform(0, 2 * np.pi, size=2)

        def rhs(t, x):
            u = np.sin(1.3 * t + ph[0]) + 0.5 * np.cos(2.9 * t + ph[1])
            return np.array([x[1], -p["delta"] * x[1] - p["alpha"] * x[0] - p["beta"] * x[0] ** 3
                             + u])
        return rhs
    raise KeyError(name)


def _ode_first_train(name: str, overrides: dict | None = None):
    p = S.REGISTRY[name].defaults
    d = S.generate(name, SEED, overrides)
    return p, d["t"], d["x_train"][0], d["dx_train"][0]


def _with_inputs(name: str, d: dict, split: str = "train") -> np.ndarray:
    """States with the known input columns appended (terms are exponents over [x, u])."""
    x = d[f"x_{split}"]
    return np.concatenate([x, d[f"u_{split}"]], axis=-1) if f"u_{split}" in d else x


def _eval_poly_truth(truth: dict, z: np.ndarray, dim: int | None = None) -> np.ndarray:
    """Polynomial truth on the rows of z (states, then any input columns); dim outputs."""
    out = np.zeros(z.shape[:-1] + (z.shape[-1] if dim is None else dim,))
    for (i, e), c in truth.items():
        out[..., i] += c * np.prod(z ** np.array(e), axis=-1)
    return out


def ode_truth_residual(name: str, overrides: dict | None = None) -> dict[str, float]:
    """Truth for the generation parameters (systems.truth_for) evaluated on the clean states
    (and known inputs) of every split vs the generator's recorded vector field."""
    d = S.generate(name, SEED, overrides)
    truth = S.truth_for(name, d["params"])
    r, m = 0.0, 0.0
    for split in ("train", "valid", "test"):
        dx = d[f"dx_{split}"]
        pred = _eval_poly_truth(truth, _with_inputs(name, d, split), dx.shape[-1])
        r, m = max(r, float(np.abs(pred - dx).max())), max(m, float(np.abs(dx).max()))
    return {"max_abs_residual": r, "max_abs_dx": m}


def ode_refinement(name: str) -> dict[str, Any]:
    """DOP853 tolerance refinement of the first training trajectory through the full generator
    (including any burn-in; adaptive solver: refining = tightening rtol = atol by decades).
    Reference: rtol = 3e-14 (SciPy's floor is 2.2e-14), atol = 1e-15. Reports the max-abs
    deviation of each tolerance from the reference over the whole default horizon, and the
    default tolerance's deviation relative to the state scale."""
    p, t, x_default, _ = _ode_first_train(name)
    ref = _ode_first_train(name, {"rtol": 3e-14, "atol": 1e-15})[2]
    tols = [1e-9, 1e-10, 1e-11, p["rtol"]]
    errs = [float(np.abs(_ode_first_train(name, {"rtol": tol, "atol": tol})[2] - ref).max())
            for tol in tols[:-1]]
    errs.append(float(np.abs(x_default - ref).max()))
    # sampled segment only: re-integrate from the generator's first sample at the reference
    # tolerance (separates the sampled-window error from chaotic amplification of burn-in error)
    seg = S._integrate(_ode_rhs(name), x_default[0], t, 3e-14, 1e-15)
    seg_dev = float(np.abs(x_default - seg).max())
    return {"tolerances": tols, "max_abs_dev_vs_ref": errs,
            "decade_ratios": [errs[k] / errs[k + 1] for k in range(len(errs) - 1)],
            "default_tolerance": p["rtol"], "state_scale": float(np.abs(ref).max()),
            "default_rel_dev": errs[-1] / float(np.abs(ref).max()),
            "segment_rel_dev": seg_dev / float(np.abs(ref).max()),
            "t_burn": float(p.get("t_burn", 0.0)),
            "horizon": float(t[-1])}


def ode_second_integrator(name: str, n: int = 201) -> dict[str, float]:
    """Implicit Radau (rtol = atol = 1e-12) on the first n samples vs the generator (DOP853)."""
    _, t, x, _ = _ode_first_train(name)
    sol = solve_ivp(_ode_rhs(name), (t[0], t[n - 1]), x[0], t_eval=t[:n], method="Radau",
                    rtol=1e-12, atol=1e-12)
    return {"horizon": float(t[n - 1]), "max_abs_diff": float(np.abs(sol.y.T - x[:n]).max())}


def lorenz96_energy_budget() -> dict[str, float]:
    """The quadratic term of Lorenz-96 conserves E = sum x_i^2 / 2, so
    E(t) - E(0) = int_0^t (F sum x_i - sum x_i^2) ds. Both sides from the generated trajectory
    (integral by composite Simpson on the samples, error O(dt^4))."""
    p, t, x, _ = _ode_first_train("lorenz96")
    e = 0.5 * (x ** 2).sum(axis=1)
    g = p["F"] * x.sum(axis=1) - (x ** 2).sum(axis=1)
    m = (len(t) - 1) // 2 * 2                       # even number of intervals
    dt = t[1] - t[0]
    simpson = dt / 3 * (g[0] + g[m] + 4 * g[1:m:2].sum() + 2 * g[2:m:2].sum())
    lhs = e[m] - e[0]
    return {"delta_E": float(lhs), "integral": float(simpson),
            "rel_mismatch": float(abs(lhs - simpson) / abs(e).max()), "t": float(t[m])}


def forced_duffing_energy_balance() -> dict[str, float]:
    """E = y^2/2 + alpha x^2/2 + beta x^4/4 obeys dE/dt = -delta y^2 + u y, so
    E(t) - E(0) = int (u y - delta y^2) ds; both sides from the generated training trajectory
    and its sampled input (composite Simpson, O(dt^4))."""
    p = S.REGISTRY["forced_duffing"].defaults
    d = S.generate("forced_duffing", SEED)
    x, y, u, t = d["x_train"][0, :, 0], d["x_train"][0, :, 1], d["u_train"][0, :, 0], d["t"]
    e = y ** 2 / 2 + p["alpha"] * x ** 2 / 2 + p["beta"] * x ** 4 / 4
    g = u * y - p["delta"] * y ** 2
    m = (len(t) - 1) // 2 * 2
    dt = t[1] - t[0]
    simpson = dt / 3 * (g[0] + g[m] + 4 * g[1:m:2].sum() + 2 * g[2:m:2].sum())
    return {"delta_E": float(e[m] - e[0]), "integral": float(simpson),
            "rel_mismatch": float(abs(e[m] - e[0] - simpson) / np.abs(e).max()),
            "t": float(t[m])}


def henon_heiles_energy_drift() -> dict[str, float]:
    d = S.generate("henon_heiles", SEED)
    drift, e0 = 0.0, []
    for split in ("train", "valid", "test"):
        e = S.henon_heiles_energy(d[f"x_{split}"])
        drift = max(drift, float(np.abs(e - e[:, :1]).max()))
        e0 += [float(v) for v in e[:, 0]]
    return {"max_abs_energy_drift": drift, "initial_energies": e0,
            "horizon": float(d["t"][-1])}


def fhn_fixed_point() -> dict[str, Any]:
    """Unique equilibrium of FitzHugh-Nagumo: w = (v + a)/b and v - v^3/3 - (v + a)/b + I = 0.
    Checks that the generator rhs and the declared truth vanish there and that it is an
    unstable focus (positive Jacobian trace, positive determinant), consistent with the limit
    cycle observed in the data."""
    p = S.REGISTRY["fitzhugh_nagumo"].defaults
    a, b, eps, cur = p["a"], p["b"], p["eps"], p["I"]
    roots = np.roots([-1 / 3, 0.0, 1 - 1 / b, cur - a / b])
    v = float(roots[np.argmin(np.abs(roots.imag))].real)
    z = np.array([v, (v + a) / b])
    rhs = S._fhn_rhs(0.0, z, a, b, eps, cur)
    tr_ = _eval_poly_truth(S.REGISTRY["fitzhugh_nagumo"].truth, z[None])[0]
    jac = np.array([[1 - v * v, -1.0], [eps, -eps * b]])
    return {"fixed_point": z.tolist(), "rhs_norm": float(np.abs(rhs).max()),
            "truth_norm": float(np.abs(tr_).max()), "n_real_roots": int(np.sum(np.abs(roots.imag)
                                                                              < 1e-12)),
            "jacobian_trace": float(np.trace(jac)), "jacobian_det": float(np.linalg.det(jac))}


# ----------------------------------------------------------------------------- 1-D PDEs
def _pde_ic(name: str, n_points: int):
    """Training member 0's initial condition (seed SEED) on n_points of the default domain."""
    p = S.REGISTRY[name].defaults
    L = p["L"]
    x = -L / 2 + L * np.arange(n_points) / n_points
    rng = S._ic_rng(SEED, "train", 0)
    if name == "kdv":
        return x, S._kdv_ic(rng, x, L, p["n_solitons"])
    return x, S._ks_ic(rng, x, L, p["ic_modes"])


def pde_time_refinement(name: str) -> dict[str, Any]:
    """ETDRK4 step refinement at the default fine resolution over the full default horizon:
    final-time max-abs deviation at 2h, h (default), h/2 from a h/4 reference, and the
    observed orders log2(e(2h)/e(h)), log2(e(h)/e(h/2)) (theory: 4)."""
    p, key = S.REGISTRY[name].defaults, PDE_SYSTEMS[name]
    _, u0 = _pde_ic(name, p["n_fine"])
    t = np.array([0.0, (p["n_steps"] - 1) * p["dt"]])
    h = p["h"]
    end = {f: S.pde1d_solve(key, u0, p["L"], t, h * f)[0][-1] for f in (2.0, 1.0, 0.5, 0.25)}
    e = [float(np.abs(end[f] - end[0.25]).max()) for f in (2.0, 1.0, 0.5)]
    return {"h": [2 * h, h, h / 2], "ref_h": h / 4, "max_abs_dev": e,
            "observed_orders": [float(np.log2(e[0] / e[1])), float(np.log2(e[1] / e[2]))],
            "default_rel_dev": e[1] / float(np.abs(end[0.25]).max()), "horizon": float(t[-1])}


def pde_space_refinement(name: str) -> dict[str, float]:
    """Spatial refinement: solve on n_fine (default) and 2 n_fine from the same IC function,
    compare the final fields on the default output grid (n points)."""
    p, key = S.REGISTRY[name].defaults, PDE_SYSTEMS[name]
    t = np.array([0.0, (p["n_steps"] - 1) * p["dt"]])
    out = {}
    for m in (p["n_fine"], 2 * p["n_fine"]):
        _, u0 = _pde_ic(name, m)
        out[m] = S.pde1d_solve(key, u0, p["L"], t, p["h"])[0][-1][:: m // p["n"]]
    d = float(np.abs(out[p["n_fine"]] - out[2 * p["n_fine"]]).max())
    return {"n_fine": p["n_fine"], "n_fine_x2": 2 * p["n_fine"], "max_abs_diff_on_output": d,
            "rel_diff": d / float(np.abs(out[2 * p["n_fine"]]).max()), "horizon": float(t[-1])}


def pde_truth_residual(name: str) -> dict[str, float]:
    """Declared truth in the canonical PDE basis evaluated on the clean OUTPUT grid (spectral
    derivatives of the subsampled field, i.e. what a resolved library sees) vs the recorded u_t
    (exact rhs on the fine grid, subsampled). Measures output-grid resolution too."""
    d = S.generate(name, SEED)
    u, ut = d["x_train"][0, :, :, 0], d["dx_train"][0, :, :, 0]
    x = d["grid_0"]
    n, L = x.size, (x[1] - x[0]) * x.size
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    uh = np.fft.rfft(u, axis=1)
    der = {m: np.fft.irfft((1j * k) ** m * uh, n=n, axis=1) for m in range(5)}
    pred = np.zeros_like(u)
    for (_, (_, f, alpha, c)), coef in S.REGISTRY[name].truth.items():
        term = u ** f[0]
        if c >= 0:
            term = term * der[alpha[0]]
        pred += coef * term
    r = float(np.abs(pred - ut).max())
    return {"max_abs_residual": r, "rel_residual": r / float(np.abs(ut).max()), "n": int(n)}


def kdv_soliton_reference() -> dict[str, float]:
    """Exact single-soliton solution (c = 1.7, x0 = -3; periodised) against the solver at the
    default resolution, step and horizon (independent closed-form reference)."""
    p = S.REGISTRY["kdv"].defaults
    L, n = p["L"], p["n_fine"]
    x = -L / 2 + L * np.arange(n) / n
    t = np.arange(p["n_steps"]) * p["dt"]
    u, ut = S.pde1d_solve("kdv", S.kdv_soliton(x, 0.0, 1.7, -3.0, L), L, t, p["h"])
    ex = np.stack([S.kdv_soliton(x, tt, 1.7, -3.0, L) for tt in t])
    eps = 1e-5
    ex_t = (S.kdv_soliton(x, t[-1] + eps, 1.7, -3.0, L) -
            S.kdv_soliton(x, t[-1] - eps, 1.7, -3.0, L)) / (2 * eps)
    return {"max_abs_err": float(np.abs(u - ex).max()), "amplitude": 0.85,
            "ut_max_abs_err_final": float(np.abs(ut[-1] - ex_t).max()), "horizon": float(t[-1])}


def kdv_invariants() -> dict[str, Any]:
    """Mass int u, momentum int u^2 and Hamiltonian int (u_x^2/2 - u^3) of the generated
    two-soliton training field (output grid, spectral u_x); all three are conserved by KdV."""
    d = S.generate("kdv", SEED)
    u = d["x_train"][0, :, :, 0]
    x = d["grid_0"]
    n, dx = x.size, x[1] - x[0]
    k = 2 * np.pi * np.fft.rfftfreq(n, d=dx)
    ux = np.fft.irfft(1j * k * np.fft.rfft(u, axis=1), n=n, axis=1)
    inv = {"mass": u.sum(1) * dx, "momentum": (u ** 2).sum(1) * dx,
           "hamiltonian": (ux ** 2 / 2 - u ** 3).sum(1) * dx}
    return {nm: {"initial": float(v[0]), "max_abs_drift": float(np.abs(v - v[0]).max())}
            for nm, v in inv.items()}


def ks_second_integrator(n: int = 128, horizon: float = 10.0) -> dict[str, float]:
    """The same dealiased Fourier semi-discretization integrated by DOP853 (rtol = atol = 1e-11)
    against ETDRK4 (default h) from training IC 0 on a coarser n-point grid (keeps the
    explicit integrator's k^4 stiffness affordable; checks the time integrator, not the grid);
    also the mean (mass) of the generated field, conserved by KS."""
    p = S.REGISTRY["kuramoto_sivashinsky"].defaults
    L = p["L"]
    _, u0 = _pde_ic("kuramoto_sivashinsky", n)
    k, lin, nonlinear, _ = S.pde1d_spectral_ops("ks", n, L)
    nk = len(k)

    def f(_t, y):
        uh = y[:nk] + 1j * y[nk:]
        du = lin * uh + nonlinear(uh)
        return np.concatenate([du.real, du.imag])
    uh0 = np.fft.rfft(u0)
    tt = np.array([0.0, horizon / 2, horizon])
    sol = solve_ivp(f, (0.0, horizon), np.concatenate([uh0.real, uh0.imag]), t_eval=tt,
                    method="DOP853", rtol=1e-11, atol=1e-11)
    ud = np.fft.irfft(sol.y[:nk] + 1j * sol.y[nk:], n=n, axis=0).T
    ue = S.pde1d_solve("ks", u0, L, tt, p["h"])[0]
    um = S.generate("kuramoto_sivashinsky", SEED)["x_train"][0, :, :, 0].mean(axis=1)
    return {"n": n, "horizon": horizon, "max_abs_diff": float(np.abs(ud - ue).max()),
            "mean_drift_generated": float(np.abs(um - um[0]).max())}


# Parameter overrides whose truth is recomputed (systems.truth_for); the recomputed truth must
# reproduce the vector field of data generated with the override.
OVERRIDE_CASES = (
    ("oscillator", {"damping": 0.3, "omega": 1.5}),
    ("lorenz", {"sigma": 12.0, "rho": 35.0, "beta": 2.0, "n_steps": 500}),
    ("henon", {"a": 1.2, "b": 0.25}),
    ("lorenz96", {"F": 10.0, "n_steps": 300}),
    ("fitzhugh_nagumo", {"a": 0.8, "b": 0.7, "eps": 0.1, "I": 0.3, "n_steps": 1000}),
    ("forced_duffing", {"delta": 0.1, "alpha": 0.5, "beta": 2.0, "n_steps": 500}),
)
