"""System registry and data generators (independent of every fitter).

Each system registers its equations, canonical basis and true coefficients, units, parameter
and initial-condition distributions, solver tolerances, sampling, and allowed tasks. Clean
latent data is generated here; observation noise is applied separately (``observe``).

Term conventions (canonical basis used by the scorer)
* ODE polynomial terms: exponent tuples over the D state variables, e.g. (1, 1, 0) = x*y.
* 1-D scalar PDE terms: ("pde", a, k) = u^a * d^k u / dx^k for k >= 1, and u^a for k = 0.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
from typing import Any, Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

GENERATOR_VERSION = "gen-v1"


@dataclasses.dataclass
class System:
    name: str
    kind: str                      # "ode" | "pde1d" | "map" (M4)
    dim: int
    state_names: list[str]
    truth: dict[tuple[int, tuple], float]   # (output index, term) -> coefficient
    defaults: dict[str, Any]
    generate: Callable[..., dict[str, np.ndarray]]
    tasks: list[str]
    description: str
    units: str = "dimensionless"
    known_limitations: str = ""
    member_truth: Callable[..., list] | None = None   # M5b PDE systems: params -> truth per member
    # M7 (truth under parameter overrides; see truth_for): parameters the truth depends on, and
    # an optional params -> truth recomputation. Every other default must be truth-neutral.
    truth_params: tuple[str, ...] = ()
    truth_fn: Callable[..., dict] | None = None


# ----------------------------------------------------------------------------- ODE helpers
def _ic_rng(seed: int, split: str, k: int) -> np.random.Generator:
    return np.random.default_rng([seed, {"train": 0, "valid": 1, "test": 2}[split], k])


def _integrate(rhs, x0, t, rtol, atol, method="DOP853"):
    sol = solve_ivp(rhs, (t[0], t[-1]), x0, t_eval=t, method=method, rtol=rtol, atol=atol)
    if not sol.success or sol.y.shape[1] != len(t):
        raise RuntimeError(f"generator integration failed: {sol.message}")
    return sol.y.T


def _ode_splits(rhs, ic_sampler, p, seed):
    t = np.arange(p["n_steps"]) * p["dt"]
    out: dict[str, Any] = {"t": t}
    for split in ("train", "valid", "test"):
        xs, dxs = [], []
        for k in range(p[f"n_{split}"]):
            x0 = ic_sampler(_ic_rng(seed, split, k))
            x = _integrate(rhs, x0, t, p["rtol"], p["atol"])
            xs.append(x)
            dxs.append(np.array([rhs(0.0, xi) for xi in x]))
        out[f"x_{split}"] = np.stack(xs)          # (B, T, D)
        out[f"dx_{split}"] = np.stack(dxs)        # true derivatives (evaluator only)
    return out


# ----------------------------------------------------------------------------- oscillator
def _osc_generate(p, seed):
    a, w = p["damping"], p["omega"]
    A = np.array([[-a, w], [-w, -a]])
    t = np.arange(p["n_steps"]) * p["dt"]
    out: dict[str, Any] = {"t": t}
    for split in ("train", "valid", "test"):
        xs = []
        for k in range(p[f"n_{split}"]):
            x0 = _ic_rng(seed, split, k).uniform(-2, 2, size=2)
            xs.append(np.stack([expm(A * ti) @ x0 for ti in t]))   # exact analytic solution
        x = np.stack(xs)
        out[f"x_{split}"] = x
        out[f"dx_{split}"] = x @ A.T
    return out


OSCILLATOR = System(
    name="oscillator", kind="ode", dim=2, state_names=["x", "y"],
    truth={(0, (1, 0)): -0.1, (0, (0, 1)): 2.0, (1, (1, 0)): -2.0, (1, (0, 1)): -0.1},
    defaults=dict(damping=0.1, omega=2.0, dt=0.01, n_steps=1000, n_train=1, n_valid=1, n_test=2),
    generate=_osc_generate, tasks=["discovery", "forecasting", "timing"],
    description="damped linear oscillator dx=-0.1x+2y, dy=-2x-0.1y; exact solution via expm; "
                "ICs uniform in [-2,2]^2",
)


# ----------------------------------------------------------------------------- lorenz
def _lorenz_generate(p, seed):
    s, r, b = p["sigma"], p["rho"], p["beta"]

    def rhs(_t, x):
        return np.array([s * (x[1] - x[0]), x[0] * (r - x[2]) - x[1], x[0] * x[1] - b * x[2]])

    def ic(rng):
        return np.array([rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(10, 40)])
    return _ode_splits(rhs, ic, p, seed)


LORENZ = System(
    name="lorenz", kind="ode", dim=3, state_names=["x", "y", "z"],
    truth={(0, (1, 0, 0)): -10.0, (0, (0, 1, 0)): 10.0,
           (1, (1, 0, 0)): 28.0, (1, (0, 1, 0)): -1.0, (1, (1, 0, 1)): -1.0,
           (2, (1, 1, 0)): 1.0, (2, (0, 0, 1)): -8.0 / 3.0},
    defaults=dict(sigma=10.0, rho=28.0, beta=8.0 / 3.0, dt=0.002, n_steps=5000, n_train=1,
                  n_valid=1, n_test=2, rtol=1e-12, atol=1e-12),
    generate=_lorenz_generate, tasks=["discovery", "forecasting", "timing"],
    description="Lorenz-63 (10, 28, 8/3); DOP853 rtol=atol=1e-12; ICs uniform in "
                "[-15,15]x[-15,15]x[10,40]",
    known_limitations="chaotic: long-horizon pointwise forecasts are not meaningful; use VPT",
)


# ----------------------------------------------------------------------------- burgers
def _burgers_solve(nu, L, nx_fine, t, ic):
    x = -L / 2 + L * np.arange(nx_fine) / nx_fine
    k = 2 * np.pi * np.fft.rfftfreq(nx_fine, d=L / nx_fine)
    # 2/3-rule dealiasing of the nonlinear term
    mask = np.abs(k) < (2 / 3) * k.max()

    def rhs(_t, uh_ri):
        uh = uh_ri[: len(k)] + 1j * uh_ri[len(k):]
        u = np.fft.irfft(uh, n=nx_fine)
        ux = np.fft.irfft(1j * k * uh, n=nx_fine)
        nl = np.fft.rfft(u * ux) * mask
        duh = -nl - nu * k ** 2 * uh
        return np.concatenate([duh.real, duh.imag])
    uh0 = np.fft.rfft(ic(x))
    sol = solve_ivp(rhs, (t[0], t[-1]), np.concatenate([uh0.real, uh0.imag]), t_eval=t,
                    method="DOP853", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    uh = sol.y[: len(k)] + 1j * sol.y[len(k):]
    u = np.fft.irfft(uh, n=nx_fine, axis=0).T            # (T, nx_fine)
    ux = np.fft.irfft(1j * k[:, None] * uh, n=nx_fine, axis=0).T
    uxx = np.fft.irfft(-(k ** 2)[:, None] * uh, n=nx_fine, axis=0).T
    return x, u, ux, uxx


def _burgers_generate(p, seed):
    t = np.arange(p["n_steps"]) * p["dt"]
    out: dict[str, Any] = {"t": t}
    stride = p["nx_fine"] // p["nx"]
    for split in ("train", "valid", "test"):
        us, dus = [], []
        for kk in range(p[f"n_{split}"]):
            rng = _ic_rng(seed, split, kk)
            c, w = rng.uniform(-3, 3), rng.uniform(0.7, 1.3)
            x, u, ux, uxx = _burgers_solve(p["nu"], p["L"], p["nx_fine"], t,
                                           lambda xx: np.exp(-((xx - c) / w) ** 2))
            u, ux, uxx = u[:, ::stride], ux[:, ::stride], uxx[:, ::stride]
            us.append(u[..., None])                              # (T, X, 1)
            dus.append((-u * ux + p["nu"] * uxx)[..., None])
        out[f"x_{split}"] = np.stack(us)                         # (B, T, X, 1)
        out[f"dx_{split}"] = np.stack(dus)
    out["x_grid"] = x[::stride]
    return out


BURGERS_SMALL = System(
    name="burgers_small", kind="pde1d", dim=1, state_names=["u"],
    truth={(0, ("pde", 1, 1)): -1.0, (0, ("pde", 0, 2)): 0.1},
    defaults=dict(nu=0.1, L=16.0, nx=256, nx_fine=512, dt=0.1, n_steps=101, n_train=1,
                  n_valid=1, n_test=2),
    generate=_burgers_generate, tasks=["discovery", "forecasting", "timing"],
    description="viscous Burgers u_t=-u u_x+0.1 u_xx on periodic [-8,8), 256 points (spectral "
                "solve on 512, dealiased, DOP853 rtol=1e-10), Gaussian IC exp(-((x-c)/w)^2), "
                "c~U(-3,3), w~U(0.7,1.3)",
    known_limitations="periodic domain; the classic PySINDy burgers.mat uses a different solver",
)

REGISTRY = {s.name: s for s in (OSCILLATOR, LORENZ, BURGERS_SMALL)}


# ----------------------------------------------------------------------------- more ODEs (M3)
def _poly_system(name, dim, names, terms, ic_low, ic_high, defaults, description, limits=""):
    """A polynomial ODE x_i' = sum_terms c * prod_j x_j^e_j, integrated with DOP853."""
    def gen(p, seed):
        def rhs(_t, x):
            out = np.zeros(dim)
            for (i, e), c in terms.items():
                out[i] += c * np.prod(np.power(x, e))
            return out

        def ic(rng):
            return rng.uniform(ic_low, ic_high)
        return _ode_splits(rhs, ic, p, seed)
    base = dict(n_train=1, n_valid=1, n_test=2, rtol=1e-12, atol=1e-12)
    return System(name=name, kind="ode", dim=dim, state_names=names,
                  truth={k: v for k, v in terms.items()}, defaults={**base, **defaults},
                  generate=gen, tasks=["discovery", "forecasting", "timing"],
                  description=description, known_limitations=limits)


CUBIC_OSCILLATOR = _poly_system(
    "cubic_oscillator", 2, ["x", "y"],
    {(0, (3, 0)): -0.1, (0, (0, 3)): 2.0, (1, (3, 0)): -2.0, (1, (0, 3)): -0.1},
    np.array([-2.0, -2.0]), np.array([2.0, 2.0]), dict(dt=0.01, n_steps=2500),
    "cubic damped oscillator x'=-0.1x^3+2y^3, y'=-2x^3-0.1y^3 (Brunton et al. 2016)")
VAN_DER_POL = _poly_system(
    "van_der_pol", 2, ["x", "y"],
    {(0, (0, 1)): 1.0, (1, (1, 0)): -1.0, (1, (0, 1)): 0.5, (1, (2, 1)): -0.5},
    np.array([-2.0, -2.0]), np.array([2.0, 2.0]), dict(dt=0.01, n_steps=2000),
    "Van der Pol mu=0.5: x'=y, y'=-x+0.5y-0.5x^2y")
DUFFING = _poly_system(
    "duffing", 2, ["x", "y"],
    {(0, (0, 1)): 1.0, (1, (0, 1)): -0.2, (1, (1, 0)): -1.0, (1, (3, 0)): -1.0},
    np.array([-1.5, -1.5]), np.array([1.5, 1.5]), dict(dt=0.01, n_steps=2000),
    "unforced Duffing x'=y, y'=-0.2y-x-x^3")
LOTKA_VOLTERRA = _poly_system(
    "lotka_volterra", 2, ["x", "y"],
    {(0, (1, 0)): 1.0, (0, (1, 1)): -0.5, (1, (1, 1)): 0.5, (1, (0, 1)): -1.0},
    np.array([0.5, 0.5]), np.array([3.0, 3.0]), dict(dt=0.01, n_steps=2000),
    "Lotka-Volterra x'=x-0.5xy, y'=0.5xy-y (positive ICs)")
HOPF = _poly_system(
    "hopf", 2, ["x", "y"],
    {(0, (1, 0)): 0.5, (0, (0, 1)): -1.0, (0, (3, 0)): -1.0, (0, (1, 2)): -1.0,
     (1, (1, 0)): 1.0, (1, (0, 1)): 0.5, (1, (2, 1)): -1.0, (1, (0, 3)): -1.0},
    np.array([-1.5, -1.5]), np.array([1.5, 1.5]), dict(dt=0.01, n_steps=2000),
    "Hopf normal form mu=0.5, omega=1: x'=0.5x-y-x(x^2+y^2), y'=x+0.5y-y(x^2+y^2)")
ROSSLER = _poly_system(
    "rossler", 3, ["x", "y", "z"],
    {(0, (0, 1, 0)): -1.0, (0, (0, 0, 1)): -1.0, (1, (1, 0, 0)): 1.0, (1, (0, 1, 0)): 0.2,
     (2, (0, 0, 0)): 0.2, (2, (1, 0, 1)): 1.0, (2, (0, 0, 1)): -5.7},
    np.array([-5.0, -5.0, 0.0]), np.array([5.0, 5.0, 1.0]), dict(dt=0.01, n_steps=5000),
    "Rossler (0.2, 0.2, 5.7): x'=-y-z, y'=x+0.2y, z'=0.2+z(x-5.7)",
    "chaotic: long-horizon pointwise forecasts are not meaningful; use VPT")


def _pendulum_generate(p, seed):
    def rhs(_t, x):
        return np.array([x[1], -np.sin(x[0]) - 0.1 * x[1]])

    def ic(rng):
        return np.array([rng.uniform(-2.0, 2.0), rng.uniform(-1.0, 1.0)])
    return _ode_splits(rhs, ic, p, seed)


PENDULUM = System(
    name="pendulum", kind="ode", dim=2, state_names=["theta", "omega"],
    # Fourier term ("sin", k, i) = sin(k * x_i); polynomial terms are exponent tuples.
    truth={(0, (0, 1)): 1.0, (1, ("sin", 1, 0)): -1.0, (1, (0, 1)): -0.1},
    defaults=dict(dt=0.01, n_steps=2000, n_train=1, n_valid=1, n_test=2, rtol=1e-12, atol=1e-12),
    generate=_pendulum_generate, tasks=["discovery", "forecasting", "timing"],
    description="damped pendulum theta'=omega, omega'=-sin(theta)-0.1 omega (needs a Fourier term)")

REGISTRY.update({s.name: s for s in (CUBIC_OSCILLATOR, VAN_DER_POL, DUFFING, LOTKA_VOLTERRA,
                                     HOPF, ROSSLER, PENDULUM)})


# ----------------------------------------------------------------------------- M4 systems
# Added at M4 (S6 differential for controlled and discrete paths). Existing systems and their
# data are unchanged (GENERATOR_VERSION stays gen-v1).
def _forced_u(t, seed, split, k):
    ph = _ic_rng(seed, split, 100 + k).uniform(0, 2 * np.pi, size=2)
    return (np.sin(1.3 * t + ph[0]) + 0.5 * np.cos(2.9 * t + ph[1]))[:, None]


def _forced_generate(p, seed):
    """x0' = -0.1 x0 + 2 x1, x1' = -2 x0 - 0.1 x1 + u, u(t) = sin(1.3t+a) + 0.5cos(2.9t+b) with
    per-trajectory phases. States from DOP853 with the analytic u(t); u sampled with x."""
    A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
    t = np.arange(p["n_steps"]) * p["dt"]
    out: dict[str, Any] = {"t": t}
    for split in ("train", "valid", "test"):
        xs, dxs, us = [], [], []
        for k in range(p[f"n_{split}"]):
            ph = _ic_rng(seed, split, 100 + k).uniform(0, 2 * np.pi, size=2)

            def rhs(tt, x, ph=ph):
                return A @ x + np.array([0.0, np.sin(1.3 * tt + ph[0]) + 0.5 * np.cos(2.9 * tt + ph[1])])
            x0 = _ic_rng(seed, split, k).uniform(-2, 2, size=2)
            x = _integrate(rhs, x0, t, p["rtol"], p["atol"])
            u = _forced_u(t, seed, split, k)
            xs.append(x); us.append(u)
            dxs.append(x @ A.T + u @ np.array([[0.0, 1.0]]))
        out[f"x_{split}"], out[f"dx_{split}"], out[f"u_{split}"] = map(np.stack, (xs, dxs, us))
    return out


FORCED_OSCILLATOR = System(
    name="forced_oscillator", kind="ode", dim=2, state_names=["x", "y"],
    # terms are exponents over [x0, x1, u0]
    truth={(0, (1, 0, 0)): -0.1, (0, (0, 1, 0)): 2.0, (1, (1, 0, 0)): -2.0,
           (1, (0, 1, 0)): -0.1, (1, (0, 0, 1)): 1.0},
    defaults=dict(dt=0.01, n_steps=1000, n_train=2, n_valid=1, n_test=2, rtol=1e-12, atol=1e-12),
    generate=_forced_generate, tasks=["discovery", "forecasting"],
    description="damped oscillator forced through x1 by a known control u(t) (CTL-01..05); "
                "data arrays u_train/u_valid/u_test (B, T, 1)")


def _henon_generate(p, seed):
    """Hénon map x' = 1 - a x^2 + y, y' = b x (exact polynomial map). ICs: small random states
    iterated `burn_in` steps onto the attractor."""
    a, b = p["a"], p["b"]

    def step(z):
        return np.array([1.0 - a * z[0] ** 2 + z[1], b * z[0]])
    t = np.arange(p["n_steps"], dtype=float)
    out: dict[str, Any] = {"t": t}
    for split in ("train", "valid", "test"):
        xs = []
        for k in range(p[f"n_{split}"]):
            z = _ic_rng(seed, split, k).uniform(-0.1, 0.1, size=2)
            for _ in range(p["burn_in"]):
                z = step(z)
            x = np.empty((p["n_steps"], 2)); x[0] = z
            for j in range(p["n_steps"] - 1):
                x[j + 1] = step(x[j])
            xs.append(x)
        x = np.stack(xs)
        out[f"x_{split}"] = x
        out[f"dx_{split}"] = np.stack([np.array([step(r) for r in xi]) for xi in x])  # next states
    return out


HENON = System(
    name="henon", kind="map", dim=2, state_names=["x", "y"],
    truth={(0, (0, 0)): 1.0, (0, (2, 0)): -1.4, (0, (0, 1)): 1.0, (1, (1, 0)): 0.3},
    defaults=dict(a=1.4, b=0.3, dt=1.0, n_steps=200, burn_in=100, n_train=2, n_valid=1, n_test=2,
                  rtol=0.0, atol=0.0),
    generate=_henon_generate, tasks=["discovery", "forecasting"],
    description="Hénon map (a=1.4, b=0.3), discrete time (DSC-*); 'derivative' targets are next "
                "states; forecasts are iterated maps",
    known_limitations="chaotic: iterated forecasts diverge after ~20-30 steps")

REGISTRY.update({s.name: s for s in (FORCED_OSCILLATOR, HENON)})


# ----------------------------------------------------------------------------- M5b PDE systems
# kind "pde": fields (B, T, *space, D) with explicit grid metadata (grid_0.. coordinates,
# periodic flags). Canonical PDE terms: ("pde", f, alpha, c) = (prod_j u_j^f_j) * d^alpha u_c,
# with alpha = () and c = -1 when there is no derivative factor. One test field per training
# member (same parameters, different initial condition) for derivative-level scoring.
def _burgers_nu_generate(p, seed):
    """Burgers with per-member viscosity: member k of every split uses nus[k % len(nus)]."""
    t = np.arange(p["n_steps"]) * p["dt"]
    out: dict[str, Any] = {"t": t}
    stride = p["nx_fine"] // p["nx"]
    nus = list(p["nus"])
    for split in ("train", "valid", "test"):
        us, dus = [], []
        for kk in range(len(nus)):
            rng = _ic_rng(seed, split, kk)
            c, w = rng.uniform(-3, 3), rng.uniform(0.7, 1.3)
            nu = float(nus[kk % len(nus)])
            x, u, ux, uxx = _burgers_solve(nu, p["L"], p["nx_fine"], t,
                                           lambda xx: np.exp(-((xx - c) / w) ** 2))
            u, ux, uxx = u[:, ::stride], ux[:, ::stride], uxx[:, ::stride]
            us.append(u[..., None])
            dus.append((-u * ux + nu * uxx)[..., None])
        out[f"x_{split}"] = np.stack(us)
        out[f"dx_{split}"] = np.stack(dus)
    out["grid_0"] = x[::stride]
    out["periodic"] = np.array([True])
    return out


def _burgers_truth(p):
    return [{(0, ("pde", (1,), (1,), 0)): -1.0, (0, ("pde", (0,), (2,), 0)): float(nu)}
            for nu in p["nus"]]


_BURGERS_PDE_DEFAULTS = dict(nus=[0.1], L=16.0, nx=256, nx_fine=512, dt=0.1, n_steps=101)
BURGERS_PDE = System(
    name="burgers_pde", kind="pde", dim=1, state_names=["u"],
    truth=_burgers_truth(_BURGERS_PDE_DEFAULTS)[0], defaults=dict(_BURGERS_PDE_DEFAULTS),
    generate=_burgers_nu_generate, tasks=["discovery"], member_truth=_burgers_truth,
    description="viscous Burgers u_t=-u u_x+nu u_xx on periodic [-8,8), 256 points (spectral "
                "solve on 512, 2/3 dealiased, DOP853 rtol=1e-10), Gaussian ICs; one member per "
                "entry of nus (default [0.1])",
    known_limitations="periodic domain; same solver as burgers_small (gen-v1)")
BURGERS_NU = System(
    name="burgers_nu", kind="pde", dim=1, state_names=["u"],
    truth=_burgers_truth({"nus": [0.1]})[0],
    defaults={**_BURGERS_PDE_DEFAULTS, "nus": [0.1, 0.2, 0.3]},
    generate=_burgers_nu_generate, tasks=["discovery"], member_truth=_burgers_truth,
    description="three Burgers trajectories with nu = 0.1, 0.2, 0.3 (common support "
                "{u u_x, u_xx}, varying coefficient); otherwise as burgers_pde",
    known_limitations="the shared mode cannot represent three viscosities (by design)")


def etdrk4_coefficients(lin: np.ndarray, h: float, n_contour: int = 32):
    """Kassam & Trefethen (2005) ETDRK4 coefficients for a diagonal linear operator `lin`,
    via a contour integral (avoids cancellation for small h*lin)."""
    e, e2 = np.exp(h * lin), np.exp(h * lin / 2)
    r = np.exp(1j * np.pi * (np.arange(1, n_contour + 1) - 0.5) / n_contour)
    lr = h * lin[..., None] + r
    q = h * np.real(np.mean((np.exp(lr / 2) - 1) / lr, axis=-1))
    f1 = h * np.real(np.mean((-4 - lr + np.exp(lr) * (4 - 3 * lr + lr ** 2)) / lr ** 3, axis=-1))
    f2 = h * np.real(np.mean((2 + lr + np.exp(lr) * (-2 + lr)) / lr ** 3, axis=-1))
    f3 = h * np.real(np.mean((-4 - 3 * lr - lr ** 2 + np.exp(lr) * (4 - lr)) / lr ** 3, axis=-1))
    return e, e2, q, f1, f2, f3


def lambda_omega_solve(u0, v0, L, t, d, beta, h):
    """Integrate the lambda-omega reaction-diffusion system on a periodic square
    (pseudo-spectral in space, ETDRK4 in time with step h; independent of every fitter):
        u_t = (1 - A^2) u + beta A^2 v + d lap u,  v_t = -beta A^2 u + (1 - A^2) v + d lap v.
    Returns u, v and their exact (spectral) time derivatives at the sample times t."""
    n = u0.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(n, d=L / n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    lin = -d * (kx ** 2 + ky ** 2)
    e, e2, q, f1, f2, f3 = etdrk4_coefficients(lin, h)

    def nonlin(uh, vh):
        u, v = np.real(np.fft.ifft2(uh)), np.real(np.fft.ifft2(vh))
        a2 = u * u + v * v
        return np.fft.fft2((1 - a2) * u + beta * a2 * v), np.fft.fft2(-beta * a2 * u + (1 - a2) * v)

    steps = np.rint(np.diff(t) / h).astype(int)
    if np.any(np.abs(steps * h - np.diff(t)) > 1e-9 * h):
        raise ValueError("sample interval must be a multiple of the solver step")
    w = [np.fft.fft2(u0), np.fft.fft2(v0)]
    us, vs, uts, vts = [], [], [], []

    def record(w):
        nu_, nv_ = nonlin(*w)
        us.append(np.real(np.fft.ifft2(w[0])))
        vs.append(np.real(np.fft.ifft2(w[1])))
        uts.append(np.real(np.fft.ifft2(lin * w[0] + nu_)))
        vts.append(np.real(np.fft.ifft2(lin * w[1] + nv_)))
    record(w)
    for m in steps:
        for _ in range(m):
            nw = nonlin(*w)
            a = [e2 * wi + q * ni for wi, ni in zip(w, nw)]
            na = nonlin(*a)
            b = [e2 * wi + q * ni for wi, ni in zip(w, na)]
            nb = nonlin(*b)
            c = [e2 * ai + q * (2 * nbi - ni) for ai, nbi, ni in zip(a, nb, nw)]
            nc = nonlin(*c)
            w = [e * wi + f1 * ni + 2 * f2 * (nai + nbi) + f3 * nci
                 for wi, ni, nai, nbi, nci in zip(w, nw, na, nb, nc)]
        record(w)
    return [np.stack(z) for z in (us, vs, uts, vts)]


def _lambda_omega_ic(rng, n, L, n_modes):
    """Smooth periodic random field per channel (Fourier modes |k| <= n_modes), scaled so that
    max |A| = 1 on a fixed 128 x 128 reference grid (the IC is the same function at every
    resolution n)."""
    coefs = [[(i, j, rng.standard_normal(), rng.uniform(0, 2 * np.pi))
              for i in range(-n_modes, n_modes + 1) for j in range(-n_modes, n_modes + 1)
              if (i, j) != (0, 0)] for _ in range(2)]

    def ev(m):
        x = L * np.arange(m) / m
        X, Y = np.meshgrid(x, x, indexing="ij")
        return [sum(a * np.cos(2 * np.pi * (i * X + j * Y) / L + ph) for i, j, a, ph in cs)
                for cs in coefs]
    ref = ev(128)
    amp = np.sqrt(ref[0] ** 2 + ref[1] ** 2).max()
    u, v = ev(n)
    return u / amp, v / amp


def _lambda_omega_generate(p, seed):
    t = np.arange(p["n_steps"]) * p["dt"]
    out: dict[str, Any] = {"t": t}
    stride = p["n_fine"] // p["n"]
    for split in ("train", "valid", "test"):
        xs, dxs = [], []
        for kk in range(p["n_members"]):
            rng = _ic_rng(seed, split, kk)
            u0, v0 = _lambda_omega_ic(rng, p["n_fine"], p["L"], p["ic_modes"])
            u, v, ut, vt = lambda_omega_solve(u0, v0, p["L"], t, p["d"], p["beta"], p["h"])
            sl = (slice(None), slice(None, None, stride), slice(None, None, stride))
            xs.append(np.stack([u[sl], v[sl]], axis=-1))
            dxs.append(np.stack([ut[sl], vt[sl]], axis=-1))
        out[f"x_{split}"] = np.stack(xs)                 # (B, T, X, Y, 2)
        out[f"dx_{split}"] = np.stack(dxs)
    x = -p["L"] / 2 + p["L"] * np.arange(p["n"]) / p["n"]
    out["grid_0"], out["grid_1"] = x, x.copy()
    out["periodic"] = np.array([True, True])
    return out


def _lambda_omega_truth(p):
    b, d = float(p["beta"]), float(p["d"])
    f = lambda e: ("pde", e, (), -1)                        # noqa: E731
    der = lambda a, c: ("pde", (0, 0), a, c)                # noqa: E731
    one = {(0, f((1, 0))): 1.0, (0, f((3, 0))): -1.0, (0, f((1, 2))): -1.0,
           (0, f((2, 1))): b, (0, f((0, 3))): b, (0, der((2, 0), 0)): d, (0, der((0, 2), 0)): d,
           (1, f((0, 1))): 1.0, (1, f((0, 3))): -1.0, (1, f((2, 1))): -1.0,
           (1, f((3, 0))): -b, (1, f((1, 2))): -b, (1, der((2, 0), 1)): d, (1, der((0, 2), 1)): d}
    return [dict(one) for _ in range(p["n_members"])]


_LO_DEFAULTS = dict(L=20.0, n=64, n_fine=128, d=0.1, beta=1.0, dt=0.05, n_steps=81, h=0.005,
                    ic_modes=2, n_members=1)
LAMBDA_OMEGA = System(
    name="lambda_omega", kind="pde", dim=2, state_names=["u", "v"],
    truth=_lambda_omega_truth(_LO_DEFAULTS)[0], defaults=dict(_LO_DEFAULTS),
    generate=_lambda_omega_generate, tasks=["discovery"], member_truth=_lambda_omega_truth,
    description="lambda-omega reaction-diffusion (beta=1, d=0.1) on periodic [-10,10)^2, 64x64 "
                "(pseudo-spectral ETDRK4 on 128x128, h=0.005, subsampled), smooth random "
                "periodic ICs (|k| <= 2 modes, max amplitude 1), t in [0, 4], dt=0.05",
    known_limitations="no dealiasing (cubic terms on 128^2; verified by refinement, "
                      "tests/bench/test_m5b_generators.py)")

REGISTRY.update({s.name: s for s in (BURGERS_PDE, BURGERS_NU, LAMBDA_OMEGA)})


# ----------------------------------------------------------------------------- M5c systems
# Added at M5c (parameterized libraries, LIB-17). Existing systems and their data are unchanged.
def _hopf_mu_generate(p, seed):
    """Hopf normal form with a per-member parameter: member k of every split uses
    mu = mus[k % len(mus)], x' = mu x - y - x(x^2+y^2), y' = x + mu y - y(x^2+y^2). The
    parameter is returned like a control, u_<split> = mu (B, T, 1), sampled with the states."""
    t = np.arange(p["n_steps"]) * p["dt"]
    out: dict[str, Any] = {"t": t}

    def rhs(_t, x, mu):
        r2 = x[0] ** 2 + x[1] ** 2
        return np.array([mu * x[0] - x[1] - x[0] * r2, x[0] + mu * x[1] - x[1] * r2])
    for split in ("train", "valid", "test"):
        xs, dxs, us = [], [], []
        for k in range(p[f"n_{split}"]):
            mu = float(p["mus"][k % len(p["mus"])])
            x0 = _ic_rng(seed, split, k).uniform(-1.5, 1.5, size=2)
            x = _integrate(lambda tt, z, mu=mu: rhs(tt, z, mu), x0, t, p["rtol"], p["atol"])
            xs.append(x)
            dxs.append(np.array([rhs(0.0, xi, mu) for xi in x]))
            us.append(np.full((t.size, 1), mu))
        out[f"x_{split}"], out[f"dx_{split}"], out[f"u_{split}"] = map(np.stack, (xs, dxs, us))
    return out


HOPF_MU = System(
    name="hopf_mu", kind="ode", dim=2, state_names=["x", "y"],
    # terms are exponents over [x0, x1, mu] (the parameter is the control column)
    truth={(0, (1, 0, 1)): 1.0, (0, (0, 1, 0)): -1.0, (0, (3, 0, 0)): -1.0,
           (0, (1, 2, 0)): -1.0, (1, (1, 0, 0)): 1.0, (1, (0, 1, 1)): 1.0,
           (1, (2, 1, 0)): -1.0, (1, (0, 3, 0)): -1.0},
    defaults=dict(mus=[-0.25, 0.25, 0.5], dt=0.01, n_steps=1000, n_train=3, n_valid=1,
                  n_test=2, rtol=1e-12, atol=1e-12),
    generate=_hopf_mu_generate, tasks=["discovery", "forecasting"],
    description="Hopf normal form family (SINDy-CP, LIB-17): x' = mu x - y - x r^2, "
                "y' = x + mu y - y r^2, mu per member (mus cycle), passed as a constant control",
    known_limitations="mu enters only through mu*x and mu*y; identifiability needs >= 2 "
                      "distinct mu values in the training members")

REGISTRY.update({s.name: s for s in (HOPF_MU,)})


# ----------------------------------------------------------------------------- M7 systems
# Added at M7 (registry completion, plan 8.2; docs/bench/SYSTEMS.md). Existing systems and their
# data are unchanged (GENERATOR_VERSION stays gen-v1; tests/bench/test_m7_registry.py compares
# hashes against checkpoint/m6-verified). Reference and refinement checks: same test file.
def _lorenz96_truth(n: int, forcing: float) -> dict:
    """x_i' = (x_{i+1} - x_{i-2}) x_{i-1} - x_i + F (indices mod n), as exponent tuples."""
    def e(*idx):
        v = [0] * n
        for j in idx:
            v[j % n] += 1
        return tuple(v)
    tr = {}
    for i in range(n):
        tr[(i, e(i + 1, i - 1))] = 1.0
        tr[(i, e(i - 2, i - 1))] = -1.0
        tr[(i, e(i))] = -1.0
        tr[(i, e())] = float(forcing)
    return tr


def _lorenz96_rhs(_t, x, forcing):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + forcing


def _lorenz96_generate(p, seed):
    """ICs x_i = F + U(-ic_spread, ic_spread) (same draws per seed/split/k as without burn-in),
    then integrated for t_burn time units with the same solver and tolerances; the state at
    t_burn is the first sample (t = 0 of the returned trajectory)."""
    n, f = int(p["n_dim"]), float(p["F"])

    def rhs(t, x):
        return _lorenz96_rhs(t, x, f)

    def ic(rng):
        x0 = f + rng.uniform(-p["ic_spread"], p["ic_spread"], size=n)
        if p["t_burn"] <= 0:
            return x0
        return _integrate(rhs, x0, np.array([0.0, float(p["t_burn"])]), p["rtol"], p["atol"])[-1]
    return _ode_splits(rhs, ic, p, seed)


def _lorenz96_truth_fn(n: int):
    def fn(p):
        if int(p["n_dim"]) != n:
            raise TruthUnavailable(f"lorenz96: n_dim={p['n_dim']} changes the state dimension of "
                                   f"a registry entry declared with N={n}; register "
                                   f"lorenz96_n{int(p['n_dim'])} via _lorenz96_system instead")
        return _lorenz96_truth(n, float(p["F"]))
    return fn


def _lorenz96_system(n: int) -> System:
    name = "lorenz96" if n == 6 else f"lorenz96_n{n}"
    return System(
        name=name, kind="ode", dim=n, state_names=[f"x{i}" for i in range(n)],
        truth=_lorenz96_truth(n, 8.0),
        defaults=dict(n_dim=n, F=8.0, ic_spread=4.0, t_burn=10.0, dt=0.01, n_steps=1000,
                      n_train=1, n_valid=1, n_test=2, rtol=1e-12, atol=1e-12),
        generate=_lorenz96_generate, tasks=["discovery", "forecasting", "timing"],
        description=f"Lorenz-96, N={n}, F=8: x_i'=(x_(i+1)-x_(i-2)) x_(i-1) - x_i + F (cyclic "
                    "indices); DOP853 rtol=atol=1e-12; ICs x_i = F + U(-4,4) integrated for a "
                    "burn-in of t_burn=10 time units (discarded) before sampling; t in [0, 10) "
                    "after burn-in, dt=0.01; degree-2 polynomial truth with a constant term",
        known_limitations="chaotic (largest Lyapunov exponent ~1 for N=6, F=8): long-horizon "
                          "pointwise forecasts are not meaningful, use VPT; the 10-unit burn-in "
                          "removes the initial transient (~10 Lyapunov times) but sampled ICs "
                          "are then uncontrolled points on the attractor; n_dim is fixed per "
                          "registry entry (dimension studies register lorenz96_n<N>); truth "
                          "recomputed from F under overrides",
        truth_params=("F", "n_dim"), truth_fn=_lorenz96_truth_fn(n))


LORENZ96 = _lorenz96_system(6)


def _fhn_rhs(_t, x, a, b, eps, current):
    v, w = x
    return np.array([v - v ** 3 / 3.0 - w + current, eps * (v + a - b * w)])


def _fhn_truth(a, b, eps, current) -> dict:
    return {(0, (0, 0)): float(current), (0, (1, 0)): 1.0, (0, (3, 0)): -1.0 / 3.0,
            (0, (0, 1)): -1.0,
            (1, (0, 0)): float(eps * a), (1, (1, 0)): float(eps), (1, (0, 1)): float(-eps * b)}


def _fhn_generate(p, seed):
    a, b, eps, cur = p["a"], p["b"], p["eps"], p["I"]

    def ic(rng):
        return np.array([rng.uniform(-2.0, 2.0), rng.uniform(-1.0, 1.5)])
    return _ode_splits(lambda t, x: _fhn_rhs(t, x, a, b, eps, cur), ic, p, seed)


FITZHUGH_NAGUMO = System(
    name="fitzhugh_nagumo", kind="ode", dim=2, state_names=["v", "w"],
    truth=_fhn_truth(0.7, 0.8, 0.08, 0.5),
    defaults=dict(a=0.7, b=0.8, eps=0.08, I=0.5, dt=0.05, n_steps=4000, n_train=1, n_valid=1,
                  n_test=2, rtol=1e-12, atol=1e-12),
    generate=_fhn_generate, tasks=["discovery", "forecasting", "timing"],
    description="FitzHugh-Nagumo v'=v-v^3/3-w+I, w'=eps(v+a-b w) with a=0.7, b=0.8, eps=0.08, "
                "I=0.5 (FitzHugh 1961 parameterisation; stable limit cycle, period ~36); "
                "DOP853 rtol=atol=1e-12; ICs v~U(-2,2), w~U(-1,1.5); t in [0, 200), dt=0.05",
    known_limitations="slow-fast: the w equation has small coefficients (0.08, 0.056, -0.064) "
                      "next to O(1) terms in v', so thresholds scaled to v' remove w' terms; "
                      "needs a constant column; trajectories converge to one limit cycle, so "
                      "the sampled state space is nearly one-dimensional after the transient",
    truth_params=("a", "b", "eps", "I"),
    truth_fn=lambda p: _fhn_truth(p["a"], p["b"], p["eps"], p["I"]))


def _forced_duffing_truth(delta, alpha, beta) -> dict:
    # terms are exponents over [x0, x1, u0]
    return {(0, (0, 1, 0)): 1.0, (1, (0, 1, 0)): -float(delta), (1, (1, 0, 0)): -float(alpha),
            (1, (3, 0, 0)): -float(beta), (1, (0, 0, 1)): 1.0}


def _forced_duffing_generate(p, seed):
    """x0' = x1, x1' = -delta x1 - alpha x0 - beta x0^3 + u, with the forced_oscillator known
    input u(t) = sin(1.3t+a) + 0.5cos(2.9t+b) (phases from stream 100 + k, `_forced_u`). States
    from DOP853 with the analytic u(t); u sampled with x; dx is the vector field at the samples."""
    dl, al, be = p["delta"], p["alpha"], p["beta"]
    t = np.arange(p["n_steps"]) * p["dt"]
    out: dict[str, Any] = {"t": t}

    def field(x, u):
        return np.stack([x[..., 1], -dl * x[..., 1] - al * x[..., 0] - be * x[..., 0] ** 3 + u],
                        axis=-1)
    for split in ("train", "valid", "test"):
        xs, dxs, us = [], [], []
        for k in range(p[f"n_{split}"]):
            ph = _ic_rng(seed, split, 100 + k).uniform(0, 2 * np.pi, size=2)

            def rhs(tt, x, ph=ph):
                return field(x, np.sin(1.3 * tt + ph[0]) + 0.5 * np.cos(2.9 * tt + ph[1]))
            x0 = _ic_rng(seed, split, k).uniform(-1.5, 1.5, size=2)
            x = _integrate(rhs, x0, t, p["rtol"], p["atol"])
            u = _forced_u(t, seed, split, k)
            xs.append(x); us.append(u)
            dxs.append(field(x, u[:, 0]))
        out[f"x_{split}"], out[f"dx_{split}"], out[f"u_{split}"] = map(np.stack, (xs, dxs, us))
    return out


FORCED_DUFFING = System(
    name="forced_duffing", kind="ode", dim=2, state_names=["x", "y"],
    truth=_forced_duffing_truth(0.2, 1.0, 1.0),
    defaults=dict(delta=0.2, alpha=1.0, beta=1.0, dt=0.01, n_steps=2000, n_train=2, n_valid=1,
                  n_test=2, rtol=1e-12, atol=1e-12),
    generate=_forced_duffing_generate, tasks=["discovery", "forecasting"],
    description="Duffing x'=y, y'=-0.2y-x-x^3+u forced by the known input of forced_oscillator, "
                "u(t)=sin(1.3t+a)+0.5cos(2.9t+b) with per-trajectory phases; DOP853 "
                "rtol=atol=1e-12; ICs U(-1.5,1.5)^2; t in [0, 20), dt=0.01; data arrays "
                "u_train/u_valid/u_test (B, T, 1); terms are exponents over [x, y, u]",
    known_limitations="forecasts need the known future input (u_forecast); the input has two "
                      "fixed frequencies, so excitation is narrow-band; the cubic term is "
                      "weakly excited for small-amplitude trajectories",
    truth_params=("delta", "alpha", "beta"),
    truth_fn=lambda p: _forced_duffing_truth(p["delta"], p["alpha"], p["beta"]))


def henon_heiles_energy(x: np.ndarray) -> np.ndarray:
    """H = (px^2 + py^2)/2 + (x^2 + y^2)/2 + x^2 y - y^3/3 over the last axis [x, y, px, py]."""
    q1, q2, p1, p2 = (x[..., i] for i in range(4))
    return 0.5 * (p1 ** 2 + p2 ** 2) + 0.5 * (q1 ** 2 + q2 ** 2) + q1 ** 2 * q2 - q2 ** 3 / 3.0


def _hh_rhs(_t, s):
    x, y, px, py = s
    return np.array([px, py, -x - 2.0 * x * y, -y - x * x + y * y])


def _hh_ic(rng, e_low, e_high):
    """Point on the x = 0 section with energy E ~ U(e_low, e_high): y ~ U(-0.4, 0.5),
    py ~ U(-0.4, 0.4), px = +sqrt(2E - py^2 - y^2 + 2y^3/3); rejection until px^2 > 1e-3.
    E < 1/6 and y inside the well keep the orbit bounded."""
    while True:
        e, y, py = rng.uniform(e_low, e_high), rng.uniform(-0.4, 0.5), rng.uniform(-0.4, 0.4)
        px2 = 2 * e - py ** 2 - y ** 2 + 2 * y ** 3 / 3
        if px2 > 1e-3:
            return np.array([0.0, y, np.sqrt(px2), py])


def _hh_generate(p, seed):
    return _ode_splits(_hh_rhs, lambda rng: _hh_ic(rng, p["e_low"], p["e_high"]), p, seed)


HENON_HEILES = System(
    name="henon_heiles", kind="ode", dim=4, state_names=["x", "y", "px", "py"],
    truth={(0, (0, 0, 1, 0)): 1.0, (1, (0, 0, 0, 1)): 1.0,
           (2, (1, 0, 0, 0)): -1.0, (2, (1, 1, 0, 0)): -2.0,
           (3, (0, 1, 0, 0)): -1.0, (3, (2, 0, 0, 0)): -1.0, (3, (0, 2, 0, 0)): 1.0},
    defaults=dict(e_low=0.08, e_high=0.14, dt=0.05, n_steps=2000, n_train=1, n_valid=1,
                  n_test=2, rtol=1e-12, atol=1e-12),
    generate=_hh_generate, tasks=["discovery", "forecasting", "timing"],
    description="Henon-Heiles Hamiltonian H=(px^2+py^2)/2+(x^2+y^2)/2+x^2 y-y^3/3: x'=px, "
                "y'=py, px'=-x-2xy, py'=-y-x^2+y^2; DOP853 rtol=atol=1e-12; ICs on the x=0 "
                "section with E~U(0.08,0.14); t in [0, 100), dt=0.05; long-run physical "
                "diagnostic: energy H (henon_heiles_energy)",
    known_limitations="mixed regular/chaotic phase space at these energies (chaotic fraction "
                      "grows towards E=1/6): pointwise long-horizon forecasts are not meaningful "
                      "for chaotic orbits, use VPT and energy drift; generic integrators "
                      "(including the forecast path) are not symplectic; the existing `henon` "
                      "entry is the Henon map, not this system")


# 1-D periodic PDEs (kind "pde"; canonical terms ("pde", f, alpha, c) as the M5b systems).
# Pseudo-spectral in space (rfft, 2/3-rule dealiasing of the quadratic term on the fine grid),
# ETDRK4 in time (Kassam & Trefethen 2005) with complex contour coefficients for the dispersive
# KdV operator. Recorded time derivatives are the exact (undealiased) right-hand side evaluated
# from spectral derivatives on the fine grid, then subsampled with the field.
def etdrk4_coefficients_complex(lin: np.ndarray, h: float, n_contour: int = 64):
    """ETDRK4 coefficients for a diagonal, possibly complex, linear operator `lin` (contour
    integral over the full unit circle, no real part taken; etdrk4_coefficients uses the upper
    half circle and the real part, which is valid for real `lin` only)."""
    e, e2 = np.exp(h * lin), np.exp(h * lin / 2)
    r = np.exp(2j * np.pi * (np.arange(1, n_contour + 1) - 0.5) / n_contour)
    lr = h * lin[..., None] + r
    q = h * np.mean((np.exp(lr / 2) - 1) / lr, axis=-1)
    f1 = h * np.mean((-4 - lr + np.exp(lr) * (4 - 3 * lr + lr ** 2)) / lr ** 3, axis=-1)
    f2 = h * np.mean((2 + lr + np.exp(lr) * (-2 + lr)) / lr ** 3, axis=-1)
    f3 = h * np.mean((-4 - 3 * lr - lr ** 2 + np.exp(lr) * (4 - lr)) / lr ** 3, axis=-1)
    return e, e2, q, f1, f2, f3


def pde1d_spectral_ops(name: str, n: int, L: float):
    """(k, lin, nonlinear(uh), rhs_physical(uh)) for the 1-D periodic PDE `name` on n points.
    kdv: u_t = -6 u u_x - u_xxx;  ks: u_t = -u u_x - u_xx - u_xxxx."""
    k = 2 * np.pi * np.fft.rfftfreq(n, d=L / n)
    mask = np.abs(k) < (2 / 3) * k.max()
    if name == "kdv":
        lin, c_nl = 1j * k ** 3, 3.0              # -u_xxx -> i k^3;  -6 u u_x = -3 (u^2)_x
    elif name == "ks":
        lin, c_nl = k ** 2 - k ** 4, 0.5          # -u_xx - u_xxxx -> k^2 - k^4
    else:
        raise ValueError(name)

    def nonlinear(uh):
        u = np.fft.irfft(uh, n=n)
        return -c_nl * 1j * k * np.fft.rfft(u * u) * mask

    def rhs_physical(uh):
        u = np.fft.irfft(uh, n=n)
        d = [np.fft.irfft((1j * k) ** m * uh, n=n) for m in (1, 2, 3, 4)]
        if name == "kdv":
            return -6.0 * u * d[0] - d[2]
        return -u * d[0] - d[1] - d[3]
    return k, lin, nonlinear, rhs_physical


def pde1d_solve(name: str, u0: np.ndarray, L: float, t: np.ndarray, h: float):
    """ETDRK4 for the 1-D periodic PDE `name` (pde1d_spectral_ops) from u0 on len(u0) points.
    Returns u (T, n) and the exact right-hand side u_t (T, n) at the sample times t."""
    n = u0.shape[0]
    _, lin, nonlinear, rhs_physical = pde1d_spectral_ops(name, n, L)
    e, e2, q, f1, f2, f3 = etdrk4_coefficients_complex(lin, h)
    steps = np.rint(np.diff(t) / h).astype(int)
    if np.any(np.abs(steps * h - np.diff(t)) > 1e-9 * h):
        raise ValueError("sample interval must be a multiple of the solver step")
    w = np.fft.rfft(u0)
    us, uts = [np.fft.irfft(w, n=n)], [rhs_physical(w)]
    for m in steps:
        for _ in range(m):
            nw = nonlinear(w)
            a = e2 * w + q * nw
            na = nonlinear(a)
            b = e2 * w + q * na
            nb = nonlinear(b)
            c = e2 * a + q * (2 * nb - nw)
            nc = nonlinear(c)
            w = e * w + f1 * nw + 2 * f2 * (na + nb) + f3 * nc
        if not np.all(np.isfinite(w)):
            raise RuntimeError(f"generator integration failed ({name}: non-finite state)")
        us.append(np.fft.irfft(w, n=n))
        uts.append(rhs_physical(w))
    return np.stack(us), np.stack(uts)


def kdv_soliton(x: np.ndarray, t: float, c: float, x0: float, L: float, images: int = 2):
    """Exact KdV (u_t = -6 u u_x - u_xxx) soliton (c/2) sech^2(sqrt(c)/2 (x - x0 - c t)),
    summed over periodic images (exact on the line; periodic error ~ c exp(-sqrt(c) L / 2))."""
    s = 0.0
    for m in range(-images, images + 1):
        z = np.sqrt(c) / 2 * (x - x0 - c * t + m * L)
        s = s + c / 2 / np.cosh(z) ** 2
    return s


def _kdv_ic(rng, x, L, n_solitons):
    """Sum of n_solitons periodic solitons, speeds c ~ U(1, 2), centres uniform on the domain."""
    u = np.zeros_like(x)
    for _ in range(n_solitons):
        c, x0 = rng.uniform(1.0, 2.0), rng.uniform(-L / 2, L / 2)
        u = u + kdv_soliton(x, 0.0, c, x0, L)
    return u


def _ks_ic(rng, x, L, n_modes):
    """Smooth periodic random field: Fourier modes 1..n_modes with N(0,1) cosine and sine
    amplitudes, scaled to max |u| = 1 on a fixed 1024-point reference grid (so the IC is the
    same function at every resolution)."""
    a, b = rng.standard_normal(n_modes), rng.standard_normal(n_modes)
    m = np.arange(1, n_modes + 1)[:, None]
    ref = np.linspace(-L / 2, L / 2, 1024, endpoint=False)
    f = lambda xx: (a[:, None] * np.cos(2 * np.pi * m * xx / L)            # noqa: E731
                    + b[:, None] * np.sin(2 * np.pi * m * xx / L)).sum(axis=0)
    return f(x) / np.abs(f(ref)).max()


def _pde1d_generate(name):
    def gen(p, seed):
        t = np.arange(p["n_steps"]) * p["dt"]
        out: dict[str, Any] = {"t": t}
        stride = p["n_fine"] // p["n"]
        L = p["L"]
        xf = -L / 2 + L * np.arange(p["n_fine"]) / p["n_fine"]
        for split in ("train", "valid", "test"):
            xs, dxs = [], []
            for kk in range(p["n_members"]):
                rng = _ic_rng(seed, split, kk)
                u0 = (_kdv_ic(rng, xf, L, p["n_solitons"]) if name == "kdv"
                      else _ks_ic(rng, xf, L, p["ic_modes"]))
                u, ut = pde1d_solve(name, u0, L, t, p["h"])
                xs.append(u[:, ::stride, None])                  # (T, X, 1)
                dxs.append(ut[:, ::stride, None])
            out[f"x_{split}"] = np.stack(xs)                     # (B, T, X, 1)
            out[f"dx_{split}"] = np.stack(dxs)
        out["grid_0"] = xf[::stride]
        out["periodic"] = np.array([True])
        return out
    return gen


def _kdv_truth(p):
    return [{(0, ("pde", (1,), (1,), 0)): -6.0, (0, ("pde", (0,), (3,), 0)): -1.0}
            for _ in range(p["n_members"])]


def _ks_truth(p):
    return [{(0, ("pde", (1,), (1,), 0)): -1.0, (0, ("pde", (0,), (2,), 0)): -1.0,
             (0, ("pde", (0,), (4,), 0)): -1.0} for _ in range(p["n_members"])]


_KDV_DEFAULTS = dict(L=40.0, n=128, n_fine=256, dt=0.05, n_steps=101, h=0.001, n_solitons=2,
                     n_members=1)
KDV = System(
    name="kdv", kind="pde", dim=1, state_names=["u"],
    truth=_kdv_truth(_KDV_DEFAULTS)[0], defaults=dict(_KDV_DEFAULTS),
    generate=_pde1d_generate("kdv"), tasks=["discovery"], member_truth=_kdv_truth,
    description="Korteweg-de Vries u_t = -6 u u_x - u_xxx on periodic [-20,20), 128 points "
                "(pseudo-spectral ETDRK4 on 256, 2/3 dealiased, h=1e-3, subsampled); ICs: two "
                "periodised solitons (c/2) sech^2(sqrt(c)/2 (x-x0)), c~U(1,2), x0 uniform; "
                "t in [0, 5], dt=0.05; derivative orders 1 and 3 (library derivative_order >= 3)",
    known_limitations="dispersive and stiff (k^3): finite-difference u_xxx on noisy data is "
                      "poorly conditioned; soliton fields are sparse in space (most of the "
                      "domain is near zero); bench PDE path is discovery-only at gen-v1")

_KS_DEFAULTS = dict(L=32 * np.pi, n=256, n_fine=512, dt=0.25, n_steps=201, h=0.0125, ic_modes=4,
                    n_members=1)
KURAMOTO_SIVASHINSKY = System(
    name="kuramoto_sivashinsky", kind="pde", dim=1, state_names=["u"],
    truth=_ks_truth(_KS_DEFAULTS)[0], defaults=dict(_KS_DEFAULTS),
    generate=_pde1d_generate("ks"), tasks=["discovery"], member_truth=_ks_truth,
    description="Kuramoto-Sivashinsky u_t = -u u_x - u_xx - u_xxxx on periodic [-16pi,16pi), "
                "256 points (pseudo-spectral ETDRK4 on 512, 2/3 dealiased, h=0.0125, "
                "subsampled); ICs: random Fourier modes 1..4, max |u| = 1; t in [0, 50], "
                "dt=0.25; derivative orders 1, 2 and 4 (library derivative_order >= 4)",
    known_limitations="spatio-temporally chaotic after t ~ 20-40 (pointwise forecasts not "
                      "meaningful long-term); fourth-order derivative from noisy data is "
                      "ill-conditioned (k^4 noise amplification); a 128-point grid under-resolves "
                      "u_xxxx (truth residual ~2%, hence 256); bench PDE path is discovery-only "
                      "at gen-v1")

REGISTRY.update({s.name: s for s in (LORENZ96, FITZHUGH_NAGUMO, FORCED_DUFFING, HENON_HEILES,
                                     KDV, KURAMOTO_SIVASHINSKY)})


# ----------------------------------------------------------------------------- truth accessor (M7)
# Scoring must never compare data generated under overridden physical parameters with the truth
# declared at the defaults. Every default parameter of every system is either truth-neutral
# (sampling, solver, initial conditions, grid, member counts) or listed in the system's
# `truth_params`; truth_for recomputes the truth from the parameters where the system provides a
# recomputation (`truth_fn` for ODEs/maps, `member_truth` for PDE systems) and otherwise refuses.
# Unclassified parameters are refused too (default deny). Data generation is unaffected.
class TruthUnavailable(ValueError):
    """The declared truth does not apply to data generated with these parameters."""


TRUTH_NEUTRAL = frozenset({
    "dt", "n_steps", "n_train", "n_valid", "n_test", "rtol", "atol", "noise",   # sampling/solver
    "n", "n_fine", "nx", "nx_fine", "h", "L", "n_members",                     # grids, members
    "burn_in", "t_burn", "ic_spread", "ic_modes", "e_low", "e_high", "n_solitons",   # ICs
    "mus",              # hopf_mu: mu is a data (control) column; the truth does not depend on it
})


def _drop_zero(tr: dict) -> dict:
    return {k: v for k, v in tr.items() if v != 0}


# Pre-M7 systems: truth dependencies attached here so their records (and data) stay unchanged.
_PRE_M7_TRUTH = {
    "oscillator": (("damping", "omega"), lambda p: _drop_zero(
        {(0, (1, 0)): -float(p["damping"]), (0, (0, 1)): float(p["omega"]),
         (1, (1, 0)): -float(p["omega"]), (1, (0, 1)): -float(p["damping"])})),
    "lorenz": (("sigma", "rho", "beta"), lambda p: _drop_zero(
        {(0, (1, 0, 0)): -float(p["sigma"]), (0, (0, 1, 0)): float(p["sigma"]),
         (1, (1, 0, 0)): float(p["rho"]), (1, (0, 1, 0)): -1.0, (1, (1, 0, 1)): -1.0,
         (2, (1, 1, 0)): 1.0, (2, (0, 0, 1)): -float(p["beta"])})),
    "henon": (("a", "b"), lambda p: _drop_zero(
        {(0, (0, 0)): 1.0, (0, (2, 0)): -float(p["a"]), (0, (0, 1)): 1.0,
         (1, (1, 0)): float(p["b"])})),
    "burgers_small": (("nu",), lambda p: _drop_zero(
        {(0, ("pde", 1, 1)): -1.0, (0, ("pde", 0, 2)): float(p["nu"])})),
    "burgers_pde": (("nus",), None),          # member_truth recomputes
    "burgers_nu": (("nus",), None),
    "lambda_omega": (("beta", "d"), None),
}
for _name, (_deps, _fn) in _PRE_M7_TRUTH.items():
    REGISTRY[_name].truth_params, REGISTRY[_name].truth_fn = _deps, _fn


def _param_changed(a, b) -> bool:
    try:
        return not bool(np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))
    except (TypeError, ValueError):
        return a != b


def truth_for(name: str, params: dict | None = None):
    """Truth for data generated with `params` (defaults merged with overrides, e.g. the
    `params` entry returned by generate). ODE/map: coefficient dict; PDE systems with
    member_truth: list of dicts, one per member. Raises TruthUnavailable when a parameter the
    truth depends on (or an unclassified parameter) differs from the default and the system
    cannot recompute its truth."""
    sysm = REGISTRY[name]
    p = {**sysm.defaults, **(params or {})}
    changed = sorted(k for k in p if k not in sysm.defaults or
                     _param_changed(p[k], sysm.defaults[k]))
    unclassified = [k for k in changed if k not in TRUTH_NEUTRAL and k not in sysm.truth_params]
    if unclassified:
        raise TruthUnavailable(f"{name}: overridden parameter(s) {unclassified} are not "
                               "classified as truth-neutral or truth parameters; no truth")
    if sysm.member_truth is not None:
        return sysm.member_truth(p)
    deps = [k for k in changed if k in sysm.truth_params]
    if not deps:
        return sysm.truth
    if sysm.truth_fn is None:
        raise TruthUnavailable(f"{name}: the truth depends on overridden parameter(s) {deps} "
                               "and this system does not recompute it; register a new system "
                               "or score without support/coefficient metrics")
    return sysm.truth_fn(p)


# ----------------------------------------------------------------------------- observation
def observe(clean: np.ndarray, noise_frac: float, rng: np.random.Generator,
            scale: np.ndarray) -> np.ndarray:
    """Additive Gaussian noise with std = noise_frac * per-channel clean scale."""
    if noise_frac == 0:
        return clean.copy()
    return clean + noise_frac * scale * rng.standard_normal(clean.shape)


def channel_scale(x_train: np.ndarray) -> np.ndarray:
    """Per-channel std over all non-channel axes; constant channels use max(|mean|, 1)."""
    flat = x_train.reshape(-1, x_train.shape[-1])
    sd = flat.std(axis=0)
    fallback = np.maximum(np.abs(flat.mean(axis=0)), 1.0)
    return np.where(sd > 1e-12, sd, fallback)


_CLEAN_CACHE: dict[str, dict[str, Any]] = {}
_CLEAN_LOCKS: dict[str, threading.Lock] = {}
_CACHE_GUARD = threading.Lock()


def _clean(sysm: System, p: dict[str, Any], seed: int, cache: bool) -> dict[str, Any]:
    """Clean latent data. cache=True (opt-in, M4 Q-08) memoizes it in this process keyed by
    (system, seed, generator parameters other than noise); the arrays are never mutated
    downstream, and noise is applied afterwards exactly as without the cache."""
    if not cache:
        return sysm.generate(p, seed)
    key = json.dumps([sysm.name, seed, {k: v for k, v in sorted(p.items()) if k != "noise"}],
                     default=float)
    with _CACHE_GUARD:
        lock = _CLEAN_LOCKS.setdefault(key, threading.Lock())
    with lock:
        if key not in _CLEAN_CACHE:
            _CLEAN_CACHE[key] = sysm.generate(p, seed)
    return dict(_CLEAN_CACHE[key])


def generate(name: str, seed: int, overrides: dict | None = None,
             cache: bool = False) -> dict[str, Any]:
    sysm = REGISTRY[name]
    p = {**sysm.defaults, **(overrides or {})}
    unknown = set(overrides or {}) - set(sysm.defaults) - {"noise", "rtol", "atol"}
    if unknown:
        raise ValueError(f"unknown parameters for {name}: {sorted(unknown)}")
    data = _clean(sysm, p, seed, cache)
    noise = float(p.get("noise", 0.0))
    scale = channel_scale(data["x_train"])
    rng = np.random.default_rng([seed, 99])
    for split in ("train", "valid", "test"):
        data[f"clean_{split}"] = data[f"x_{split}"]
        data[f"obs_{split}"] = observe(data[f"x_{split}"], noise, rng, scale)
    data["scale"] = scale
    data["params"] = p
    return data


def data_hash(data: dict[str, Any]) -> str:
    h = hashlib.sha256(GENERATOR_VERSION.encode())
    for k in sorted(data):
        v = data[k]
        if isinstance(v, np.ndarray):
            h.update(k.encode())
            h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()[:16]
