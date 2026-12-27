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
