"""Frozen SINDy-Bench development panel v1: case-design tables (docs/bench/SINDY_BENCH_PROTOCOL.md).

A panel case names its library by *role* (`correct` or `missing`) instead of spelling it out, so
one protocol can cross every system with both library specifications. The evaluator resolves
the role here, before the adapter is called (evaluate.prepare, opt-in `panel` key; absent from
every pre-M7 protocol, whose cases are therefore unchanged). The resolved library is written to
spec.json like any other method setting: the adapter sees a concrete library, never the truth.

Rules (frozen with the protocol):
* correct (correctly specified): the smallest library of the declared family that contains every
  true term — ODE/map: Polynomial(max(2, d)) with bias, d = the largest total degree of a true
  term (degree 2 is the package and PySINDy default whenever it suffices); pendulum:
  Polynomial(2) + Fourier(1) (sin x_i, cos x_i); hopf_mu: the M5c parameterized library
  (feature degree 3 x parameter degree 1); PDE: the M5b/M7 registered term set.
* missing (missing-term): the same family with the highest-order true terms removed — ODE:
  Polynomial(d - 1) for d >= 2; pendulum: Polynomial(2) without Fourier; hopf_mu: feature degree
  2; PDE: derivative order one below the highest true derivative (lambda_omega: function degree
  2, which removes the cubic reaction). Linear systems (d = 1: oscillator, forced_oscillator)
  have no missing-term case: removing the linear terms leaves only the constant, which is not a
  meaningful misspecification (declared `n/a` in the catalog).
"""
from __future__ import annotations

import copy
from typing import Any

PANEL_VERSION = "panel-v1"

_POLY = {"type": "polynomial", "include_bias": True}


def _poly(d: int) -> dict:
    return {**_POLY, "degree": int(d)}


def _pde(degree: int, order: int, interaction: bool = True) -> dict:
    return {"type": "pde", "degree": degree, "derivative_order": order, "include_bias": True,
            "include_interaction": interaction, "space_method": "finite_difference",
            "space_order": 2}


# true total degree of each polynomial ODE/map system (exponents over states [+ controls])
TRUE_DEGREE = {"oscillator": 1, "lorenz": 2, "cubic_oscillator": 3, "van_der_pol": 3,
               "duffing": 3, "lotka_volterra": 2, "hopf": 3, "rossler": 2,
               "forced_oscillator": 1, "henon": 2, "lorenz96": 2, "fitzhugh_nagumo": 3,
               "forced_duffing": 3, "henon_heiles": 2}

LIBRARIES: dict[str, dict[str, dict | None]] = {
    name: {"correct": _poly(max(2, d)), "missing": _poly(d - 1) if d >= 2 else None}
    for name, d in TRUE_DEGREE.items()}
LIBRARIES["pendulum"] = {"correct": {"type": "polynomial+fourier", "degree": 2,
                                     "include_bias": True, "n_frequencies": 1},
                         "missing": _poly(2)}
LIBRARIES["hopf_mu"] = {
    "correct": {"type": "parameterized", "feature": {"degree": 3}, "parameter": {"degree": 1}},
    "missing": {"type": "parameterized", "feature": {"degree": 2}, "parameter": {"degree": 1}}}
LIBRARIES["burgers_pde"] = {"correct": _pde(2, 3), "missing": _pde(2, 1)}
LIBRARIES["burgers_nu"] = {"correct": _pde(2, 3), "missing": _pde(2, 1)}
LIBRARIES["kdv"] = {"correct": _pde(2, 3), "missing": _pde(2, 2)}
LIBRARIES["kuramoto_sivashinsky"] = {"correct": _pde(2, 4), "missing": _pde(2, 3)}
LIBRARIES["lambda_omega"] = {"correct": _pde(3, 2, interaction=False),
                             "missing": _pde(2, 2, interaction=False)}

NO_MISSING_REASON = ("linear truth (degree 1): removing the linear terms leaves only the "
                     "constant, not a meaningful missing-term library")

# weak-form settings registered and verified at M5b (research/m5/M5B_PROTOCOL.md); systems
# without an entry have no weak-form case in panel v1
WEAK = {"burgers_pde": {"n_windows": 200, "window": [31, 51], "p": 4, "seed": 0},
        "burgers_nu": {"n_windows": 200, "window": [31, 51], "p": 4, "seed": 0},
        "lambda_omega": {"n_windows": 200, "window": [21, 17, 17], "p": 4, "seed": 0}}

PANEL_KEYS = {"library", "train_stride", "train_fraction", "space_stride"}


def library(system: str, role: str) -> dict:
    if role not in ("correct", "missing"):
        raise ValueError(f"library role must be 'correct' or 'missing', got {role!r}")
    if system not in LIBRARIES:
        raise ValueError(f"{system}: no panel library (not in panel {PANEL_VERSION})")
    lib = LIBRARIES[system][role]
    if lib is None:
        raise ValueError(f"{system}: no {role} library ({NO_MISSING_REASON})")
    return copy.deepcopy(lib)


def resolve_method(system: str, method: dict, panel: dict) -> dict:
    """method with the panel library role resolved (and the registered weak settings for a
    weak-form PDE case). Unknown panel keys are refused."""
    unknown = set(panel) - PANEL_KEYS
    if unknown:
        raise ValueError(f"unknown panel keys {sorted(unknown)}")
    out = copy.deepcopy(method)
    if "library" in panel:
        out["library"] = library(system, panel["library"])
    if out.get("form") == "weak" and "weak" not in out:
        if system not in WEAK:
            raise ValueError(f"{system}: no registered weak-form setting in {PANEL_VERSION}")
        out["weak"] = copy.deepcopy(WEAK[system])
    return out


def _deg(term) -> int:
    return sum(int(v) for v in term)


def representable(system: str, lib: dict, truth: dict) -> bool:
    """True iff every true term is in the library's term set (declared rule, not a fit)."""
    t = lib["type"]
    for (_, term) in truth:
        if t == "polynomial":
            if not (isinstance(term, tuple) and all(isinstance(v, int) for v in term)) or \
                    _deg(term) > lib["degree"] or (_deg(term) == 0 and not lib["include_bias"]):
                return False
        elif t == "polynomial+fourier":
            if isinstance(term[0], str):
                if term[0] not in ("sin", "cos") or int(term[1]) > lib["n_frequencies"]:
                    return False
            elif _deg(term) > lib["degree"]:
                return False
        elif t == "parameterized":
            *state, par = term
            if sum(state) > lib["feature"]["degree"] or par > lib["parameter"]["degree"]:
                return False
        elif t == "pde":
            _, f, alpha, _c = term
            if sum(f) > lib["degree"] or sum(alpha) > lib["derivative_order"]:
                return False
            if sum(f) and sum(alpha) and not lib["include_interaction"]:
                return False
        else:
            raise ValueError(f"unknown library type {t}")
    return True
