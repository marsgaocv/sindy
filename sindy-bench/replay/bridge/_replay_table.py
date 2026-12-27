"""Declarative table for the upstream-test import bridge (MASTER_PLAN §4.1 C).

Every name an upstream v2.1.0 test module (or test/conftest.py) imports from `pysindy` is listed
here exactly once per module path, with one of three sources:

  "compat"       the object of the same name in `sindy.compat.pysindy` (the candidate);
  ("ph", CAP)    a bridge placeholder for capability CAP: importable so the module collects, but
                 any use raises NotImplementedError("bridge placeholder: <name> (capability CAP)");
  ("fixture", CAP)  a test-data generator re-implemented in `_replay_fixtures` (never upstream code
                 or upstream import) so conftest fixtures produce the same inputs; CAP is
                 benchmark-only, so a test that *exercises* such a function is never counted as a
                 candidate pass (see run_replay.classify).

Modules marked MODULE_PLACEHOLDERS answer any attribute with a function placeholder.
Third-party test dependencies outside the candidate environment are stubbed in THIRD_PARTY_STUBS.
Nothing here imports, copies or redirects to upstream PySINDy.
"""

C = "compat"


def ph(cap):
    return ("ph", cap)


def fx(cap):
    return ("fixture", cap)


TABLE = {
    "pysindy": {
        "SINDy": C, "STLSQ": C, "PolynomialLibrary": C, "FourierLibrary": C,
        "FiniteDifference": C,
        "DiscreteSINDy": ph("DSC-01"), "TrappingSR3": ph("OPT-20"), "AxesArray": ph("UTL-01"),
    },
    "pysindy.differentiation": {
        "FiniteDifference": C, "SmoothedFiniteDifference": C,
        "SpectralDerivative": ph("DIF-10"), "SINDyDerivative": ph("DIF-11"),
    },
    "pysindy.differentiation.base": {"BaseDifferentiation": ph("DIF-01")},
    "pysindy.feature_library": {
        "PolynomialLibrary": C, "FourierLibrary": C, "CustomLibrary": C, "GeneralizedLibrary": C,
        "ConcatLibrary": C, "IdentityLibrary": C,
        "PDELibrary": ph("PDE-01"), "WeakPDELibrary": ph("PDE-08"),
        "SINDyPILibrary": ph("IMP-01"), "TensoredLibrary": ph("LIB-04"),
        "ParameterizedLibrary": ph("LIB-17"),
    },
    "pysindy.feature_library.base": {"BaseFeatureLibrary": ph("LIB-01")},
    "pysindy.feature_library.polynomial_library": {"n_poly_features": ph("LIB-12")},
    "pysindy.optimizers": {
        "STLSQ": C, "SR3": C, "WrappedOptimizer": C,
        "BaseOptimizer": ph("OPT-01"), "ConstrainedSR3": ph("OPT-17"),
        "EnsembleOptimizer": ph("ENS-01"), "FROLS": ph("OPT-24"), "MIOSR": ph("OPT-25"),
        "SBR": ph("OPT-26"), "SINDyPI": ph("IMP-02"), "SSR": ph("OPT-23"),
        "StableLinearSR3": ph("OPT-19"), "TrappingSR3": ph("OPT-20"),
    },
    # private helpers: UTL-05 ("unexported internals", omit-with-reason); related capability noted
    "pysindy.optimizers.base": {"_normalize_features": ph("UTL-05")},            # re OPT-03
    "pysindy.optimizers.stlsq": {"_remove_and_decrement": ph("UTL-05")},         # re OPT-08
    "pysindy.optimizers.ssr": {"_ind_inflection": ph("OPT-23")},
    "pysindy.optimizers.trapping_sr3": {
        "_make_constraints": ph("OPT-20"), "_antisymm_double_constraint": ph("OPT-20"),
        "_antisymm_triple_constraints": ph("OPT-20"),
    },
    "pysindy.utils": {
        "AxesArray": ph("UTL-01"), "get_prox": C, "get_regularization": C,
        "reorder_constraints": ph("UTL-11"), "validate_control_variables": ph("UTL-08"),
        "supports_multiple_targets": ph("UTL-12"),
    },
    "pysindy.utils._axes": {"_AxisMapping": ph("UTL-01"), "AxesWarning": ("warning", "UTL-01")},
    "pysindy.utils.odes": {
        "lorenz": fx("UTL-14"), "lorenz_control": fx("UTL-14"),
        "logistic_map": fx("UTL-18"), "logistic_map_control": fx("UTL-18"),
        "logistic_map_multicontrol": fx("UTL-18"),
        **{n: ph("UTL-13") for n in ("linear_damped_SHO", "cubic_damped_SHO", "linear_3D",
                                     "van_der_pol", "duffing", "lotka", "cubic_oscillator",
                                     "rossler", "hopf")},
        **{n: ph("UTL-15") for n in ("meanfield", "oscillator", "mhd", "burgers_galerkin")},
        **{n: ph("UTL-16") for n in ("enzyme", "bacterial", "yeast")},
        **{n: ph("UTL-17") for n in ("pendulum_on_cart", "double_pendulum",
                                     "kinematic_commonroad")},
    },
    "pysindy.deeptime": {"SINDyEstimator": ph("INT-08"), "SINDyModel": ph("INT-09")},
}

# module objects imported as names (`from pysindy import _core`, `from pysindy.utils import _axes`)
MODULE_PLACEHOLDERS = {"pysindy._core": "UTL-05", "pysindy.utils._axes": "UTL-01"}
MODULE_ATTR_CAPS = {"pysindy._core._check_multiple_trajectories": "DAT-04"}

# third-party modules imported at module level by upstream tests, absent from the candidate env.
# Accessing any attribute (other than the listed inert ones) raises MissingEnvironmentStub.
THIRD_PARTY_STUBS = {
    "jax": "conftest calls jax.config.update(...) at import; JAX is the SBR/numpyro backend",
    "cvxpy": "ConstrainedSR3 / StableLinearSR3 / TrappingSR3 / MIOSR backend",
    "derivative": "SINDyDerivative backend (derivative.dxdt)",
}

# optional dependencies whose absence at collection time means "missing environment"
OPTIONAL_DEPS = ("nbformat", "nbconvert", "ipykernel", "jupytext", "jax", "cvxpy", "derivative",
                 "gurobipy", "numpyro", "sympy", "matplotlib", "pysindy.deeptime")


def placeholder_caps():
    """{name: cap} over every placeholder (for mapping compat 'of type X' errors)."""
    out = {}
    for mod, names in TABLE.items():
        for n, src in names.items():
            if src != C:
                out.setdefault(n, src[1])
    return out
